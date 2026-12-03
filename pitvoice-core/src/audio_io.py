"""
Audio Capture, Windows WASAPI Audio Ducking (pycaw), Vocal Cut-Through DSP,
Crisp PTT Beep Synthesizer, and Device-Targeted Playback.
Pure in-memory audio buffers with zero disk writes.
"""

import atexit
import base64
import collections
import contextlib
import io
import logging
import math
import threading
import time
import wave
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
import sounddevice as sd

from src.config import AudioConfig, DEFAULT_DUCKING_PROCESSES, DSPConfig, DuckingConfig

logger = logging.getLogger("raceeng.audio")

SAFETY_LIMITER_PEAK = 0.89125  # -1.0 dBFS hard safety ceiling
BEEP_TARGET_PEAK = 0.79433     # -2.0 dBFS nominal beep peak


# ==============================================================================
# IN-MEMORY AUDIO CODEC & DEVICE HELPERS
# ==============================================================================

def _peaking_eq_sos(
    center_hz: float,
    gain_db: float,
    q_factor: float,
    sample_rate: int,
) -> Optional[np.ndarray]:
    """Builds a second-order peaking EQ section (Audio EQ Cookbook) in SciPy SOS form."""
    if sample_rate <= 0 or abs(gain_db) < 0.05:
        return None
    nyquist = sample_rate * 0.5
    if center_hz <= 20.0 or center_hz >= nyquist * 0.92:
        return None
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * (center_hz / float(sample_rate))
    alpha = math.sin(w0) / (2.0 * max(0.2, float(q_factor)))
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * amp
    a0 = 1.0 + alpha / amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / amp

    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sos


def decode_mp3_bytes_to_pcm(mp3_bytes: bytes, sample_rate: int = 24000) -> np.ndarray:
    """Decodes in-memory MP3 bytes to 1D Float32 mono PCM array via miniaudio."""
    if not mp3_bytes:
        return np.zeros(0, dtype=np.float32)
    import miniaudio

    decoded = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=1,
        sample_rate=int(sample_rate),
    )
    return np.frombuffer(decoded.samples, dtype=np.float32).copy()


def encode_pcm_to_wav_base64(pcm_data: np.ndarray, sample_rate: int) -> str:
    """Encodes Float32 PCM samples into an in-memory base64 WAV data URI."""
    if len(pcm_data) == 0:
        return ""
    clipped = np.clip(pcm_data.astype(np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def process_tts_mp3_bytes(
    mp3_bytes: bytes,
    dsp: Optional["RadioDSPFilter"] = None,
    sample_rate: int = 24000,
    radio_volume: float = 1.35,
    dsp_enabled: bool = True,
    tail_pcm: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int, str]:
    """
    Decodes Edge-TTS MP3 in RAM, applies vocal presence DSP + RMS normalization +
    limiter + radio_volume gain, optionally appends closing squelch, and returns
    (float32_pcm, sample_rate, wav_data_uri).
    """
    pcm = decode_mp3_bytes_to_pcm(mp3_bytes, sample_rate=sample_rate)
    if len(pcm) == 0:
        return pcm, int(sample_rate), ""

    if dsp_enabled and dsp is not None:
        processed = dsp.apply(pcm, sample_rate, radio_volume=radio_volume)
    else:
        scaled = pcm.astype(np.float32) * max(0.0, float(radio_volume))
        processed = np.tanh(scaled).astype(np.float32)
        peak = float(np.max(np.abs(processed)))
        if peak > SAFETY_LIMITER_PEAK:
            processed = (processed * (SAFETY_LIMITER_PEAK / peak)).astype(np.float32)

    if tail_pcm is not None and len(tail_pcm) > 0:
        final_pcm = np.concatenate([processed, tail_pcm.astype(np.float32)])
    else:
        final_pcm = processed

    return final_pcm, int(sample_rate), encode_pcm_to_wav_base64(final_pcm, sample_rate)


def list_audio_devices() -> Dict[str, List[dict]]:
    """Enumerates unique system input and output audio devices via sounddevice."""
    inputs: List[dict] = []
    outputs: List[dict] = []
    try:
        hostapis = list(sd.query_hostapis())
        devices = list(sd.query_devices())
        default_in, default_out = (None, None)
        try:
            default_in, default_out = sd.default.device
        except Exception:
            pass

        seen_in = set()
        seen_out = set()
        # Sort WASAPI / DirectSound / MME preference cleanly so friendly names come first
        def _host_rank(api_idx: int) -> int:
            try:
                name = str(hostapis[api_idx].get("name", "")).lower()
                if "wasapi" in name:
                    return 0
                if "directsound" in name:
                    return 1
                if "mme" in name:
                    return 2
            except Exception:
                pass
            return 3

        ranked = sorted(enumerate(devices), key=lambda pair: (_host_rank(int(pair[1].get("hostapi", 0))), pair[0]))
        for idx, dev in ranked:
            name = str(dev.get("name") or "").strip()
            if not name:
                continue
            api_name = ""
            try:
                api_name = str(hostapis[int(dev.get("hostapi", 0))].get("name", ""))
            except Exception:
                pass

            if int(dev.get("max_input_channels", 0) or 0) > 0:
                norm_key = name.lower()
                if norm_key not in seen_in:
                    seen_in.add(norm_key)
                    inputs.append({
                        "index": idx,
                        "name": name,
                        "hostapi": api_name,
                        "is_default": (idx == default_in),
                    })
            if int(dev.get("max_output_channels", 0) or 0) > 0:
                norm_key = name.lower()
                if norm_key not in seen_out:
                    seen_out.add(norm_key)
                    outputs.append({
                        "index": idx,
                        "name": name,
                        "hostapi": api_name,
                        "is_default": (idx == default_out),
                    })
    except Exception:
        pass
    return {"inputs": inputs, "outputs": outputs}


def resolve_output_device_index(device_name: Optional[str]) -> Optional[int]:
    """Resolves sounddevice output device index by name; returns None for System default."""
    name = (device_name or "").strip()
    if not name or name.lower() == "system default":
        return None
    for dev in list_audio_devices().get("outputs", []):
        dname = dev["name"]
        if dname == name or name.lower() in dname.lower():
            return int(dev["index"])
    return None


# ==============================================================================
# DIGITAL SIGNAL PROCESSING (CUT-THROUGH VOCAL RADIO DSP FILTER)
# ==============================================================================

class RadioDSPFilter:
    """
    Race-radio vocal processor:
    - 4th-order Butterworth SOS high-pass (~300 Hz) + bandpass
    - Vocal presence boost (1.5 kHz - 3.5 kHz, +4 dB @ 2.4 kHz)
    - Gated RMS normalization + makeup gain * radio_volume (0.5..2.0)
    - Tanh soft-clipping compression + subtle RF hiss + -1.0 dBFS safety limiter
    """

    def __init__(
        self,
        bandpass_low: int = 300,
        bandpass_high: int = 4200,
        saturation_gain: float = 1.35,
        static_gain: float = 0.003,
        presence_boost_db: float = 4.0,
        target_rms_dbfs: float = -15.0,
        limiter_ceiling: float = SAFETY_LIMITER_PEAK,
    ):
        self.bandpass_low = int(bandpass_low)
        self.bandpass_high = int(bandpass_high)
        self.saturation_gain = float(saturation_gain)
        self.static_gain = float(static_gain)
        self.presence_boost_db = float(presence_boost_db)
        self.target_rms_dbfs = float(target_rms_dbfs)
        self.limiter_ceiling = float(limiter_ceiling)

    def apply(
        self,
        pcm_data: np.ndarray,
        sample_rate: int,
        radio_volume: float = 1.0,
    ) -> np.ndarray:
        """
        Applies bandpass filtering, vocal presence boost, RMS makeup gain,
        dynamic soft-clipping compression, and -1.0 dBFS safety limiting.
        """
        if len(pcm_data) == 0:
            return pcm_data.astype(np.float32)

        vol = max(0.0, min(2.5, float(radio_volume)))
        if vol <= 0.0:
            return np.zeros(len(pcm_data), dtype=np.float32)

        data = pcm_data.astype(np.float32)
        nyquist = float(sample_rate) * 0.5

        # 1. Remove low-end engine mud (300 Hz high-pass / UHF bandpass SOS)
        low_hz = max(60.0, float(self.bandpass_low))
        high_hz = float(self.bandpass_high)
        if nyquist > low_hz + 50.0:
            if high_hz > low_hz + 200.0 and high_hz < nyquist - 50.0:
                sos = signal.butter(
                    N=4,
                    Wn=[low_hz / nyquist, high_hz / nyquist],
                    btype="bandpass",
                    output="sos",
                )
            else:
                sos = signal.butter(N=4, Wn=low_hz / nyquist, btype="highpass", output="sos")
            filtered = signal.sosfilt(sos, data).astype(np.float32)
        else:
            filtered = data

        # 2. Gentle vocal presence boost in 1.5 kHz - 3.5 kHz articulation band
        eq_sos = _peaking_eq_sos(2400.0, self.presence_boost_db, 0.9, int(sample_rate))
        if eq_sos is not None:
            filtered = signal.sosfilt(eq_sos, filtered).astype(np.float32)

        # 3. Active speech RMS normalization + user radio_volume makeup gain
        abs_sig = np.abs(filtered)
        active_mask = abs_sig > 0.008  # -42 dBFS noise gate so pauses aren't boosted
        if np.any(active_mask):
            active_rms = float(np.sqrt(np.mean(np.square(filtered[active_mask]))))
        else:
            active_rms = float(np.sqrt(np.mean(np.square(filtered))))
        if active_rms > 1e-5:
            target_rms = 10.0 ** (self.target_rms_dbfs / 20.0)
            makeup = min(4.5, target_rms / active_rms)
            normalized = filtered * makeup * vol
        else:
            normalized = filtered * vol

        # 4. Dynamic soft-clipping compression (tanh curve normalized at unity drive)
        drive = max(0.5, float(self.saturation_gain))
        norm_denom = math.tanh(drive) if drive > 0.2 else 1.0
        compressed = (np.tanh(drive * normalized) / norm_denom).astype(np.float32)

        # 5. Subtle background RF static only when requested
        if self.static_gain > 0.0:
            noise = np.random.normal(0.0, float(self.static_gain), len(compressed)).astype(np.float32)
            # Attenuate static relative to speech envelope so pauses stay clean
            combined = compressed + noise
        else:
            combined = compressed

        # 6. Hard safety peak limiter (-1.0 dBFS / 0.89 ceiling)
        peak = float(np.max(np.abs(combined)))
        if peak > self.limiter_ceiling:
            combined = combined * (self.limiter_ceiling / peak)

        return combined.astype(np.float32)


# ==============================================================================
# SYNTHETIC SQUELCH / CRISP PTT BEEP GENERATOR
# ==============================================================================

class RadioSquelchSynthesizer:
    """
    Synthesizes high-clarity motorsport PTT notification beeps and RF squelch bursts in RAM.
    """

    @staticmethod
    def generate_ptt_open_beep(
        sample_rate: int = 24000,
        beep_volume: float = 1.0,
        radio_volume: float = 1.0,
    ) -> np.ndarray:
        """Crisp dual ascending chirp (1200 Hz -> 1500 Hz) peaking ~-2 dBFS to cut through ACC audio."""
        sr = max(8000, int(sample_rate))
        vol = max(0.0, min(1.5, float(beep_volume))) * max(0.5, min(1.35, float(radio_volume)))
        if vol <= 0.0:
            return np.zeros(0, dtype=np.float32)

        def _tone(freq_hz: float, dur_s: float) -> np.ndarray:
            n = max(32, int(sr * dur_s))
            t = np.linspace(0.0, dur_s, n, endpoint=False)
            sig = np.sin(2.0 * np.pi * freq_hz * t) + 0.18 * np.sin(2.0 * np.pi * (freq_hz * 2.0) * t)
            env = np.ones(n, dtype=np.float32)
            fade = min(n // 4, max(8, int(sr * 0.004)))
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            out = (sig.astype(np.float32) * env)
            mx = float(np.max(np.abs(out))) or 1.0
            return out / mx

        gap = np.zeros(max(16, int(sr * 0.010)), dtype=np.float32)
        chirp1 = _tone(1200.0, 0.036)
        chirp2 = _tone(1500.0, 0.048)
        combo = np.concatenate([chirp1, gap, chirp2]) * (BEEP_TARGET_PEAK * vol)
        peak = float(np.max(np.abs(combo)))
        if peak > SAFETY_LIMITER_PEAK:
            combo = combo * (SAFETY_LIMITER_PEAK / peak)
        return combo.astype(np.float32)

    @staticmethod
    def generate_ptt_close_beep(
        sample_rate: int = 24000,
        beep_volume: float = 1.0,
        radio_volume: float = 1.0,
    ) -> np.ndarray:
        """Crisp 950 Hz closing squelch beep confirming end of transmission."""
        sr = max(8000, int(sample_rate))
        vol = max(0.0, min(1.5, float(beep_volume))) * max(0.5, min(1.35, float(radio_volume)))
        if vol <= 0.0:
            return np.zeros(0, dtype=np.float32)

        dur_s = 0.055
        n = max(32, int(sr * dur_s))
        t = np.linspace(0.0, dur_s, n, endpoint=False)
        tone = np.sin(2.0 * np.pi * 950.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1900.0 * t)
        squelch = np.random.normal(0.0, 0.12, n) * np.exp(-t * 140.0)
        sig = (0.88 * tone + 0.12 * squelch).astype(np.float32)
        fade = min(n // 4, max(8, int(sr * 0.005)))
        sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        mx = float(np.max(np.abs(sig))) or 1.0
        out = (sig / mx) * (BEEP_TARGET_PEAK * vol)
        peak = float(np.max(np.abs(out)))
        if peak > SAFETY_LIMITER_PEAK:
            out = out * (SAFETY_LIMITER_PEAK / peak)
        return out.astype(np.float32)

    @staticmethod
    def generate_lead_click(sample_rate: int) -> np.ndarray:
        """Crisp 25ms lead squelch chirp when radio opens."""
        num_samples = max(32, int(sample_rate * 0.025))
        t = np.linspace(0, 0.025, num_samples, endpoint=False)
        tone = np.sin(2 * np.pi * 1500 * t) * np.exp(-t * 95)
        noise = np.random.normal(0, 0.25, num_samples) * np.exp(-t * 180)
        burst = (0.75 * tone + 0.25 * noise).astype(np.float32)
        return burst / max(0.01, float(np.max(np.abs(burst)))) * BEEP_TARGET_PEAK

    @staticmethod
    def generate_tail_click(sample_rate: int) -> np.ndarray:
        """40ms closing squelch chirp when radio transmission finishes."""
        num_samples = max(32, int(sample_rate * 0.040))
        t = np.linspace(0, 0.040, num_samples, endpoint=False)
        tone = np.sin(2 * np.pi * 950 * t) * np.exp(-t * 75)
        noise = np.random.normal(0, 0.20, num_samples) * (t > 0.016)
        burst = (0.75 * tone + 0.25 * noise).astype(np.float32)
        return burst / max(0.01, float(np.max(np.abs(burst)))) * (BEEP_TARGET_PEAK * 0.85)


# ==============================================================================
# WINDOWS GAME AUDIO DUCKING (THREAD-SAFE COM + WASAPI)
# ==============================================================================

@contextlib.contextmanager
def _com_apartment():
    """Initializes COM safely on worker threads and balances with CoUninitialize."""
    initialized = False
    try:
        import comtypes
        comtypes.CoInitialize()
        initialized = True
    except OSError:
        # COM already initialized with another concurrency model on this thread
        initialized = False
    except Exception:
        initialized = False
    try:
        yield
    finally:
        if initialized:
            try:
                import comtypes
                comtypes.CoUninitialize()
            except Exception:
                pass


def _atexit_restore_ducker(ducker_ref: "weakref.ref[AudioDucker]") -> None:
    inst = ducker_ref()
    if inst is not None:
        inst.force_restore()


class AudioDucker:
    """
    Controls master audio volume of ACC target executables via Windows WASAPI / pycaw.
    Thread-safe COM handling, smooth attack/release volume ramps, watchdog timeout,
    and atexit fail-safe restoration.
    """

    def __init__(self, config: DuckingConfig):
        self.config = config
        self._is_ducked = False
        self._lock = threading.RLock()
        # Maps session key -> {"proc_name": str, "original_volume": float, "volume_iface": Any}
        self._saved_sessions: Dict[Any, Dict[str, Any]] = {}
        self._generation: int = 0
        self._watchdog_timer: Optional[threading.Timer] = None
        atexit.register(_atexit_restore_ducker, weakref.ref(self))

    @property
    def is_ducked(self) -> bool:
        return self._is_ducked

    def _resolve_target_names(self) -> List[str]:
        explicit_list = getattr(self.config, "target_processes", None)
        if explicit_list:
            names = [str(p).strip().lower() for p in explicit_list if str(p).strip()]
        else:
            single = str(getattr(self.config, "target_process", "") or "").strip().lower()
            default_lower = {p.lower() for p in DEFAULT_DUCKING_PROCESSES}
            if single and single not in default_lower:
                names = [single]
            else:
                names = [p.lower() for p in DEFAULT_DUCKING_PROCESSES]
        if not names:
            names = [p.lower() for p in DEFAULT_DUCKING_PROCESSES]
        return names

    def _matches_target(self, proc_name: str, targets: Sequence[str]) -> bool:
        low = proc_name.lower().strip()
        stem = low[:-4] if low.endswith(".exe") else low
        for t in targets:
            t_stem = t[:-4] if t.endswith(".exe") else t
            if low == t or stem == t_stem:
                return True
        return False

    def _find_matching_sessions_unlocked(self) -> List[Tuple[Any, str, Any]]:
        """Must be called inside `_com_apartment()`. Returns `(key, proc_name, SimpleAudioVolume)`."""
        targets = self._resolve_target_names()
        matches: List[Tuple[Any, str, Any]] = []
        try:
            from pycaw.pycaw import AudioUtilities
            sessions = AudioUtilities.GetAllSessions()
            for idx, session in enumerate(sessions or []):
                try:
                    proc = session.Process
                    if not proc:
                        continue
                    pname = str(proc.name() or "").strip()
                    if not pname or not self._matches_target(pname, targets):
                        continue
                    vol_iface = getattr(session, "SimpleAudioVolume", None)
                    if vol_iface is None:
                        continue
                    pid = getattr(proc, "pid", None)
                    sess_key = (int(pid) if pid is not None else idx, pname.lower(), idx)
                    matches.append((sess_key, pname, vol_iface))
                except Exception:
                    continue
        except Exception:
            pass
        return matches

    def _cancel_watchdog_unlocked(self) -> None:
        timer = self._watchdog_timer
        self._watchdog_timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _start_watchdog_unlocked(self) -> None:
        self._cancel_watchdog_unlocked()
        timeout_s = float(getattr(self.config, "watchdog_timeout_s", 25.0) or 25.0)
        if timeout_s <= 0:
            return
        timer = threading.Timer(timeout_s, self._watchdog_restore)
        timer.daemon = True
        timer.start()
        self._watchdog_timer = timer

    def _watchdog_restore(self) -> None:
        logger.warning("[AUDIO] Watchdog safety timeout expired — forcing ACC volume restore.")
        self.force_restore()

    def _ramp_volume(
        self,
        steps_list: List[Tuple[Any, float, float]],
        duration_ms: int,
        gen: int,
    ) -> None:
        """
        Smoothly interpolates master volume for each `(vol_iface, start_vol, end_vol)` tuple.
        Aborts cleanly if `_generation` changes (e.g. PTT barge-in).
        """
        if not steps_list:
            return
        dur = max(0, int(duration_ms))
        n_steps = max(1, min(16, dur // 15)) if dur >= 20 else 1
        step_sleep = (dur / 1000.0) / n_steps if n_steps > 1 else 0.0

        for step_idx in range(1, n_steps + 1):
            with self._lock:
                if self._generation != gen:
                    return
            alpha = step_idx / float(n_steps)
            for vol_iface, v0, v1 in steps_list:
                val = max(0.0, min(1.0, v0 + (v1 - v0) * alpha))
                try:
                    vol_iface.SetMasterVolume(val, None)
                except Exception:
                    pass
            if step_idx < n_steps and step_sleep > 0:
                time.sleep(step_sleep)

    def duck(self, reason: str = "radio"):
        """Attenuates target ACC WASAPI sessions smoothly down to `orig * duck_volume`."""
        if not getattr(self.config, "enabled", True):
            return

        with self._lock:
            self._generation += 1
            gen = self._generation
            self._start_watchdog_unlocked()
            already_ducked = self._is_ducked
            duck_mult = max(0.05, min(0.95, float(getattr(self.config, "duck_volume", 0.25))))
            ramp_down_ms = int(getattr(self.config, "ramp_down_ms", 50) or 0)

        with _com_apartment():
            matches = self._find_matching_sessions_unlocked()
            ramp_items: List[Tuple[Any, float, float]] = []
            logged_names = set()

            with self._lock:
                if self._generation != gen:
                    return
                if not matches:
                    if not already_ducked:
                        self._is_ducked = True
                    return

                for sess_key, pname, vol_iface in matches:
                    try:
                        cur_vol = max(0.0, min(1.0, float(vol_iface.GetMasterVolume())))
                    except Exception:
                        continue
                    existing = self._saved_sessions.get(sess_key)
                    orig_vol = existing["original_volume"] if existing else cur_vol
                    self._saved_sessions[sess_key] = {
                        "proc_name": pname,
                        "original_volume": orig_vol,
                        "volume_iface": vol_iface,
                    }
                    target_vol = max(0.0, min(1.0, orig_vol * duck_mult))
                    ramp_items.append((vol_iface, cur_vol, target_vol))
                    if not already_ducked and pname.lower() not in logged_names:
                        logged_names.add(pname.lower())
                        logger.info(
                            "[AUDIO] Ducking %s: %d%% -> %d%% (%s)",
                            pname,
                            round(orig_vol * 100),
                            round(target_vol * 100),
                            reason,
                        )
                self._is_ducked = True

            if ramp_items:
                self._ramp_volume(ramp_items, ramp_down_ms, gen)

    def restore(self, hold_ms: int = 0):
        """Smoothly restores target ACC WASAPI sessions back to captured original volumes."""
        with self._lock:
            self._cancel_watchdog_unlocked()
            if not self._is_ducked and not self._saved_sessions:
                return
            self._generation += 1
            gen = self._generation
            ramp_up_ms = int(getattr(self.config, "ramp_up_ms", 350) or 0)
            saved_copy = dict(self._saved_sessions)

        try:
            if hold_ms > 0:
                time.sleep(hold_ms / 1000.0)
                with self._lock:
                    if self._generation != gen:
                        return

            if not saved_copy:
                return

            with _com_apartment():
                live_matches = {k: (pname, v) for k, pname, v in self._find_matching_sessions_unlocked()}
                ramp_items: List[Tuple[Any, float, float]] = []
                logged_names = set()

                for sess_key, info in saved_copy.items():
                    pname = info["proc_name"]
                    orig_vol = float(info["original_volume"])
                    vol_iface = live_matches.get(sess_key, (None, None))[1] or info.get("volume_iface")
                    if vol_iface is None:
                        continue
                    try:
                        cur_vol = max(0.0, min(1.0, float(vol_iface.GetMasterVolume())))
                    except Exception:
                        cur_vol = max(0.0, min(1.0, orig_vol * float(getattr(self.config, "duck_volume", 0.25))))
                    ramp_items.append((vol_iface, cur_vol, orig_vol))
                    if pname.lower() not in logged_names:
                        logged_names.add(pname.lower())
                        logger.info("[AUDIO] Restored %s -> %d%%", pname, round(orig_vol * 100))

                if ramp_items:
                    self._ramp_volume(ramp_items, ramp_up_ms, gen)
        finally:
            with self._lock:
                if self._generation == gen:
                    self._saved_sessions.clear()
                    self._is_ducked = False

    def force_restore(self) -> None:
        """Immediate failsafe restoration (used on shutdown/watchdog)."""
        with self._lock:
            saved_copy = dict(self._saved_sessions)
            self._cancel_watchdog_unlocked()
            self._generation += 1
            self._saved_sessions.clear()
            self._is_ducked = False
        if not saved_copy:
            return
        with _com_apartment():
            live_matches = {k: (pname, v) for k, pname, v in self._find_matching_sessions_unlocked()}
            for sess_key, info in saved_copy.items():
                orig_vol = float(info["original_volume"])
                vol_iface = live_matches.get(sess_key, (None, None))[1] or info.get("volume_iface")
                if vol_iface is not None:
                    try:
                        vol_iface.SetMasterVolume(max(0.0, min(1.0, orig_vol)), None)
                        logger.info("[AUDIO] Restored %s -> %d%%", info["proc_name"], round(orig_vol * 100))
                    except Exception:
                        pass


# ==============================================================================
# IN-MEMORY AUDIO RECORDER (RING BUFFER + WAV EXPORT)
# ==============================================================================

class AudioRecorder:
    """
    Records microphone input into RAM with a rolling 300ms pre-roll ring buffer.
    Exports cleanly to in-memory WAV byte buffer (io.BytesIO).
    """

    def __init__(self, config: AudioConfig):
        self.config = config
        self.sample_rate = config.recording_sample_rate
        self._pre_roll_samples = int(self.sample_rate * 0.3)
        self._ring_buffer = collections.deque(maxlen=self._pre_roll_samples)
        self._active_buffer: list[np.ndarray] = []
        self._is_recording = False
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()

    def _audio_callback(self, indata, frames, time_info, status):
        """sounddevice InputStream callback receiving audio chunks from microphone."""
        if indata is not None and len(indata) > 0:
            samples = indata[:, 0].copy()
            self.feed_samples(samples)

    def start_stream(self):
        """Starts real microphone audio capture stream."""
        with self._lock:
            if self._stream is None:
                try:
                    self._stream = sd.InputStream(
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=self.config.input_device_index,
                        callback=self._audio_callback,
                    )
                    self._stream.start()
                except Exception:
                    self._stream = None

    def stop_stream(self):
        """Stops and closes real microphone audio capture stream."""
        with self._lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None

    def start_recording(self):
        with self._lock:
            self._is_recording = True
            if self._ring_buffer:
                self._active_buffer = [np.array(self._ring_buffer, dtype=np.float32)]
            else:
                self._active_buffer = []

    def stop_recording(self):
        with self._lock:
            self._is_recording = False

    def feed_samples(self, samples: np.ndarray):
        """Feeds raw float32 samples to the recorder."""
        with self._lock:
            if self._is_recording:
                self._active_buffer.append(samples)
            else:
                for s in samples:
                    self._ring_buffer.append(s)

    def get_recorded_wav(self) -> Tuple[io.BytesIO, float]:
        """Concatenates recorded chunks into an in-memory WAV buffer."""
        with self._lock:
            if not self._active_buffer:
                empty_wav = io.BytesIO()
                wavfile.write(empty_wav, self.sample_rate, np.zeros(0, dtype=np.int16))
                empty_wav.seek(0)
                return empty_wav, 0.0

            all_samples = np.concatenate(self._active_buffer)
            duration_s = len(all_samples) / float(self.sample_rate)

            pcm16 = (np.clip(all_samples, -1.0, 1.0) * 32767).astype(np.int16)

            wav_io = io.BytesIO()
            wavfile.write(wav_io, self.sample_rate, pcm16)
            wav_io.seek(0)
            return wav_io, duration_s

    def clear(self):
        with self._lock:
            self._active_buffer.clear()
            self._ring_buffer.clear()


# ==============================================================================
# IN-MEMORY AUDIO PLAYER (DEVICE-TARGETED WITH PREEMPTION)
# ==============================================================================

class AudioPlayer:
    """
    Thread-safe sounddevice audio player supporting device selection and instant barge-in.
    """

    def __init__(self, output_device: Optional[int] = None):
        self.output_device = output_device
        self._is_playing = False
        self._play_lock = threading.Lock()
        self._play_gen = 0

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def play(self, pcm_data: np.ndarray, sample_rate: int, blocking: bool = False):
        """Plays 1D Float32 PCM numpy array on the configured output device."""
        if len(pcm_data) == 0:
            return

        contig_pcm = np.ascontiguousarray(pcm_data, dtype=np.float32)
        if contig_pcm.ndim == 1:
            contig_pcm = contig_pcm.reshape(-1, 1)

        with self._play_lock:
            self._play_gen += 1
            self._is_playing = True
            try:
                try:
                    sd.play(contig_pcm, samplerate=int(sample_rate), device=self.output_device)
                except Exception:
                    # Fallback cleanly if custom device index is disconnected
                    sd.play(contig_pcm, samplerate=int(sample_rate), device=None)
                if blocking:
                    sd.wait()
                    self._is_playing = False
            except Exception:
                self._is_playing = False

    def stop(self):
        """Instant preemption: immediately cancels any ongoing audio playback."""
        try:
            sd.stop()
        except Exception:
            pass
        self._is_playing = False
