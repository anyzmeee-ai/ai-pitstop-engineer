"""
Audio Capture, Windows WASAPI Audio Ducking (pycaw), Vocal Cut-Through DSP,
Crisp PTT Beep Synthesizer, and Device-Targeted Playback.
Pure in-memory audio buffers with zero disk writes.
"""

import atexit
import base64
import collections
import contextlib
from dataclasses import dataclass, field
import io
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
import wave
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
import sounddevice as sd

from src.config import (
    ALWAYS_ON_DUCK_VOLUME,
    AudioConfig,
    DEFAULT_DUCKING_PROCESSES,
    DSPConfig,
    DuckingConfig,
)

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


def trim_silence_pcm(
    pcm_data: np.ndarray,
    sample_rate: int = 16000,
    threshold: float = 0.012,
    pad_ms: float = 80.0,
) -> np.ndarray:
    """
    Trims leading and trailing microphone silence around speech while preserving `pad_ms` margin,
    shrinking compact 16 kHz WAV uploads cleanly without clipping consonants.
    """
    if pcm_data is None or len(pcm_data) == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.asarray(pcm_data, dtype=np.float32).flatten()
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak <= 1e-6:
        return arr
    eff_thresh = min(float(threshold), peak * 0.25)
    nz = np.where(np.abs(arr) > eff_thresh)[0]
    if len(nz) == 0:
        return arr
    sr = max(8000, int(sample_rate or 16000))
    pad = max(0, int(sr * (float(pad_ms) / 1000.0)))
    start = max(0, int(nz[0]) - pad)
    end = min(len(arr), int(nz[-1]) + pad + 1)
    trimmed = arr[start:end]
    # Guarantee minimum 100ms slice if speech pulse was minuscule
    if len(trimmed) < int(sr * 0.1):
        return arr
    return np.ascontiguousarray(trimmed, dtype=np.float32)


def encode_pcm16_wav_bytes(
    pcm_data: np.ndarray,
    sample_rate: int = 16000,
    trim_silence: bool = True,
) -> Tuple[io.BytesIO, float]:
    """Encodes Float32 mono PCM into a compact 16-bit PCM WAV buffer and returns `(buf, duration_s)`."""
    arr = np.asarray(pcm_data, dtype=np.float32).flatten() if pcm_data is not None else np.zeros(0, dtype=np.float32)
    sr = max(8000, int(sample_rate or 16000))
    if trim_silence and len(arr) > 0:
        arr = trim_silence_pcm(arr, sample_rate=sr)
    duration_s = float(len(arr)) / float(sr) if len(arr) > 0 else 0.0
    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    buf.seek(0)
    return buf, duration_s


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


def is_valid_wav_bytes(wav_bytes: Optional[bytes]) -> bool:
    """Returns True when `wav_bytes` contains a non-empty RIFF/WAVE header + payload."""
    if not wav_bytes or len(wav_bytes) <= 44:
        return False
    return wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"


def read_cached_wav_base64(cache_path: Path) -> Optional[str]:
    """Reads a cached WAV file and returns a `data:audio/wav;base64,...` URI if valid."""
    try:
        if not cache_path.exists():
            return None
        wav_bytes = cache_path.read_bytes()
        if not is_valid_wav_bytes(wav_bytes):
            return None
        return "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii")
    except Exception:
        return None


def write_cached_wav_from_base64(cache_path: Path, wav_data_uri: str) -> bool:
    """Atomically saves a `data:audio/wav;base64,...` URI as a valid WAV file on disk."""
    if not wav_data_uri or "," not in wav_data_uri:
        return False
    try:
        wav_bytes = base64.b64decode(wav_data_uri.split(",", 1)[1])
        if not is_valid_wav_bytes(wav_bytes):
            return False
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".wav.tmp")
        tmp_path.write_bytes(wav_bytes)
        os.replace(tmp_path, cache_path)
        return True
    except Exception:
        return False


def process_tts_pcm_samples(
    pcm_data: np.ndarray,
    dsp: Optional["RadioDSPFilter"] = None,
    src_sample_rate: int = 24000,
    target_sample_rate: int = 24000,
    radio_volume: float = 1.35,
    dsp_enabled: bool = True,
    tail_pcm: Optional[np.ndarray] = None,
    include_base64: bool = True,
) -> Tuple[np.ndarray, int, str]:
    """
    Shared pit-wall DSP processor for BOTH Cloud Edge-TTS and Local Kokoro PCM output:
    resamples if needed, applies bandpass + vocal presence EQ + RMS leveling + limiter +
    optional closing squelch beep, and returns `(float32_pcm, sample_rate, wav_data_uri)`.
    """
    out_sr = max(8000, int(target_sample_rate or 24000))
    in_sr = max(8000, int(src_sample_rate or out_sr))
    pcm = np.asarray(pcm_data, dtype=np.float32).flatten() if pcm_data is not None else np.zeros(0, dtype=np.float32)
    if len(pcm) == 0:
        return pcm, out_sr, ""

    if in_sr != out_sr:
        new_len = max(1, int(round(len(pcm) * float(out_sr) / float(in_sr))))
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)

    if dsp_enabled and dsp is not None:
        processed = dsp.apply(pcm, out_sr, radio_volume=radio_volume)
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

    b64 = encode_pcm_to_wav_base64(final_pcm, out_sr) if include_base64 else ""
    return final_pcm, out_sr, b64


def process_tts_mp3_bytes(
    mp3_bytes: bytes,
    dsp: Optional["RadioDSPFilter"] = None,
    sample_rate: int = 24000,
    radio_volume: float = 1.35,
    dsp_enabled: bool = True,
    tail_pcm: Optional[np.ndarray] = None,
    include_base64: bool = True,
) -> Tuple[np.ndarray, int, str]:
    """
    Decodes Edge-TTS MP3 in RAM, applies shared radio DSP + optional closing squelch,
    and returns `(float32_pcm, sample_rate, wav_data_uri)`.
    """
    pcm = decode_mp3_bytes_to_pcm(mp3_bytes, sample_rate=sample_rate)
    return process_tts_pcm_samples(
        pcm,
        dsp=dsp,
        src_sample_rate=sample_rate,
        target_sample_rate=sample_rate,
        radio_volume=radio_volume,
        dsp_enabled=dsp_enabled,
        tail_pcm=tail_pcm,
        include_base64=include_base64,
    )


_HOST_SUFFIX_RE = re.compile(
    r"\s*(?:\[(?:Windows\s+WASAPI|Windows\s+DirectSound|Windows\s+WDM-KS|MME|Core\s*Audio|ALSA|PulseAudio|JACK)\]"
    r"|\((?:Windows\s+WASAPI|Windows\s+DirectSound|Windows\s+WDM-KS|MME)\))\s*$",
    re.IGNORECASE,
)
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")
_PIN_ROLE_RE = re.compile(r"\b(?:capture|output)\)$", re.IGNORECASE)
_VIRTUAL_MAPPER_NAMES = (
    "microsoft sound mapper",
    "primary sound capture driver",
    "primary sound driver",
)


def _clean_audio_device_name(raw_name: str) -> str:
    """Normalizes device labels by collapsing whitespace and stripping host API suffixes."""
    cleaned = str(raw_name or "").replace("\r", " ").replace("\n", " ").strip()
    cleaned = _HOST_SUFFIX_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _host_api_rank(api_name: str) -> Optional[int]:
    """
    Returns preference rank for PortAudio host APIs:
      0 = Windows WASAPI (preferred exclusive when present)
      1 = Windows DirectSound (fallback)
      2 = MME (legacy fallback)
      3 = Other non-Windows host APIs
      None = Windows WDM-KS (always excluded)
    """
    low = (api_name or "").strip().lower()
    if "wdm-ks" in low or "wdm_ks" in low:
        return None
    if "wasapi" in low:
        return 0
    if "directsound" in low:
        return 1
    if low == "mme" or "mme" in low:
        return 2
    return 3


def _is_valid_physical_audio_device(raw_name: str, clean_name: str, api_name: str) -> bool:
    """Filters out WDM-KS kernel pins, virtual OS mappers, and malformed blank device labels."""
    if _host_api_rank(api_name) is None:
        return False
    if not clean_name:
        return False
    raw_low = str(raw_name or "").lower()
    clean_low = clean_name.lower()
    if "@system32\\" in raw_low or "bthhfenum.sys" in raw_low:
        return False
    if _EMPTY_PARENS_RE.search(clean_name):
        return False
    if any(mapper in clean_low for mapper in _VIRTUAL_MAPPER_NAMES):
        return False
    if _PIN_ROLE_RE.search(clean_name):
        return False
    if re.match(r"^(?:input|output)\s*\d*$", clean_low):
        return False
    return True


def list_audio_devices() -> Dict[str, List[dict]]:
    """
    Enumerates clean, deduplicated physical input/output audio devices via sounddevice.
    Strictly prefers Windows WASAPI when available, falls back to DirectSound/MME only
    when no WASAPI devices exist, and always excludes WDM-KS pins & OS virtual mappers.
    """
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

        api_names: Dict[int, str] = {}
        api_ranks: Dict[int, Optional[int]] = {}
        wasapi_def_in: Optional[int] = None
        wasapi_def_out: Optional[int] = None
        for api_idx, api_info in enumerate(hostapis):
            aname = str((api_info or {}).get("name", "") or "")
            api_names[api_idx] = aname
            rank = _host_api_rank(aname)
            api_ranks[api_idx] = rank
            if rank == 0:
                if wasapi_def_in is None:
                    wasapi_def_in = (api_info or {}).get("default_input_device")
                if wasapi_def_out is None:
                    wasapi_def_out = (api_info or {}).get("default_output_device")

        in_candidates: List[Tuple[int, int, str, str, bool]] = []
        out_candidates: List[Tuple[int, int, str, str, bool]] = []

        for idx, dev in enumerate(devices):
            if not isinstance(dev, dict):
                continue
            api_idx = int(dev.get("hostapi", 0) or 0)
            api_name = api_names.get(api_idx, "")
            rank = api_ranks.get(api_idx, _host_api_rank(api_name))
            if rank is None:
                continue

            raw_name = str(dev.get("name") or "")
            clean_name = _clean_audio_device_name(raw_name)
            if not _is_valid_physical_audio_device(raw_name, clean_name, api_name):
                continue

            is_def_in = idx == default_in or (wasapi_def_in is not None and idx == wasapi_def_in)
            is_def_out = idx == default_out or (wasapi_def_out is not None and idx == wasapi_def_out)

            if int(dev.get("max_input_channels", 0) or 0) > 0:
                in_candidates.append((rank, idx, clean_name, api_name, is_def_in))
            if int(dev.get("max_output_channels", 0) or 0) > 0:
                out_candidates.append((rank, idx, clean_name, api_name, is_def_out))

        def _finalize_direction(cands: List[Tuple[int, int, str, str, bool]]) -> List[dict]:
            if not cands:
                return []
            best_rank = min(c[0] for c in cands)
            filtered = [c for c in cands if c[0] == best_rank]
            seen = set()
            result: List[dict] = []
            for _, idx, clean_name, api_name, is_def in sorted(filtered, key=lambda c: c[1]):
                norm_key = clean_name.lower()
                if norm_key in seen:
                    continue
                seen.add(norm_key)
                result.append({
                    "index": int(idx),
                    "name": clean_name,
                    "hostapi": api_name,
                    "is_default": bool(is_def),
                })
            return result

        inputs = _finalize_direction(in_candidates)
        outputs = _finalize_direction(out_candidates)
    except Exception:
        pass
    return {"inputs": inputs, "outputs": outputs}


def _resolve_audio_device_index(device_name: Optional[str], direction: str) -> Optional[int]:
    """Resolves clean WASAPI-preferred sounddevice index by name; None for System default."""
    name = _clean_audio_device_name(device_name or "")
    if not name or name.lower() == "system default":
        return None
    target_low = name.lower()
    devs = list_audio_devices().get(direction, [])
    for dev in devs:
        if dev["name"].lower() == target_low:
            return int(dev["index"])
    for dev in devs:
        if target_low in dev["name"].lower():
            return int(dev["index"])
    return None


def resolve_input_device_index(device_name: Optional[str]) -> Optional[int]:
    """Resolves sounddevice input device index by name; returns None for System default."""
    return _resolve_audio_device_index(device_name, "inputs")


def resolve_output_device_index(device_name: Optional[str]) -> Optional[int]:
    """Resolves sounddevice output device index by name; returns None for System default."""
    return _resolve_audio_device_index(device_name, "outputs")


def sanitize_audio_device_config(audio_cfg: Optional[AudioConfig]) -> Optional[AudioConfig]:
    """
    Verifies saved input/output device indices on startup.
    Re-maps renamed/renumbered indices by device name if present, or gracefully falls
    back to System default (index=None, name='System default') if unplugged or invalid.
    """
    if audio_cfg is None:
        return None
    try:
        hostapis = list(sd.query_hostapis())
        devices = list(sd.query_devices())
    except Exception:
        audio_cfg.input_device_index = None
        audio_cfg.output_device_index = None
        return audio_cfg

    listed = list_audio_devices()

    def _validate_dir(saved_idx: Optional[int], saved_name: str, direction: str, ch_key: str) -> Tuple[Optional[int], str]:
        clean_saved_name = _clean_audio_device_name(saved_name or "")
        is_default_name = (not clean_saved_name) or clean_saved_name.lower() == "system default"

        if saved_idx is None and is_default_name:
            return None, "System default"

        # First attempt to match by saved name among active WASAPI/clean physical devices
        if not is_default_name:
            resolved = _resolve_audio_device_index(clean_saved_name, direction)
            if resolved is not None:
                matched_dev = next((d for d in listed.get(direction, []) if d["index"] == resolved), None)
                return resolved, (matched_dev["name"] if matched_dev else clean_saved_name)

        # Next check whether the explicit saved integer index still exists & matches channel direction
        if saved_idx is not None:
            try:
                idx_int = int(saved_idx)
            except (TypeError, ValueError):
                idx_int = -1
            if 0 <= idx_int < len(devices):
                dev = devices[idx_int] or {}
                api_idx = int(dev.get("hostapi", 0) or 0)
                api_name = str((hostapis[api_idx] or {}).get("name", "")) if 0 <= api_idx < len(hostapis) else ""
                raw_dev_name = str(dev.get("name") or "")
                clean_dev_name = _clean_audio_device_name(raw_dev_name)
                if (
                    int(dev.get(ch_key, 0) or 0) > 0
                    and _is_valid_physical_audio_device(raw_dev_name, clean_dev_name, api_name)
                ):
                    return idx_int, clean_dev_name

        logger.warning(
            "Saved %s device (index=%r, name=%r) is disconnected or invalid; falling back to System default.",
            direction,
            saved_idx,
            saved_name,
        )
        return None, "System default"

    audio_cfg.input_device_index, audio_cfg.input_device_name = _validate_dir(
        getattr(audio_cfg, "input_device_index", None),
        getattr(audio_cfg, "input_device_name", "System default"),
        "inputs",
        "max_input_channels",
    )
    audio_cfg.output_device_index, audio_cfg.output_device_name = _validate_dir(
        getattr(audio_cfg, "output_device_index", None),
        getattr(audio_cfg, "output_device_name", "System default"),
        "outputs",
        "max_output_channels",
    )
    return audio_cfg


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
        self._active_holders: Set[str] = set()
        self._generation: int = 0
        self._watchdog_timer: Optional[threading.Timer] = None
        atexit.register(_atexit_restore_ducker, weakref.ref(self))

    @property
    def is_ducked(self) -> bool:
        return self._is_ducked

    @property
    def active_holders(self) -> Set[str]:
        with self._lock:
            return set(self._active_holders)

    def acquire_duck(self, holder_id: str = "radio") -> bool:
        """
        Reference-counted duck acquire so back-to-back radio clips / PTT holds
        keep ACC smoothly at 50% without volume pumping between items.
        """
        hid = str(holder_id or "radio")
        with self._lock:
            newly_added = hid not in self._active_holders
            self._active_holders.add(hid)
        self.duck(reason=hid)
        return newly_added

    def release_duck(
        self,
        holder_id: str = "radio",
        hold_ms: int = 0,
        ramp_up_ms: Optional[int] = None,
    ) -> bool:
        """
        Releases a reference-counted duck holder; restores game volume to 100%
        only once ALL active holders are released.
        """
        hid = str(holder_id or "radio")
        with self._lock:
            self._active_holders.discard(hid)
            if self._active_holders:
                return False
        self.restore(hold_ms=hold_ms, ramp_up_ms=ramp_up_ms)
        return True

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
        """Always-on built-in WASAPI ducking: attenuates target ACC sessions smoothly down to 50%."""
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._start_watchdog_unlocked()
            already_ducked = self._is_ducked
            # Locked at 50% during any radio activity
            duck_mult = ALWAYS_ON_DUCK_VOLUME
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

    def restore(self, hold_ms: int = 0, ramp_up_ms: Optional[int] = None):
        """Smoothly restores target ACC WASAPI sessions back to captured original volumes when idle."""
        with self._lock:
            if self._active_holders:
                # Another channel/holder is still active; defer restore to release_duck()
                return
            self._cancel_watchdog_unlocked()
            if not self._is_ducked and not self._saved_sessions:
                return
            self._generation += 1
            gen = self._generation
            ramp_up_ms = int(ramp_up_ms) if ramp_up_ms is not None else int(getattr(self.config, "ramp_up_ms", 350) or 0)
            saved_copy = dict(self._saved_sessions)

        try:
            if hold_ms > 0:
                time.sleep(hold_ms / 1000.0)
                with self._lock:
                    if self._generation != gen or self._active_holders:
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
                        cur_vol = max(0.0, min(1.0, orig_vol * ALWAYS_ON_DUCK_VOLUME))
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
            self._active_holders.clear()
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
        """Starts real microphone audio capture stream, falling back to default if saved index is invalid."""
        with self._lock:
            if self._stream is None:
                target_dev = self.config.input_device_index
                try:
                    self._stream = sd.InputStream(
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=target_dev,
                        callback=self._audio_callback,
                    )
                    self._stream.start()
                except Exception:
                    self._stream = None
                    if target_dev is not None:
                        try:
                            self._stream = sd.InputStream(
                                samplerate=self.sample_rate,
                                channels=1,
                                dtype="float32",
                                device=None,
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

    def get_recorded_wav(self, trim_silence: bool = True) -> Tuple[io.BytesIO, float]:
        """Concatenates recorded chunks into a trimmed compact 16 kHz mono WAV buffer."""
        with self._lock:
            if not self._active_buffer:
                empty_wav = io.BytesIO()
                wavfile.write(empty_wav, self.sample_rate, np.zeros(0, dtype=np.int16))
                empty_wav.seek(0)
                return empty_wav, 0.0

            all_samples = np.concatenate(self._active_buffer)
            return encode_pcm16_wav_bytes(all_samples, sample_rate=self.sample_rate, trim_silence=trim_silence)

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


# ==============================================================================
# SINGLE-CHANNEL SERIALIZED RADIO AUDIO QUEUE
# ==============================================================================

@dataclass
class RadioQueueItem:
    pcm_data: np.ndarray
    sample_rate: int
    channel: str = "engineer"          # "spotter" | "engineer" | "alert"
    text: str = ""
    priority: int = 1                  # 0 = spotter/urgent, 1 = engineer
    created_at: float = 0.0
    max_age_s: Optional[float] = None  # e.g. 2.0s max shelf life for spotter calls
    on_start: Optional[Callable[[], None]] = None
    on_complete: Optional[Callable[[bool], None]] = None
    _seq: int = 0


class RadioAudioQueue:
    """
    Single-channel serialized playback queue shared by Spotter and AI Race Engineer.
    Guarantees zero overlapping voices, ~150ms spacing between consecutive clips,
    priority ordering with 2.0s stale-spotter expiry, and continuous 50% ducking
    across back-to-back clips via reference-counted AudioDucker holds.
    """

    def __init__(
        self,
        player: AudioPlayer,
        ducker: Optional[AudioDucker] = None,
        inter_clip_gap_s: float = 0.15,
        time_fn: Callable[[], float] = time.monotonic,
        auto_start: bool = True,
    ):
        self.player = player
        self.ducker = ducker
        self.inter_clip_gap_s = max(0.0, float(inter_clip_gap_s))
        self._time_fn = time_fn

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: List[RadioQueueItem] = []
        self._seq_counter: int = 0
        self._is_playing: bool = False
        self._current_item: Optional[RadioQueueItem] = None
        self._stopped: bool = False
        self._last_clip_end_wall: float = 0.0
        # Active WebView/browser audio leases keyed by claim_id -> expiry wall timestamp
        self._external_claims: Dict[str, float] = {}
        self._worker: Optional[threading.Thread] = None

        if auto_start:
            self.start()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            self._prune_expired_external_claims_unlocked()
            return self._is_playing or bool(self._external_claims)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def is_busy(self) -> bool:
        with self._lock:
            self._prune_expired_external_claims_unlocked()
            return self._is_playing or len(self._queue) > 0 or bool(self._external_claims)

    @property
    def current_channel(self) -> Optional[str]:
        with self._lock:
            if self._current_item is not None:
                return self._current_item.channel
            self._prune_expired_external_claims_unlocked()
            if self._external_claims:
                return "engineer"
            return None

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stopped = False
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="RaceEng-RadioAudioQueue",
                daemon=True,
            )
            self._worker.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        dropped: List[RadioQueueItem] = []
        with self._lock:
            self._stopped = True
            dropped = list(self._queue)
            self._queue.clear()
            ext_keys = list(self._external_claims.keys())
            self._external_claims.clear()
            self._cond.notify_all()
            worker = self._worker

        try:
            self.player.stop()
        except Exception:
            pass

        for item in dropped:
            self._safe_invoke_complete(item, False)
            if self.ducker is not None:
                try:
                    self.ducker.release_duck(f"rq:{item._seq}")
                except Exception:
                    pass
        if self.ducker is not None:
            for cid in ext_keys:
                try:
                    self.ducker.release_duck(f"ext:{cid}")
                except Exception:
                    pass

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=timeout_s)

    def _prune_expired_external_claims_unlocked(self) -> None:
        if not self._external_claims:
            return
        now_wall = time.monotonic()
        expired = [k for k, exp in self._external_claims.items() if now_wall >= exp]
        for k in expired:
            self._external_claims.pop(k, None)
            if self.ducker is not None:
                try:
                    self.ducker.release_duck(f"ext:{k}")
                except Exception:
                    pass

    def _insert_sorted_unlocked(self, item: RadioQueueItem) -> None:
        """Maintains `(priority, _seq)` ordering so Spotter (0) preempts queued Engineer (1)."""
        idx = len(self._queue)
        for i, existing in enumerate(self._queue):
            if (item.priority, item._seq) < (existing.priority, existing._seq):
                idx = i
                break
        self._queue.insert(idx, item)

    @staticmethod
    def _safe_invoke_start(item: RadioQueueItem) -> None:
        if item.on_start is not None:
            try:
                item.on_start()
            except Exception:
                pass

    @staticmethod
    def _safe_invoke_complete(item: RadioQueueItem, played: bool) -> None:
        if item.on_complete is not None:
            try:
                item.on_complete(played)
            except Exception:
                pass

    def enqueue(
        self,
        pcm_data: Optional[np.ndarray],
        sample_rate: int = 24000,
        channel: str = "engineer",
        *,
        text: str = "",
        priority: Optional[int] = None,
        max_age_s: Optional[float] = None,
        on_start: Optional[Callable[[], None]] = None,
        on_complete: Optional[Callable[[bool], None]] = None,
    ) -> RadioQueueItem:
        chan = str(channel or "engineer").lower()
        if priority is not None:
            prio = int(priority)
        elif chan == "spotter":
            prio = 0
        elif chan in ("update", "race_update"):
            prio = 2
        else:
            prio = 1

        if max_age_s is not None:
            age_limit = max_age_s
        elif chan == "spotter":
            age_limit = 2.0
        elif chan in ("update", "race_update"):
            age_limit = 15.0
        else:
            age_limit = None
        created = float(self._time_fn())

        item = RadioQueueItem(
            pcm_data=pcm_data if pcm_data is not None else np.zeros(0, dtype=np.float32),
            sample_rate=int(sample_rate or 24000),
            channel=chan,
            text=str(text or ""),
            priority=prio,
            created_at=created,
            max_age_s=age_limit,
            on_start=on_start,
            on_complete=on_complete,
        )

        if item.pcm_data is None or len(item.pcm_data) == 0:
            self._safe_invoke_complete(item, False)
            return item

        with self._lock:
            self._seq_counter += 1
            item._seq = self._seq_counter
            if self._stopped:
                self._safe_invoke_complete(item, False)
                return item
            holder_id = f"rq:{item._seq}"
            self._insert_sorted_unlocked(item)
            self._cond.notify_all()

        # Acquire duck holder outside queue lock so worker playback/wait never blocks enqueue()
        if self.ducker is not None:
            try:
                self.ducker.acquire_duck(holder_id)
            except Exception:
                pass

        return item

    def cancel_channel(self, channel: str, *, stop_current: bool = True) -> int:
        """Drops queued items for `channel` and optionally interrupts active playback of that channel."""
        chan = str(channel or "").strip().lower()
        dropped: List[RadioQueueItem] = []
        stop_active = False
        with self._lock:
            kept: List[RadioQueueItem] = []
            for it in self._queue:
                if it.channel == chan:
                    dropped.append(it)
                else:
                    kept.append(it)
            self._queue = kept
            if stop_current and self._is_playing and self._current_item is not None and self._current_item.channel == chan:
                stop_active = True
            if dropped:
                self._cond.notify_all()

        if stop_active:
            try:
                self.player.stop()
            except Exception:
                pass

        for item in dropped:
            self._safe_invoke_complete(item, False)
            if self.ducker is not None:
                try:
                    self.ducker.release_duck(f"rq:{item._seq}")
                except Exception:
                    pass
        return len(dropped)

    def wait_until_idle(self, timeout_s: float = 5.0) -> bool:
        """Blocks until queued & currently playing items finish."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._lock:
            while not self._stopped:
                self._prune_expired_external_claims_unlocked()
                if not self._is_playing and not self._queue and not self._external_claims:
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=min(0.1, rem))
        return True

    def wait_for_spotter_idle(self, timeout_s: float = 4.0) -> bool:
        """Waits only until active/pending Spotter items finish before starting Web Engineer playback."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._lock:
            while not self._stopped:
                spotter_busy = (
                    (self._is_playing and self._current_item is not None and self._current_item.channel == "spotter")
                    or any(it.channel == "spotter" for it in self._queue)
                )
                if not spotter_busy and not self._is_playing:
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=min(0.05, rem))
        return True

    def begin_external_playback(
        self,
        claim_id: str = "web_radio",
        wait_timeout_s: float = 5.0,
        lease_timeout_s: float = 12.0,
    ) -> bool:
        """
        Arbitrates single-channel exclusivity for Chromium/WebView `<audio>` playback.
        Holds external ducking continuously, waits for any active Spotter/native clip to finish,
        and pauses subsequent Spotter calls until `<audio>` completes.
        """
        cid = str(claim_id or "web_radio")
        if self.ducker is not None:
            try:
                self.ducker.acquire_duck(f"ext:{cid}")
            except Exception:
                pass
        self.wait_for_spotter_idle(timeout_s=wait_timeout_s)

        with self._lock:
            if self._last_clip_end_wall > 0.0 and self.inter_clip_gap_s > 0.0:
                gap_rem = self.inter_clip_gap_s - (time.monotonic() - self._last_clip_end_wall)
            else:
                gap_rem = 0.0
            self._external_claims[cid] = time.monotonic() + max(1.0, float(lease_timeout_s))
            self._cond.notify_all()

        if gap_rem > 0:
            time.sleep(min(0.25, gap_rem))
        return True

    def end_external_playback(self, claim_id: str = "web_radio") -> None:
        """Releases WebView audio claim so queued Spotter callouts can play after ~150ms gap."""
        cid = str(claim_id or "web_radio")
        with self._lock:
            self._external_claims.pop(cid, None)
            self._last_clip_end_wall = time.monotonic()
            self._cond.notify_all()

        if self.ducker is not None:
            try:
                self.ducker.release_duck(f"ext:{cid}")
            except Exception:
                pass

    def _worker_loop(self) -> None:
        while True:
            item: Optional[RadioQueueItem] = None
            gap_wait_s = 0.0

            with self._lock:
                while not self._stopped:
                    self._prune_expired_external_claims_unlocked()
                    if self._queue and not self._external_claims:
                        item = self._queue.pop(0)
                        self._current_item = item
                        self._is_playing = True
                        if self._last_clip_end_wall > 0.0 and self.inter_clip_gap_s > 0.0:
                            elapsed_wall = time.monotonic() - self._last_clip_end_wall
                            if elapsed_wall < self.inter_clip_gap_s:
                                gap_wait_s = self.inter_clip_gap_s - elapsed_wall
                        break
                    self._cond.wait(timeout=0.2)

                if self._stopped and item is None:
                    return

            if item is None:
                continue

            played = False
            try:
                if gap_wait_s > 0.0:
                    time.sleep(gap_wait_s)

                with self._lock:
                    stopped_now = self._stopped
                if stopped_now:
                    continue

                # Re-check staleness after waiting (e.g. >2.0s old Spotter call behind long Engineer speech)
                if item.max_age_s is not None:
                    age_s = float(self._time_fn()) - item.created_at
                    if age_s > float(item.max_age_s):
                        logger.info(
                            "[AUDIO_QUEUE] Dropped stale %s call '%s' (age=%.2fs > %.2fs)",
                            item.channel,
                            item.text,
                            age_s,
                            float(item.max_age_s),
                        )
                        continue

                if self.ducker is not None:
                    try:
                        self.ducker.acquire_duck(f"rq:{item._seq}")
                    except Exception:
                        pass

                self._safe_invoke_start(item)
                self.player.play(item.pcm_data, item.sample_rate, blocking=True)
                played = True
            except Exception:
                logger.exception("[AUDIO_QUEUE] Playback failed for %s item", item.channel)
            finally:
                if played:
                    with self._lock:
                        self._last_clip_end_wall = time.monotonic()
                with self._lock:
                    self._is_playing = False
                    self._current_item = None
                    self._cond.notify_all()
                self._safe_invoke_complete(item, played)
                if self.ducker is not None:
                    try:
                        if item.channel == "spotter":
                            try:
                                self.ducker.release_duck(f"rq:{item._seq}", ramp_up_ms=250)
                            except TypeError:
                                self.ducker.release_duck(f"rq:{item._seq}")
                        else:
                            self.ducker.release_duck(f"rq:{item._seq}")
                    except Exception:
                        pass
