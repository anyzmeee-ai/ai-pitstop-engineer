"""
Speech Recognition (Groq Whisper with HTTP Keep-Alive) and Dual Text-to-Speech:
  1. Cloud Streaming Edge-TTS (`communicate.stream()` + sentence pipeline)
  2. On-Demand Local Kokoro-82M ONNX INT8 (CPU-capped, below-normal priority, safe cloud fallback)
Pure in-memory decoding & PCM streaming.
"""

import asyncio
import ctypes
import gc
import importlib.util
import io
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import threading
import time
from typing import AsyncIterator, Dict, List, Optional, Tuple

import httpx
import miniaudio
import numpy as np

from src.config import (
    AIConfig,
    CLOUD_VOICE_DISPLAY_NAMES,
    LOCAL_VOICE_DISPLAY_NAMES,
    VALID_LOCAL_KOKORO_VOICES,
    VoiceProfile,
    get_active_voice_profile,
    get_kokoro_model_dir,
    get_preview_cache_dir,
    get_voice_display_name,
    is_local_kokoro_available,
    normalize_local_kokoro_voice,
    normalize_tts_engine,
)

logger = logging.getLogger("raceeng.speech")

OFFLINE_RADIO_MESSAGE = "Offline — koneksi internet dibutuhkan untuk AI Voice Engineer"

KOKORO_MODEL_FILENAME = "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"
DEFAULT_LOCAL_PREVIEW_TEXT = "Radio check, loud and clear. Tyres are right in the window."
DEFAULT_KOKORO_IDLE_UNLOAD_S: float = 180.0
CLOUD_PREVIEW_SAMPLE_FILES: Dict[str, str] = {
    "en-GB-RyanNeural": "ryan_sample.mp3",
    "en-GB-ThomasNeural": "thomas_sample.mp3",
    "en-US-ChristopherNeural": "christopher_sample.mp3",
    "en-US-BrianNeural": "brian_sample.mp3",
}


def get_voice_preview_cache_path(
    engine: str,
    voice_id: str,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Returns shared preview WAV path `{user_data_dir}/preview_cache/{engine}_{voice_id}_v1.wav`."""
    norm_engine = normalize_tts_engine(engine)
    safe_voice = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(voice_id or "").strip()) or "default"
    base_dir = Path(cache_dir) if cache_dir is not None else get_preview_cache_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"{norm_engine}_{safe_voice}_v1.wav"
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.int8.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin"
)

LOCAL_KOKORO_VOICES: Dict[str, dict] = {
    "bm_george": {
        "id": "bm_george",
        "name": "George — British Engineer",
        "engineerName": "George",
        "lang": "en-gb",
        "isFemale": False,
        "desc": "Calm British pit-wall race engineer voice (Kokoro INT8 local inference).",
    },
    "bm_daniel": {
        "id": "bm_daniel",
        "name": "Daniel — British",
        "engineerName": "Daniel",
        "lang": "en-gb",
        "isFemale": False,
        "desc": "Crisp, clear British voice tuned for fast cockpit updates.",
    },
    "bm_lewis": {
        "id": "bm_lewis",
        "name": "Lewis — British",
        "engineerName": "Lewis",
        "lang": "en-gb",
        "isFemale": False,
        "desc": "Assertive British pit-wall voice with steady radio pacing.",
    },
    "am_michael": {
        "id": "am_michael",
        "name": "Michael — US",
        "engineerName": "Michael",
        "lang": "en-us",
        "isFemale": False,
        "desc": "Direct American endurance spotter / crew chief tone.",
    },
    "af_heart": {
        "id": "af_heart",
        "name": "Heart — US Female",
        "engineerName": "Heart",
        "lang": "en-us",
        "isFemale": True,
        "desc": "Articulate American female race engineer voice.",
    },
}

_NETWORK_ERROR_MARKERS = (
    "apiconnectionerror",
    "apitimeouterror",
    "connecterror",
    "clientconnectorerror",
    "nameresolutionerror",
    "temporary failure in name resolution",
    "getaddrinfo",
    "nodename nor servname",
    "no such host",
    "network is unreachable",
    "connection refused",
    "connection aborted",
    "connection reset",
    "cannot connect to host",
    "timed out",
)


def is_network_offline_error(exc: Optional[BaseException]) -> bool:
    """Returns True when an exception indicates no internet / DNS / cloud endpoint reachability."""
    if exc is None:
        return False
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (OSError, TimeoutError, ConnectionError, socket.gaierror)):
            return True
        name_and_msg = f"{type(cur).__name__} {cur}".lower()
        if any(marker in name_and_msg for marker in _NETWORK_ERROR_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def split_speech_sentences(text: str) -> List[str]:
    """
    Splits multi-sentence radio replies on `[.!?]` boundaries so TTS playback of
    sentence 1 can begin immediately while later sentences synthesize concurrently.
    """
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    if len(parts) <= 1:
        return parts

    merged: List[str] = []
    for part in parts:
        # Avoid tiny orphan utterances like "Copy." when followed by another short clause
        if merged and len(merged[-1].split()) <= 2:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _speed_float_to_rate_str(speaking_speed: float) -> str:
    clamped = max(0.8, min(1.5, float(speaking_speed or 1.0)))
    pct = int(round((clamped - 1.0) * 100))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


# ==============================================================================
# SPEECH-TO-TEXT (GROQ WHISPER-LARGE-V3-TURBO WITH HTTP KEEP-ALIVE)
# ==============================================================================

class GroqSTT:
    """
    Cloud Speech-to-Text via Groq Cloud API using Whisper Large V3 Turbo.
    Reuses a persistent httpx HTTP keep-alive client to avoid repeated TLS handshakes.
    """
    RACING_PROMPT = (
        "Assetto Corsa Competizione GT3 pit radio: box, tyre, pressure, delta, pace, "
        "stint, psi, camber, fuel, flag, lap, bensin, ban, jarak, posisi."
    )

    def __init__(self, config: AIConfig):
        self.config = config
        self._client = None
        self._http_client: Optional[httpx.Client] = None
        self.last_error: Optional[str] = None
        self.last_error_offline: bool = False
        self._init_client()

    def _init_client(self) -> None:
        self._client = None
        if not self.config.groq_api_key:
            return
        try:
            from groq import Groq
            if self._http_client is None:
                self._http_client = httpx.Client(
                    timeout=httpx.Timeout(6.0, connect=3.0),
                    limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
                )
            try:
                self._client = Groq(
                    api_key=self.config.groq_api_key,
                    http_client=self._http_client,
                    timeout=6.0,
                    max_retries=0,
                )
            except TypeError:
                try:
                    self._client = Groq(api_key=self.config.groq_api_key, timeout=6.0, max_retries=0)
                except TypeError:
                    self._client = Groq(api_key=self.config.groq_api_key)
        except Exception:
            self._client = None

    def close(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None

    def transcribe_audio_buffer(self, wav_bytes: io.BytesIO, duration_s: float = 1.0) -> str:
        """
        Transcribes compact in-memory 16 kHz mono WAV bytes. Rejects < 0.4s brush-bys.
        """
        self.last_error = None
        self.last_error_offline = False
        if duration_s < 0.4:
            return ""

        raw_data = wav_bytes.getvalue() if hasattr(wav_bytes, "getvalue") else wav_bytes.read()
        if len(raw_data) < 12:
            return ""

        if not self._client:
            return ""

        try:
            transcription = self._client.audio.transcriptions.create(
                file=("audio.wav", raw_data, "audio/wav"),
                model=self.config.groq_stt_model,
                prompt=self.RACING_PROMPT,
                temperature=0.0,
                response_format="json",
            )
            text = transcription.text if hasattr(transcription, "text") else str(transcription)
            return text.strip()
        except Exception as exc:
            self.last_error = str(exc)
            self.last_error_offline = is_network_offline_error(exc)
            return ""


# ==============================================================================
# CLOUD STREAMING TEXT-TO-SPEECH (EDGE-TTS STREAMING + MINIAUDIO DECODING)
# ==============================================================================

class EdgeTTSWrapper:
    """
    Asynchronous Edge-TTS generator streaming MP3 chunks via `communicate.stream()`
    and starting playback as soon as the first sentence buffer decodes to Float32 PCM.
    """
    def __init__(self, target_sample_rate: int = 24000):
        self.target_sample_rate = int(target_sample_rate or 24000)

    async def _stream_edge_tts_mp3(self, text: str, voice: str, rate: str = "+0%", timeout_s: float = 8.0) -> bytes:
        """Streams MP3 bytes from Edge-TTS `communicate.stream()` into RAM with a bounded timeout."""
        import edge_tts
        communicate = edge_tts.Communicate(text, voice, rate=rate)

        async def _collect() -> bytes:
            mp3_chunks = []
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    mp3_chunks.append(chunk["data"])
            return b"".join(mp3_chunks)

        return await asyncio.wait_for(_collect(), timeout=timeout_s)

    def _decode_mp3(self, mp3_bytes: bytes) -> Tuple[np.ndarray, int]:
        if not mp3_bytes:
            return np.zeros(0, dtype=np.float32), self.target_sample_rate
        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=self.target_sample_rate,
        )
        pcm_array = np.frombuffer(decoded.samples, dtype=np.float32).copy()
        return pcm_array, int(decoded.sample_rate or self.target_sample_rate)

    async def synthesize_to_pcm(
        self,
        text: str,
        voice: str = "en-GB-RyanNeural",
        rate: str = "+0%",
    ) -> Tuple[np.ndarray, int]:
        """
        Synthesizes text cleanly to Float32 NumPy PCM array at `target_sample_rate`.
        """
        clean_text = text.strip()
        if not clean_text:
            return np.zeros(0, dtype=np.float32), self.target_sample_rate

        try:
            mp3_bytes = await self._stream_edge_tts_mp3(clean_text, voice, rate=rate)
            if not mp3_bytes:
                return np.zeros(0, dtype=np.float32), self.target_sample_rate
            return await asyncio.to_thread(self._decode_mp3, mp3_bytes)
        except Exception:
            return np.zeros(0, dtype=np.float32), self.target_sample_rate

    async def stream_pcm_sentences(
        self,
        text: str,
        voice: str = "en-GB-RyanNeural",
        rate: str = "+0%",
        timeout_s: float = 8.0,
    ) -> AsyncIterator[Tuple[np.ndarray, int]]:
        """
        Splits `text` at sentence boundaries, kicks off concurrent Edge-TTS streaming tasks,
        and yields decoded PCM chunks in order as soon as each sentence becomes ready.
        """
        sentences = split_speech_sentences(text)
        if not sentences:
            return

        if len(sentences) == 1:
            pcm, sr = await self.synthesize_to_pcm(sentences[0], voice=voice, rate=rate)
            if len(pcm) > 0:
                yield pcm, sr
            return

        tasks = [
            asyncio.create_task(self._stream_edge_tts_mp3(sent, voice, rate=rate, timeout_s=timeout_s))
            for sent in sentences
        ]
        try:
            for t in tasks:
                mp3_bytes = await t
                if not mp3_bytes:
                    continue
                pcm, sr = await asyncio.to_thread(self._decode_mp3, mp3_bytes)
                if len(pcm) > 0:
                    yield pcm, sr
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()


# ==============================================================================
# LOCAL TEXT-TO-SPEECH (KOKORO-82M ONNX INT8 WITH ACC CPU PROTECTION)
# ==============================================================================

class LocalKokoroTTS:
    """
    On-demand local neural TTS powered by Kokoro-82M INT8 ONNX:
    - Model & voices stored persistently in `get_user_data_dir() / "models" / "kokoro"` (~88 MB).
    - ORT capped to `CPUExecutionProvider`, `intra_op=2`, `inter_op=1`.
    - Executed on BELOW_NORMAL Windows thread priority so ACC rendering never micro-stutters.
    - Cleanly unloadable from RAM when switching back to Cloud Edge-TTS.
    """

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        target_sample_rate: int = 24000,
        idle_unload_delay_s: float = DEFAULT_KOKORO_IDLE_UNLOAD_S,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else get_kokoro_model_dir()
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.target_sample_rate = int(target_sample_rate or 24000)
        self.idle_unload_delay_s = max(0.0, float(idle_unload_delay_s))
        self._kokoro_lock = threading.Lock()
        self._lock = self._kokoro_lock
        self._timer_lock = threading.Lock()
        self._unload_timer: Optional[threading.Timer] = None
        self._idle_epoch: int = 0
        self._prewarm_thread: Optional[threading.Thread] = None
        self._kokoro = None
        self._cached_bundle_meta: Optional[Tuple[int, int, Tuple[str, ...]]] = None
        self._warned_missing_bundle_key: Optional[Tuple[int, int]] = None

        # Download state tracking
        self._downloading: bool = False
        self._progress_pct: int = 0
        self._last_error: Optional[str] = None
        self._download_task: Optional[asyncio.Task] = None

    @property
    def model_path(self) -> Path:
        return self.model_dir / KOKORO_MODEL_FILENAME

    @property
    def voices_path(self) -> Path:
        return self.model_dir / KOKORO_VOICES_FILENAME

    @property
    def preview_cache_dir(self) -> Path:
        return get_preview_cache_dir()

    def get_preview_cache_path(self, voice: str, engine: str = "local") -> Path:
        return get_voice_preview_cache_path(engine, voice, cache_dir=self.preview_cache_dir)

    @staticmethod
    def deps_available() -> bool:
        return (
            importlib.util.find_spec("onnxruntime") is not None
            and importlib.util.find_spec("kokoro_onnx") is not None
        )

    def files_present(self) -> bool:
        try:
            return (
                self.model_path.exists()
                and self.model_path.stat().st_size > 0
                and self.voices_path.exists()
                and self.voices_path.stat().st_size > 0
            )
        except OSError:
            return False

    def is_ready(self) -> bool:
        return self.files_present() and self.deps_available()

    def installed_size_mb(self) -> float:
        total = 0
        for p in (self.model_path, self.voices_path):
            try:
                if p.exists():
                    total += p.stat().st_size
            except OSError:
                pass
        return round(total / (1024.0 * 1024.0), 1)

    def inspect_bundle_voices(self) -> Tuple[Optional[List[str]], List[str], List[str]]:
        """
        Inspects `voices-v1.0.bin` (NPZ archive) for valid voice embeddings.
        Returns `(bundle_keys_or_None, valid_ui_voice_ids, missing_ui_voice_ids)`.
        """
        bundle_keys: Optional[List[str]] = None
        sig: Optional[Tuple[int, int]] = None

        kokoro_inst = self._kokoro
        if kokoro_inst is not None:
            try:
                if hasattr(kokoro_inst, "get_voices"):
                    raw_keys = list(kokoro_inst.get_voices())
                    bundle_keys = sorted(str(k) for k in raw_keys)
                elif hasattr(kokoro_inst, "voices") and hasattr(kokoro_inst.voices, "keys"):
                    bundle_keys = sorted(str(k) for k in kokoro_inst.voices.keys())
            except Exception:
                bundle_keys = None

        if bundle_keys is None and self.voices_path.exists():
            try:
                st = self.voices_path.stat()
                sig = (int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size))
                if self._cached_bundle_meta is not None and self._cached_bundle_meta[:2] == sig:
                    bundle_keys = list(self._cached_bundle_meta[2])
                elif st.st_size > 0:
                    loaded = np.load(str(self.voices_path), allow_pickle=False)
                    try:
                        if hasattr(loaded, "files"):
                            raw_files = list(loaded.files)
                            bundle_keys = sorted(
                                str(k[:-4] if k.endswith(".npy") else k) for k in raw_files
                            )
                        elif isinstance(loaded, dict) or hasattr(loaded, "keys"):
                            bundle_keys = sorted(str(k) for k in loaded.keys())
                    finally:
                        if hasattr(loaded, "close"):
                            loaded.close()
                    if bundle_keys is not None:
                        self._cached_bundle_meta = (sig[0], sig[1], tuple(bundle_keys))
            except Exception as exc:
                logger.debug("[TTS-LOCAL] Could not inspect voice bundle %s: %s", self.voices_path, exc)
                bundle_keys = None

        if bundle_keys is None:
            return None, list(LOCAL_KOKORO_VOICES.keys()), []

        key_set = set(bundle_keys)
        valid_ui = [vid for vid in LOCAL_KOKORO_VOICES if vid in key_set]
        missing_ui = [vid for vid in LOCAL_KOKORO_VOICES if vid not in key_set]
        if missing_ui and sig != self._warned_missing_bundle_key:
            self._warned_missing_bundle_key = sig or (-1, len(bundle_keys))
            logger.warning(
                "[TTS-LOCAL] UI Kokoro voice ID(s) %s missing in %s; available bundle keys (%d): %s",
                missing_ui,
                self.voices_path,
                len(bundle_keys),
                bundle_keys,
            )
        return bundle_keys, valid_ui, missing_ui

    def validate_voice_id(self, voice_id: Optional[str]) -> Tuple[bool, Optional[str], List[str]]:
        """Validates a requested Kokoro voice ID against configured & downloaded bundle keys."""
        raw = str(voice_id or "").strip()
        bundle_keys, valid_ui, _missing_ui = self.inspect_bundle_voices()
        valid_pool = valid_ui if bundle_keys is not None else list(LOCAL_KOKORO_VOICES.keys())

        if not raw or raw not in LOCAL_KOKORO_VOICES:
            return False, "invalid_voice", valid_pool
        if bundle_keys is not None and raw not in set(bundle_keys):
            return False, "voice_not_in_bundle", valid_pool
        return True, None, valid_pool

    def _resolve_synthesizable_voice(self, voice: Optional[str]) -> str:
        """Resolves a strictly valid Kokoro voice ID without ever passing Cloud Edge-TTS names."""
        raw_voice = str(voice or "").strip()
        bundle_keys, valid_ui, _missing_ui = self.inspect_bundle_voices()

        if not raw_voice:
            chosen = "bm_george"
        elif raw_voice in VALID_LOCAL_KOKORO_VOICES:
            chosen = raw_voice
        elif bundle_keys is not None and raw_voice in bundle_keys:
            chosen = raw_voice
        else:
            fallback = valid_ui[0] if valid_ui else "bm_george"
            logger.warning(
                "[TTS-LOCAL] Non-Kokoro or unsupported voice '%s' passed to LocalKokoroTTS; falling back to '%s'",
                raw_voice,
                fallback,
            )
            chosen = fallback

        if bundle_keys is not None and chosen not in bundle_keys:
            if valid_ui:
                logger.warning(
                    "[TTS-LOCAL] Requested voice '%s' missing from %s (available keys: %s); falling back to '%s'",
                    chosen,
                    self.voices_path,
                    bundle_keys,
                    valid_ui[0],
                )
                chosen = valid_ui[0]
            else:
                logger.warning(
                    "[TTS-LOCAL] Requested voice '%s' missing from %s; available keys: %s",
                    chosen,
                    self.voices_path,
                    bundle_keys,
                )
        return chosen

    def get_status(self) -> dict:
        fp = self.files_present()
        da = self.deps_available()
        bundle_keys, valid_ui, missing_ui = self.inspect_bundle_voices()
        if bundle_keys is not None:
            voices_catalog = [LOCAL_KOKORO_VOICES[vid] for vid in valid_ui]
            valid_voice_ids = list(valid_ui)
        else:
            voices_catalog = list(LOCAL_KOKORO_VOICES.values())
            valid_voice_ids = list(LOCAL_KOKORO_VOICES.keys())
        return {
            "available": bool(fp and da),
            "files_present": bool(fp),
            "deps_available": bool(da),
            "downloading": bool(self._downloading),
            "progress_pct": int(100 if (fp and not self._downloading) else self._progress_pct),
            "size_mb": self.installed_size_mb(),
            "error": self._last_error,
            "model_dir": str(self.model_dir),
            "voices": voices_catalog,
            "valid_voices": valid_voice_ids,
            "missing_voices": missing_ui,
        }

    def cancel_idle_unload(self) -> bool:
        """Cancels any pending delayed unload timer immediately without waiting on ORT."""
        cancelled = False
        with self._timer_lock:
            self._idle_epoch += 1
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
                cancelled = True
        if cancelled:
            logger.info("[TTS-LOCAL] Cancelled scheduled Kokoro idle unload timer (session kept in RAM)")
        return cancelled

    def _unload_now(self, *, run_gc: bool = True) -> bool:
        """Drops the ONNX session from RAM immediately."""
        dropped = False
        with self._kokoro_lock:
            if self._kokoro is not None:
                self._kokoro = None
                dropped = True
        if dropped:
            if run_gc:
                gc.collect()
            logger.info("[TTS] Unloaded Local Kokoro ONNX session from RAM")
        return dropped

    def schedule_idle_unload(self, delay_s: Optional[float] = None) -> None:
        """
        Schedules releasing the Kokoro ONNX session only if `cloud` remains active
        continuously for `delay_s` (default 180s), avoiding reload stalls when comparing voices.
        """
        wait_s = self.idle_unload_delay_s if delay_s is None else max(0.0, float(delay_s))
        if wait_s <= 0.0:
            self.cancel_idle_unload()
            self._unload_now(run_gc=True)
            return

        with self._timer_lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            self._idle_epoch += 1
            target_epoch = self._idle_epoch
            should_arm = (
                self._kokoro is not None
                or (self._prewarm_thread is not None and self._prewarm_thread.is_alive())
            )
            if not should_arm:
                return

            def _on_idle_timeout(expected_epoch: int) -> None:
                with self._timer_lock:
                    if expected_epoch != self._idle_epoch:
                        return
                    self._unload_timer = None
                self._unload_now(run_gc=True)

            timer = threading.Timer(wait_s, _on_idle_timeout, args=(target_epoch,))
            timer.daemon = True
            timer.name = "KokoroIdleUnload"
            self._unload_timer = timer
            timer.start()
        logger.info("[TTS-LOCAL] Scheduled Kokoro idle unload in %.0fs", wait_s)

    def unload(self, delay_s: Optional[float] = None) -> None:
        """Releases ONNX session immediately (`delay_s <= 0`/None) or after grace period."""
        if delay_s is not None and float(delay_s) > 0.0:
            self.schedule_idle_unload(delay_s=float(delay_s))
            return
        self.cancel_idle_unload()
        self._unload_now(run_gc=True)

    def prewarm_local_async(self) -> Optional[threading.Thread]:
        """
        Quietly pre-warms Kokoro ONNX + `voices-v1.0.bin` in a low-priority daemon thread
        so `POST /api/settings` returns immediately without blocking the UI or HTTP handler.
        """
        self.cancel_idle_unload()
        if self._kokoro is not None or not self.is_ready():
            return None

        with self._timer_lock:
            if self._kokoro is not None or not self.is_ready():
                return None
            if self._prewarm_thread is not None and self._prewarm_thread.is_alive():
                return self._prewarm_thread

            def _worker() -> None:
                t0 = time.perf_counter()
                prev_prio = None
                h_thread = None
                kernel32 = None
                if os.name == "nt":
                    try:
                        kernel32 = ctypes.windll.kernel32
                        h_thread = kernel32.GetCurrentThread()
                        prev_prio = kernel32.GetThreadPriority(h_thread)
                        kernel32.SetThreadPriority(h_thread, -1)
                    except Exception:
                        h_thread = None
                try:
                    with self._kokoro_lock:
                        self._load_kokoro_unlocked()
                    logger.info(
                        "[TTS-LOCAL] Background pre-warm completed in %.2fs",
                        time.perf_counter() - t0,
                    )
                except Exception:
                    logger.debug("[TTS-LOCAL] Background pre-warm skipped/failed", exc_info=True)
                finally:
                    if kernel32 is not None and h_thread is not None and prev_prio is not None:
                        try:
                            kernel32.SetThreadPriority(h_thread, prev_prio)
                        except Exception:
                            pass

            thread = threading.Thread(target=_worker, name="KokoroPrewarm", daemon=True)
            self._prewarm_thread = thread
            thread.start()
            return thread

    def _load_kokoro_unlocked(self):
        if self._kokoro is not None:
            return self._kokoro
        if not self.is_ready():
            return None

        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        intra_threads = min(4, max(2, (os.cpu_count() or 4) // 2))
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_threads
        sess_options.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        if hasattr(Kokoro, "from_session"):
            self._kokoro = Kokoro.from_session(sess, str(self.voices_path))
        else:
            instance = Kokoro(str(self.model_path), str(self.voices_path))
            if hasattr(instance, "sess"):
                instance.sess = sess
            self._kokoro = instance
        self.inspect_bundle_voices()
        logger.info("[TTS] Loaded Local Kokoro ONNX (CPUExecutionProvider, intra=%s, inter=1)", intra_threads)
        return self._kokoro

    def _synthesize_sync(
        self,
        text: str,
        voice: str = "bm_george",
        speaking_speed: float = 1.0,
    ) -> Tuple[np.ndarray, int]:
        clean = str(text or "").strip()
        if not clean:
            return np.zeros(0, dtype=np.float32), self.target_sample_rate

        self.cancel_idle_unload()
        norm_voice = self._resolve_synthesizable_voice(voice)
        v_meta = LOCAL_KOKORO_VOICES.get(norm_voice)
        if v_meta is not None:
            lang_code = v_meta["lang"]
        else:
            lang_code = "en-us" if norm_voice.startswith(("af_", "am_")) else "en-gb"
        speed_val = max(0.8, min(1.5, float(speaking_speed or 1.0)))

        # Protect ACC FPS on Windows by lowering worker thread priority temporarily
        prev_prio = None
        h_thread = None
        kernel32 = None
        if os.name == "nt":
            try:
                kernel32 = ctypes.windll.kernel32
                h_thread = kernel32.GetCurrentThread()
                prev_prio = kernel32.GetThreadPriority(h_thread)
                kernel32.SetThreadPriority(h_thread, -1)  # THREAD_PRIORITY_BELOW_NORMAL
            except Exception:
                h_thread = None

        try:
            if self._kokoro is None and self._prewarm_thread is not None and self._prewarm_thread.is_alive():
                logger.info("[TTS-LOCAL] Waiting on _kokoro_lock for background Kokoro initialization to finish")
            with self._kokoro_lock:
                kokoro = self._load_kokoro_unlocked()
                if kokoro is None:
                    return np.zeros(0, dtype=np.float32), self.target_sample_rate
                norm_voice = self._resolve_synthesizable_voice(norm_voice)
                v_meta = LOCAL_KOKORO_VOICES.get(norm_voice)
                if v_meta is not None:
                    lang_code = v_meta["lang"]
                logger.info("[TTS-LOCAL] Synthesizing voice='%s' speed=%s", norm_voice, speed_val)
                samples, sample_rate = kokoro.create(
                    clean,
                    voice=norm_voice,
                    speed=speed_val,
                    lang=lang_code,
                )
            arr = np.asarray(samples, dtype=np.float32).flatten()
            return arr, int(sample_rate or 24000)
        finally:
            if kernel32 is not None and h_thread is not None and prev_prio is not None:
                try:
                    kernel32.SetThreadPriority(h_thread, prev_prio)
                except Exception:
                    pass

    async def synthesize_to_pcm(
        self,
        text: str,
        voice: str = "bm_george",
        speaking_speed: float = 1.0,
    ) -> Tuple[np.ndarray, int]:
        return await asyncio.to_thread(self._synthesize_sync, text, voice, speaking_speed)

    async def _download_worker(self) -> None:
        self._last_error = None
        self._progress_pct = 0
        self.model_dir.mkdir(parents=True, exist_ok=True)

        targets = [
            (KOKORO_MODEL_URL, self.model_path, 92_000_000),
            (KOKORO_VOICES_URL, self.voices_path, 28_000_000),
        ]
        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(120.0, connect=15.0),
            ) as client:
                # Probe sizes upfront via HEAD or fallback estimates so progress is smooth across both files
                total_expected = 0
                per_file_expected: List[int] = []
                for url, _dst, est in targets:
                    size = est
                    try:
                        head = await client.head(url)
                        cl = int(head.headers.get("content-length") or 0)
                        if cl > 0:
                            size = cl
                    except Exception:
                        pass
                    per_file_expected.append(size)
                    total_expected += size

                downloaded_so_far = 0
                for idx, (url, dst, _est) in enumerate(targets):
                    tmp_path = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
                    try:
                        async with client.stream("GET", url) as resp:
                            resp.raise_for_status()
                            hdr_len = int(resp.headers.get("content-length") or 0)
                            if hdr_len > 0:
                                delta = hdr_len - per_file_expected[idx]
                                per_file_expected[idx] = hdr_len
                                total_expected = max(1, total_expected + delta)

                            with open(tmp_path, "wb") as fh:
                                async for chunk in resp.aiter_bytes(chunk_size=131072):
                                    if chunk:
                                        fh.write(chunk)
                                        downloaded_so_far += len(chunk)
                                        self._progress_pct = min(
                                            99,
                                            int((downloaded_so_far * 100) / max(1, total_expected)),
                                        )
                        os.replace(tmp_path, dst)
                    finally:
                        if tmp_path.exists():
                            try:
                                tmp_path.unlink()
                            except OSError:
                                pass

            self._cached_bundle_meta = None
            self._warned_missing_bundle_key = None
            cache_dir = get_preview_cache_dir()
            for old_wav in cache_dir.glob("local_*_v1.wav"):
                try:
                    old_wav.unlink()
                except OSError:
                    pass
            legacy_cache = self.model_dir / "preview_cache"
            if legacy_cache.exists():
                shutil.rmtree(legacy_cache, ignore_errors=True)
            self.inspect_bundle_voices()
            self._progress_pct = 100
            self._last_error = None
            logger.info("[TTS] Local Kokoro INT8 model download finished (%s)", self.model_dir)
        except Exception as exc:
            self._last_error = str(exc)
            logger.exception("[TTS] Local Kokoro model download failed")
        finally:
            self._downloading = False

    def start_download_background(self) -> dict:
        """Starts background async download idempotently and returns current status."""
        if self.files_present():
            self._downloading = False
            self._progress_pct = 100
            self._last_error = None
            return self.get_status()
        if self._downloading and self._download_task is not None and not self._download_task.done():
            return self.get_status()
        self._downloading = True
        self._progress_pct = 0
        self._last_error = None
        loop = asyncio.get_running_loop()
        self._download_task = loop.create_task(self._download_worker())
        return self.get_status()


# ==============================================================================
# UNIFIED DUAL TTS ROUTER (STREAMING CLOUD + LOCAL KOKORO + SAFE FALLBACK)
# ==============================================================================

class DualTTSEngine:
    """
    Coordinates Cloud Streaming Edge-TTS and Local Kokoro-82M ONNX INT8.
    Automatically falls back cleanly to Cloud Edge-TTS whenever:
      - `language == "id"` (Kokoro EN voices disabled for Indonesian)
      - `tts_engine != "local"`
      - `kokoro_onnx` / `onnxruntime` unavailable or model weights not yet downloaded
      - Local inference raises an exception
    """

    def __init__(self, target_sample_rate: int = 24000, model_dir: Optional[Path] = None):
        self.target_sample_rate = int(target_sample_rate or 24000)
        self.cloud = EdgeTTSWrapper(target_sample_rate=self.target_sample_rate)
        self.local = LocalKokoroTTS(model_dir=model_dir, target_sample_rate=self.target_sample_rate)

    def sync_sample_rate(self, sr: int) -> None:
        val = int(sr or 24000)
        self.target_sample_rate = val
        self.cloud.target_sample_rate = val
        self.local.target_sample_rate = val

    def prewarm_local_async(self) -> Optional[threading.Thread]:
        """Pre-warms the Local Kokoro ONNX session in a background thread."""
        return self.local.prewarm_local_async()

    async def _stream_edge_tts_mp3(
        self,
        text: str,
        voice: str,
        rate: str = "+0%",
        timeout_s: float = 8.0,
    ) -> bytes:
        """Proxy for SpotterAudioCache / Edge-TTS callers expecting `_stream_edge_tts_mp3`."""
        return await self.cloud._stream_edge_tts_mp3(text, voice, rate=rate, timeout_s=timeout_s)

    def resolve_voice_profile(self, config) -> VoiceProfile:
        """Resolves the active VoiceProfile via the centralized single source of truth."""
        return get_active_voice_profile(config, local_tts=self.local)

    def should_use_local(self, engine_pref: Optional[str], language: str = "en") -> bool:
        if str(language or "en").strip().lower().startswith("id"):
            return False
        if normalize_tts_engine(engine_pref) != "local":
            return False
        return self.local.is_ready()

    async def synthesize_to_pcm(
        self,
        text: str,
        *,
        engine_pref: str = "cloud",
        cloud_voice: str = "en-GB-RyanNeural",
        local_voice: str = "bm_george",
        language: str = "en",
        speaking_speed: float = 1.05,
    ) -> Tuple[np.ndarray, int, str]:
        """Returns `(pcm_float32, sample_rate, actual_engine_used)`."""
        clean = str(text or "").strip()
        if not clean:
            return np.zeros(0, dtype=np.float32), self.target_sample_rate, "cloud"

        if self.should_use_local(engine_pref, language=language):
            try:
                pcm, sr = await self.local.synthesize_to_pcm(
                    clean,
                    voice=local_voice,
                    speaking_speed=speaking_speed,
                )
                if len(pcm) > 0:
                    return pcm, sr, "local"
                logger.warning("[TTS] Local Kokoro returned empty PCM for voice='%s', falling back to Cloud Edge-TTS", local_voice)
            except Exception as exc:
                logger.warning("[TTS] Local Kokoro synthesis failed (%s), falling back to Cloud Edge-TTS", exc)

        rate_str = _speed_float_to_rate_str(speaking_speed)
        pcm, sr = await self.cloud.synthesize_to_pcm(clean, voice=cloud_voice, rate=rate_str)
        return pcm, sr, "cloud"

    async def stream_pcm_sentences(
        self,
        text: str,
        *,
        engine_pref: str = "cloud",
        cloud_voice: str = "en-GB-RyanNeural",
        local_voice: str = "bm_george",
        language: str = "en",
        speaking_speed: float = 1.05,
    ) -> AsyncIterator[Tuple[np.ndarray, int, str]]:
        """Yields `(pcm_float32, sample_rate, actual_engine_used)` per sentence for fast first-audio playback."""
        sentences = split_speech_sentences(text)
        if not sentences:
            return

        if self.should_use_local(engine_pref, language=language):
            local_ok = True
            for idx, sent in enumerate(sentences):
                try:
                    pcm, sr = await self.local.synthesize_to_pcm(
                        sent,
                        voice=local_voice,
                        speaking_speed=speaking_speed,
                    )
                    if len(pcm) > 0:
                        yield pcm, sr, "local"
                        continue
                except Exception:
                    logger.warning("[TTS] Local Kokoro chunk failed, falling back to Cloud Edge-TTS for remaining text")
                local_ok = False
                rem = " ".join(sentences[idx:])
                async for c_pcm, c_sr in self.cloud.stream_pcm_sentences(
                    rem,
                    voice=cloud_voice,
                    rate=_speed_float_to_rate_str(speaking_speed),
                ):
                    yield c_pcm, c_sr, "cloud"
                break
            if local_ok:
                return

        rate_str = _speed_float_to_rate_str(speaking_speed)
        async for pcm, sr in self.cloud.stream_pcm_sentences(text, voice=cloud_voice, rate=rate_str):
            yield pcm, sr, "cloud"


def prewarm_local_async(target=None) -> Optional[threading.Thread]:
    """
    Triggers background pre-warming of a LocalKokoroTTS / DualTTSEngine instance
    (or a fresh LocalKokoroTTS instance when called standalone).
    """
    if isinstance(target, DualTTSEngine):
        return target.prewarm_local_async()
    if isinstance(target, LocalKokoroTTS):
        return target.prewarm_local_async()
    return LocalKokoroTTS().prewarm_local_async()
