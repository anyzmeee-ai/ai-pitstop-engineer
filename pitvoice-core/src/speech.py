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
import socket
import threading
from typing import AsyncIterator, Dict, List, Optional, Tuple

import httpx
import miniaudio
import numpy as np

from src.config import (
    AIConfig,
    get_kokoro_model_dir,
    normalize_local_kokoro_voice,
    normalize_tts_engine,
)

logger = logging.getLogger("raceeng.speech")

OFFLINE_RADIO_MESSAGE = "Offline — koneksi internet dibutuhkan untuk AI Voice Engineer"

KOKORO_MODEL_FILENAME = "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"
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
        "engineerName": "Claire",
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

    def __init__(self, model_dir: Optional[Path] = None, target_sample_rate: int = 24000):
        self.model_dir = Path(model_dir) if model_dir is not None else get_kokoro_model_dir()
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.target_sample_rate = int(target_sample_rate or 24000)
        self._lock = threading.Lock()
        self._kokoro = None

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

    def get_status(self) -> dict:
        fp = self.files_present()
        da = self.deps_available()
        return {
            "available": bool(fp and da),
            "files_present": bool(fp),
            "deps_available": bool(da),
            "downloading": bool(self._downloading),
            "progress_pct": int(100 if (fp and not self._downloading) else self._progress_pct),
            "size_mb": self.installed_size_mb(),
            "error": self._last_error,
            "model_dir": str(self.model_dir),
            "voices": list(LOCAL_KOKORO_VOICES.values()),
        }

    def unload(self) -> None:
        """Releases ONNX InferenceSession and voice tensors from RAM immediately."""
        dropped = False
        with self._lock:
            if self._kokoro is not None:
                self._kokoro = None
                dropped = True
        if dropped:
            gc.collect()
            logger.info("[TTS] Unloaded Local Kokoro ONNX session from RAM")

    def _load_kokoro_unlocked(self):
        if self._kokoro is not None:
            return self._kokoro
        if not self.is_ready():
            return None

        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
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
        logger.info("[TTS] Loaded Local Kokoro ONNX (CPUExecutionProvider, intra=2, inter=1)")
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

        norm_voice = normalize_local_kokoro_voice(voice)
        v_meta = LOCAL_KOKORO_VOICES.get(norm_voice, LOCAL_KOKORO_VOICES["bm_george"])
        lang_code = v_meta["lang"]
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
            with self._lock:
                kokoro = self._load_kokoro_unlocked()
                if kokoro is None:
                    return np.zeros(0, dtype=np.float32), self.target_sample_rate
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

    async def _stream_edge_tts_mp3(
        self,
        text: str,
        voice: str,
        rate: str = "+0%",
        timeout_s: float = 8.0,
    ) -> bytes:
        """Proxy for SpotterAudioCache / Edge-TTS callers expecting `_stream_edge_tts_mp3`."""
        return await self.cloud._stream_edge_tts_mp3(text, voice, rate=rate, timeout_s=timeout_s)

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
            except Exception:
                logger.warning("[TTS] Local Kokoro synthesis failed, falling back seamlessly to Cloud Edge-TTS")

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
