"""
Speech Recognition (Groq Whisper) and Speech Synthesis (Edge-TTS).
Pure in-memory streaming and decoding with miniaudio.
"""

import asyncio
import io
import os
import socket
from typing import Optional, Tuple
import miniaudio
import numpy as np

from src.config import AIConfig

OFFLINE_RADIO_MESSAGE = "Offline — koneksi internet dibutuhkan untuk AI Voice Engineer"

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


# ==============================================================================
# SPEECH-TO-TEXT (GROQ WHISPER-LARGE-V3-TURBO)
# ==============================================================================

class GroqSTT:
    """
    Cloud Speech-to-Text via Groq Cloud API using Whisper Large V3 Turbo.
    Sends in-memory WAV byte stream with sim-racing vocabulary biasing.
    """
    RACING_PROMPT = "Assetto Corsa Competizione GT3 pit radio: box, tyre, pressure, delta, pace, stint, psi, camber, fuel, flag, lap."

    def __init__(self, config: AIConfig):
        self.config = config
        self._client = None
        self.last_error: Optional[str] = None
        self.last_error_offline: bool = False
        if config.groq_api_key:
            try:
                from groq import Groq
                try:
                    self._client = Groq(api_key=config.groq_api_key, timeout=6.0, max_retries=0)
                except TypeError:
                    self._client = Groq(api_key=config.groq_api_key)
            except Exception:
                self._client = None

    def transcribe_audio_buffer(self, wav_bytes: io.BytesIO, duration_s: float = 1.0) -> str:
        """
        Transcribes in-memory WAV bytes. Rejects short brush-bys (< 0.4s).
        Returns clean lower-case transcribed text or empty string.
        """
        self.last_error = None
        self.last_error_offline = False
        if duration_s < 0.4:
            return ""

        raw_data = wav_bytes.getvalue() if hasattr(wav_bytes, "getvalue") else wav_bytes.read()
        if len(raw_data) < 12:
            return ""

        if not self._client:
            # Fallback if no client initialized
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
# TEXT-TO-SPEECH (EDGE-TTS IN-MEMORY STREAMING + MINIAUDIO DECODING)
# ==============================================================================

class EdgeTTSWrapper:
    """
    Asynchronous Edge-TTS generator streaming MP3 byte chunks in RAM and
    decoding directly to Float32 NumPy sample array at 24 kHz via miniaudio.
    """
    def __init__(self, target_sample_rate: int = 24000):
        self.target_sample_rate = target_sample_rate

    async def _stream_edge_tts_mp3(self, text: str, voice: str, rate: str = "+0%", timeout_s: float = 8.0) -> bytes:
        """Streams MP3 bytes from Edge-TTS async communicator into RAM with a bounded timeout."""
        import edge_tts
        communicate = edge_tts.Communicate(text, voice, rate=rate)

        async def _collect() -> bytes:
            mp3_chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_chunks.append(chunk["data"])
            return b"".join(mp3_chunks)

        return await asyncio.wait_for(_collect(), timeout=timeout_s)

    async def synthesize_to_pcm(self, text: str, voice: str = "en-GB-RyanNeural") -> Tuple[np.ndarray, int]:
        """
        Synthesizes text to Float32 NumPy PCM array at 24 kHz.
        Zero disk files generated.
        Returns: (pcm_array_float32, sample_rate)
        """
        clean_text = text.strip()
        if not clean_text:
            return np.zeros(0, dtype=np.float32), self.target_sample_rate

        try:
            mp3_bytes = await self._stream_edge_tts_mp3(clean_text, voice)
            if not mp3_bytes:
                return np.zeros(0, dtype=np.float32), self.target_sample_rate

            # Decode MP3 bytes in RAM via miniaudio
            decoded = miniaudio.decode(
                mp3_bytes,
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=self.target_sample_rate,
            )
            pcm_array = np.frombuffer(decoded.samples, dtype=np.float32)
            return pcm_array, decoded.sample_rate
        except Exception:
            return np.zeros(0, dtype=np.float32), self.target_sample_rate
