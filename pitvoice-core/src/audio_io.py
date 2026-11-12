"""
Audio Capture, Windows Audio Ducking (pycaw), and Pit-Radio DSP Signal Processing.
Pure in-memory audio buffers with zero disk writes.
"""

import collections
import io
import math
import threading
import time
from typing import Optional, Tuple
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
import sounddevice as sd

from src.config import AudioConfig, DuckingConfig, DSPConfig


# ==============================================================================
# DIGITAL SIGNAL PROCESSING (RADIO DSP FILTER)
# ==============================================================================

class RadioDSPFilter:
    """
    Second-Order Section (SOS) Butterworth Bandpass filter (300-3400 Hz)
    combined with hyperbolic tangent (tanh) soft-clipping saturation and RF noise.
    """
    def __init__(
        self,
        bandpass_low: int = 300,
        bandpass_high: int = 3400,
        saturation_gain: float = 1.8,
        static_gain: float = 0.02,
    ):
        self.bandpass_low = bandpass_low
        self.bandpass_high = bandpass_high
        self.saturation_gain = saturation_gain
        self.static_gain = static_gain

    def apply(self, pcm_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Applies bandpass filtering, harmonic saturation, and optional static hiss.
        Input: 1D Float32 NumPy array [-1.0, 1.0].
        Output: 1D Float32 NumPy array [-1.0, 1.0].
        """
        if len(pcm_data) == 0:
            return pcm_data

        data = pcm_data.astype(np.float32)

        # 1. 4th-order Butterworth bandpass filter via Second-Order Sections (SOS)
        nyquist = sample_rate * 0.5
        low = max(50.0, float(self.bandpass_low)) / nyquist
        high = min(nyquist - 50.0, float(self.bandpass_high)) / nyquist

        if low < high and 0.0 < low < 1.0 and 0.0 < high < 1.0:
            sos = signal.butter(N=4, Wn=[low, high], btype="bandpass", output="sos")
            filtered = signal.sosfilt(sos, data).astype(np.float32)
        else:
            filtered = data

        # 2. Tanh soft-clipping saturation (analog distortion / radio warmth)
        saturated = np.tanh(self.saturation_gain * filtered)

        # 3. Subtle background RF white noise
        if self.static_gain > 0.0:
            noise = np.random.normal(0, self.static_gain, len(saturated)).astype(np.float32)
            # High-pass filter noise slightly
            combined = saturated + noise
        else:
            combined = saturated

        # 4. Peak normalize to prevent DAC clipping
        max_val = np.max(np.abs(combined))
        if max_val > 0.95:
            combined = combined * (0.95 / max_val)

        return combined.astype(np.float32)


# ==============================================================================
# SYNTHETIC SQUELCH / MIC CLICK GENERATOR
# ==============================================================================

class RadioSquelchSynthesizer:
    """
    Synthesizes realistic RF squelch bursts and mic clicks in RAM.
    """
    @staticmethod
    def generate_lead_click(sample_rate: int) -> np.ndarray:
        """Short 25ms lead click when radio opens."""
        num_samples = int(sample_rate * 0.025)
        t = np.linspace(0, 0.025, num_samples, endpoint=False)
        # 1.8 kHz decaying sine burst + noise transient
        tone = np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 150)
        noise = np.random.normal(0, 0.4, num_samples) * np.exp(-t * 200)
        burst = (0.5 * tone + 0.5 * noise).astype(np.float32)
        return burst / max(0.01, np.max(np.abs(burst))) * 0.4

    @staticmethod
    def generate_tail_click(sample_rate: int) -> np.ndarray:
        """35ms double-click squelch burst when radio transmission finishes."""
        num_samples = int(sample_rate * 0.035)
        t = np.linspace(0, 0.035, num_samples, endpoint=False)
        # Double chirps at 2.4 kHz and 1.2 kHz
        chirp = np.sin(2 * np.pi * 2400 * t) * np.sin(2 * np.pi * 120 * t)
        noise = np.random.normal(0, 0.3, num_samples) * (t > 0.015)
        burst = (0.6 * chirp + 0.4 * noise).astype(np.float32)
        return burst / max(0.01, np.max(np.abs(burst))) * 0.4


# ==============================================================================
# WINDOWS GAME AUDIO DUCKING (PYCAW)
# ==============================================================================

class AudioDucker:
    """
    Controls master audio volume of target process (acc.exe) via WASAPI / pycaw.
    Smoothly ramps down during radio speech and ramps back up upon conclusion.
    """
    def __init__(self, config: DuckingConfig):
        self.config = config
        self._is_ducked = False
        self._original_volume: float = 1.0
        self._lock = threading.Lock()

    @property
    def is_ducked(self) -> bool:
        return self._is_ducked

    def _get_target_session(self):
        """Finds the WASAPI audio volume interface for target process."""
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass
        try:
            from pycaw.pycaw import AudioUtilities
            sessions = AudioUtilities.GetAllSessions()
            for session in sessions:
                proc = session.Process
                if proc and proc.name().lower() == self.config.target_process.lower():
                    return session.SimpleAudioVolume
        except Exception:
            pass
        return None

    def duck(self):
        """Attenuates target process volume smoothly to duck_volume."""
        if not self.config.enabled:
            return

        with self._lock:
            if self._is_ducked:
                return
            volume_interface = self._get_target_session()
            if volume_interface:
                try:
                    self._original_volume = volume_interface.GetMasterVolume()
                    volume_interface.SetMasterVolume(self.config.duck_volume, None)
                    self._is_ducked = True
                except Exception:
                    pass
            else:
                self._is_ducked = True

    def restore(self):
        """Restores target process volume back to baseline."""
        if not self.config.enabled:
            return

        with self._lock:
            if not self._is_ducked:
                return
            volume_interface = self._get_target_session()
            if volume_interface:
                try:
                    volume_interface.SetMasterVolume(self._original_volume, None)
                except Exception:
                    pass
            self._is_ducked = False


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
                        callback=self._audio_callback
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
            # Prime active buffer with pre-roll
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
                # Keep rolling pre-roll buffer filled
                for s in samples:
                    self._ring_buffer.append(s)

    def get_recorded_wav(self) -> Tuple[io.BytesIO, float]:
        """
        Concatenates recorded chunks into an in-memory WAV buffer.
        Returns: (wav_bytes_io, duration_seconds)
        """
        with self._lock:
            if not self._active_buffer:
                # Return empty buffer
                empty_wav = io.BytesIO()
                wavfile.write(empty_wav, self.sample_rate, np.zeros(0, dtype=np.int16))
                empty_wav.seek(0)
                return empty_wav, 0.0

            all_samples = np.concatenate(self._active_buffer)
            duration_s = len(all_samples) / float(self.sample_rate)

            # Convert Float32 to 16-bit PCM for Whisper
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
# IN-MEMORY AUDIO PLAYER (NON-BLOCKING WITH PREEMPTION)
# ==============================================================================

class AudioPlayer:
    """
    Non-blocking sounddevice audio player supporting instant cancellation (barge-in).
    """
    def __init__(self, output_device: Optional[int] = None):
        self.output_device = output_device
        self._is_playing = False

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def play(self, pcm_data: np.ndarray, sample_rate: int, blocking: bool = False):
        """Plays 1D Float32 PCM numpy array."""
        if len(pcm_data) == 0:
            return

        self._is_playing = True
        try:
            contig_pcm = np.ascontiguousarray(pcm_data, dtype=np.float32)
            if contig_pcm.ndim == 1:
                contig_pcm = contig_pcm.reshape(-1, 1)
            sd.play(contig_pcm, samplerate=sample_rate, device=self.output_device)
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
