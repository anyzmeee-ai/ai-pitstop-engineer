import pytest
import numpy as np
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio_io import (
    RadioDSPFilter,
    RadioSquelchSynthesizer,
    AudioDucker,
    AudioRecorder,
    AudioPlayer
)
from src.config import AudioConfig, DuckingConfig, DSPConfig

def test_radio_dsp_bandpass_attenuation():
    sample_rate = 24000
    dsp = RadioDSPFilter(bandpass_low=300, bandpass_high=3400, saturation_gain=1.5, static_gain=0.0)
    
    # 50 Hz sub-bass sine wave (outside passband)
    t = np.linspace(0, 0.5, int(sample_rate * 0.5), endpoint=False)
    sub_bass = (0.5 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
    # 1000 Hz mid-range sine wave (inside passband)
    mid_tone = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    
    filtered_bass = dsp.apply(sub_bass, sample_rate)
    filtered_mid = dsp.apply(mid_tone, sample_rate)
    
    # Mid-range energy must be significantly preserved compared to sub-bass
    bass_energy = float(np.mean(np.square(filtered_bass)))
    mid_energy = float(np.mean(np.square(filtered_mid)))
    assert mid_energy > bass_energy * 5.0

def test_radio_dsp_tanh_saturation():
    sample_rate = 24000
    dsp = RadioDSPFilter(bandpass_low=300, bandpass_high=3400, saturation_gain=2.5, static_gain=0.0)
    
    # High amplitude tone to trigger saturation
    t = np.linspace(0, 0.1, int(sample_rate * 0.1), endpoint=False)
    loud_tone = (1.5 * np.sin(2 * np.pi * 800 * t)).astype(np.float32)
    
    output = dsp.apply(loud_tone, sample_rate)
    # Saturation must keep output bounded between -1.0 and 1.0
    assert np.max(output) <= 1.05
    assert np.min(output) >= -1.05

def test_squelch_clicks_generation():
    synth = RadioSquelchSynthesizer()
    lead = synth.generate_lead_click(24000)
    tail = synth.generate_tail_click(24000)
    assert isinstance(lead, np.ndarray)
    assert isinstance(tail, np.ndarray)
    assert len(lead) > 0
    assert len(tail) > 0
    assert np.max(np.abs(lead)) <= 1.0
    assert np.max(np.abs(tail)) <= 1.0

def test_audio_ducker_graceful_missing_process():
    # acc.exe is not running in test suite; should not crash or raise uncaught exception
    cfg = DuckingConfig(enabled=True, target_process="non_existent_acc_process.exe", duck_volume=0.35)
    ducker = AudioDucker(cfg)
    assert ducker.is_ducked is False
    # duck() and restore() should safely execute as no-ops
    ducker.duck()
    ducker.restore()
    assert ducker.is_ducked is False

def test_audio_recorder_buffer_export():
    cfg = AudioConfig(recording_sample_rate=16000)
    recorder = AudioRecorder(cfg)
    
    # Simulate feeding samples while recording
    recorder.start_recording()
    dummy_samples = (0.2 * np.sin(np.linspace(0, 10, 1600))).astype(np.float32)
    recorder.feed_samples(dummy_samples)
    recorder.stop_recording()
    
    wav_buf, duration = recorder.get_recorded_wav()
    assert isinstance(wav_buf, io.BytesIO)
    assert duration > 0.0
    assert wav_buf.getbuffer().nbytes > 44  # Valid WAV header + data

def test_audio_recorder_stream_lifecycle(monkeypatch):
    cfg = AudioConfig(recording_sample_rate=16000)
    recorder = AudioRecorder(cfg)

    class MockStream:
        def __init__(self, *args, **kwargs):
            self.started = False
            self.closed = False
        def start(self):
            self.started = True
        def stop(self):
            self.started = False
        def close(self):
            self.closed = True

    import sounddevice as sd
    monkeypatch.setattr(sd, "InputStream", MockStream)

    recorder.start_stream()
    assert recorder._stream is not None
    assert recorder._stream.started is True

    recorder.stop_stream()
    assert recorder._stream is None
