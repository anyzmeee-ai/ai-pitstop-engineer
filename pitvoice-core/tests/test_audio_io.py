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


def test_audio_ducker_wasapi_com_lifecycle_and_multi_process(monkeypatch, caplog):
    import types
    import logging
    import threading

    com_events = []
    fake_comtypes = types.SimpleNamespace(
        CoInitialize=lambda: com_events.append("init"),
        CoUninitialize=lambda: com_events.append("uninit"),
    )
    monkeypatch.setitem(sys.modules, "comtypes", fake_comtypes)

    class FakeVolume:
        def __init__(self, initial):
            self.vol = float(initial)
            self.history = [float(initial)]

        def GetMasterVolume(self):
            return self.vol

        def SetMasterVolume(self, v, _ctx):
            self.vol = float(v)
            self.history.append(float(v))

    class FakeProc:
        def __init__(self, pid, name):
            self.pid = pid
            self._name = name

        def name(self):
            return self._name

    class FakeSession:
        def __init__(self, pid, name, initial_vol):
            self.Process = FakeProc(pid, name)
            self.SimpleAudioVolume = FakeVolume(initial_vol)

    sessions = [
        FakeSession(101, "AC2-Win64-Shipping.exe", 1.0),
        FakeSession(102, "acc.exe", 0.8),
        FakeSession(103, "MyCustomSim.exe", 0.9),
        FakeSession(104, "spotify.exe", 0.9),
    ]
    fake_pycaw_mod = types.SimpleNamespace(
        AudioUtilities=types.SimpleNamespace(GetAllSessions=lambda: sessions)
    )
    fake_pycaw_pkg = types.SimpleNamespace(pycaw=fake_pycaw_mod)
    monkeypatch.setitem(sys.modules, "pycaw", fake_pycaw_pkg)
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", fake_pycaw_mod)

    ducker = AudioDucker(DuckingConfig(
        enabled=True,
        target_process="AC2-Win64-Shipping.exe",
        target_processes=["AC2-Win64-Shipping.exe", "acc.exe", "AssettoCorsaCompetizione.exe"],
        duck_volume=0.25,
        ramp_down_ms=0,
        ramp_up_ms=0,
        release_hold_ms=0,
        watchdog_timeout_s=0.0,
    ))

    with caplog.at_level(logging.INFO):
        t = threading.Thread(target=lambda: ducker.duck("unit_test"))
        t.start()
        t.join(timeout=2.0)

    assert ducker.is_ducked is True
    assert sessions[0].SimpleAudioVolume.vol == pytest.approx(0.25, abs=1e-4)
    assert sessions[1].SimpleAudioVolume.vol == pytest.approx(0.20, abs=1e-4)
    assert sessions[2].SimpleAudioVolume.vol == pytest.approx(0.90, abs=1e-4)  # not targeted
    assert sessions[3].SimpleAudioVolume.vol == pytest.approx(0.90, abs=1e-4)  # unrelated
    assert "Ducking AC2-Win64-Shipping.exe: 100% -> 25%" in caplog.text

    with caplog.at_level(logging.INFO):
        ducker.restore()

    assert ducker.is_ducked is False
    assert sessions[0].SimpleAudioVolume.vol == pytest.approx(1.0, abs=1e-4)
    assert sessions[1].SimpleAudioVolume.vol == pytest.approx(0.8, abs=1e-4)
    assert "Restored AC2-Win64-Shipping.exe -> 100%" in caplog.text
    assert com_events.count("init") >= 2
    assert com_events.count("init") == com_events.count("uninit")

    # Custom target process + force_restore fail-safe
    ducker.config.target_processes = ["MyCustomSim.exe"]
    ducker.duck("custom")
    assert sessions[2].SimpleAudioVolume.vol == pytest.approx(0.225, abs=1e-4)
    ducker.force_restore()
    assert ducker.is_ducked is False
    assert sessions[2].SimpleAudioVolume.vol == pytest.approx(0.90, abs=1e-4)


def test_radio_dsp_presence_makeup_gain_and_limiter():
    sr = 24000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    dsp = RadioDSPFilter(bandpass_low=300, bandpass_high=4200, saturation_gain=1.35, static_gain=0.0)

    quiet_tone = (0.03 * np.sin(2 * np.pi * 1200 * t)).astype(np.float32)
    out_quiet_boosted = dsp.apply(quiet_tone, sr, radio_volume=1.35)
    out_quiet_low = dsp.apply(quiet_tone, sr, radio_volume=0.60)
    assert float(np.sqrt(np.mean(np.square(out_quiet_boosted)))) > float(np.sqrt(np.mean(np.square(quiet_tone))))
    assert float(np.sqrt(np.mean(np.square(out_quiet_boosted)))) > float(np.sqrt(np.mean(np.square(out_quiet_low))))

    # Presence EQ around 2.4 kHz boosts clarity band more than 1.0 kHz
    tone_1k = (0.15 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    tone_2k4 = (0.15 * np.sin(2 * np.pi * 2400 * t)).astype(np.float32)
    rms_1k = float(np.sqrt(np.mean(np.square(dsp.apply(tone_1k, sr, radio_volume=1.0)))))
    rms_2k4 = float(np.sqrt(np.mean(np.square(dsp.apply(tone_2k4, sr, radio_volume=1.0)))))
    assert rms_2k4 > rms_1k

    # -1.0 dBFS safety limiter must prevent digital clipping even at 200% radio_volume
    hot_signal = (0.95 * np.sin(2 * np.pi * 1500 * t)).astype(np.float32)
    limited = dsp.apply(hot_signal, sr, radio_volume=2.0)
    assert float(np.max(np.abs(limited))) <= 0.892


def test_ptt_beeps_and_process_tts_mp3_bytes(monkeypatch):
    import base64
    from src import audio_io as aio

    open_loud = RadioSquelchSynthesizer.generate_ptt_open_beep(sample_rate=24000, beep_volume=1.5, radio_volume=1.5)
    open_soft = RadioSquelchSynthesizer.generate_ptt_open_beep(sample_rate=24000, beep_volume=0.25, radio_volume=1.0)
    close_beep = RadioSquelchSynthesizer.generate_ptt_close_beep(sample_rate=24000, beep_volume=1.0, radio_volume=1.35)

    assert len(open_loud) > 500
    assert len(close_beep) > 400
    assert float(np.max(np.abs(open_loud))) <= 0.892
    assert float(np.max(np.abs(close_beep))) <= 0.892
    assert float(np.max(np.abs(open_loud))) > float(np.max(np.abs(open_soft)))

    sr = 24000
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    synth_pcm = (0.08 * np.sin(2 * np.pi * 1400 * t)).astype(np.float32)
    monkeypatch.setattr(aio, "decode_mp3_bytes_to_pcm", lambda _b, sample_rate=24000: synth_pcm)

    out_pcm, out_sr, uri = aio.process_tts_mp3_bytes(
        b"fake_mp3_payload",
        dsp=RadioDSPFilter(static_gain=0.0),
        sample_rate=sr,
        radio_volume=1.35,
        dsp_enabled=True,
        tail_pcm=close_beep,
    )
    assert out_sr == sr
    assert len(out_pcm) >= len(synth_pcm) + len(close_beep)
    assert float(np.max(np.abs(out_pcm))) <= 0.892
    assert uri.startswith("data:audio/wav;base64,")
    raw_wav = base64.b64decode(uri.split(",", 1)[1])
    assert raw_wav[:4] == b"RIFF"
