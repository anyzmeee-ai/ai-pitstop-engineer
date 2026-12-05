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
    assert sessions[0].SimpleAudioVolume.vol == pytest.approx(0.50, abs=1e-4)
    assert sessions[1].SimpleAudioVolume.vol == pytest.approx(0.40, abs=1e-4)
    assert sessions[2].SimpleAudioVolume.vol == pytest.approx(0.90, abs=1e-4)  # not targeted
    assert sessions[3].SimpleAudioVolume.vol == pytest.approx(0.90, abs=1e-4)  # unrelated
    assert "Ducking AC2-Win64-Shipping.exe: 100% -> 50%" in caplog.text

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
    assert sessions[2].SimpleAudioVolume.vol == pytest.approx(0.45, abs=1e-4)
    ducker.force_restore()
    assert ducker.is_ducked is False
    assert sessions[2].SimpleAudioVolume.vol == pytest.approx(0.90, abs=1e-4)


def test_audio_ducker_ref_counted_holds_and_locked_50_percent(monkeypatch):
    import types

    fake_comtypes = types.SimpleNamespace(CoInitialize=lambda: None, CoUninitialize=lambda: None)
    monkeypatch.setitem(sys.modules, "comtypes", fake_comtypes)

    class FakeVol:
        def __init__(self, v):
            self.vol = v
            self.set_calls = []

        def GetMasterVolume(self):
            return self.vol

        def SetMasterVolume(self, v, _):
            self.vol = float(v)
            self.set_calls.append(float(v))

    vol_acc = FakeVol(1.0)
    fake_sess = types.SimpleNamespace(
        Process=types.SimpleNamespace(pid=42, name=lambda: "AC2-Win64-Shipping.exe"),
        SimpleAudioVolume=vol_acc,
    )
    fake_pycaw_mod = types.SimpleNamespace(AudioUtilities=types.SimpleNamespace(GetAllSessions=lambda: [fake_sess]))
    monkeypatch.setitem(sys.modules, "pycaw", types.SimpleNamespace(pycaw=fake_pycaw_mod))
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", fake_pycaw_mod)

    # Even if caller passes enabled=False / duck_volume=0.10, ducking locks at True & 50%
    cfg = DuckingConfig(enabled=False, duck_volume=0.10, ramp_down_ms=0, ramp_up_ms=0)
    assert cfg.enabled is True
    assert cfg.duck_volume == pytest.approx(0.50, abs=1e-4)

    ducker = AudioDucker(cfg)
    ducker.acquire_duck("ptt_hold")
    assert vol_acc.vol == pytest.approx(0.50, abs=1e-4)

    ducker.acquire_duck("radio_queue")
    # Releasing PTT while queue is still active must NOT restore ACC volume yet
    assert ducker.release_duck("ptt_hold") is False
    assert ducker.is_ducked is True
    assert vol_acc.vol == pytest.approx(0.50, abs=1e-4)

    # Direct restore() while a holder remains active also defers safely
    ducker.restore()
    assert ducker.is_ducked is True
    assert vol_acc.vol == pytest.approx(0.50, abs=1e-4)

    # Releasing last holder restores smoothly back to 100%
    assert ducker.release_duck("radio_queue") is True
    assert ducker.is_ducked is False
    assert vol_acc.vol == pytest.approx(1.0, abs=1e-4)


def test_radio_audio_queue_serialization_priority_and_stale_drop(monkeypatch):
    import threading
    import time
    from src.audio_io import RadioAudioQueue

    # Track calls and verify ZERO concurrent player overlap
    playback_log = []
    active_players = 0
    max_concurrent = 0
    first_eng_gate = threading.Event()
    first_eng_started = threading.Event()
    player_lock = threading.Lock()

    class MockPlayer:
        def __init__(self):
            self.output_device = None

        def play(self, pcm, sr, blocking=True):
            nonlocal active_players, max_concurrent
            tag = "tone" if len(pcm) == 12 else ("spotter" if len(pcm) == 20 else ("eng_gate" if len(pcm) == 30 else "eng2"))
            with player_lock:
                active_players += 1
                max_concurrent = max(max_concurrent, active_players)
                t0 = time.monotonic()
            if tag == "eng_gate":
                first_eng_started.set()
                first_eng_gate.wait(timeout=2.0)
            else:
                time.sleep(0.05)
            with player_lock:
                t1 = time.monotonic()
                active_players -= 1
                playback_log.append((tag, t0, t1))

        def stop(self):
            pass

    duck_calls = []
    restore_calls = []

    class MockDucker:
        def __init__(self):
            self._holders = set()
            self._lock = threading.Lock()

        def acquire_duck(self, holder_id="radio"):
            with self._lock:
                was_empty = len(self._holders) == 0
                self._holders.add(holder_id)
                if was_empty:
                    duck_calls.append(holder_id)

        def release_duck(self, holder_id="radio", hold_ms=0):
            with self._lock:
                self._holders.discard(holder_id)
                if not self._holders:
                    restore_calls.append(holder_id)

    clock = [100.0]
    queue = RadioAudioQueue(
        player=MockPlayer(),
        ducker=MockDucker(),
        inter_clip_gap_s=0.12,
        time_fn=lambda: clock[0],
    )
    try:
        # Scenario 1: Spotter active when Engineer arrives -> Engineer waits behind Spotter + gap
        spot_pcm = np.ones(20, dtype=np.float32) * 0.2
        eng2_pcm = np.ones(40, dtype=np.float32) * 0.2
        queue.enqueue(spot_pcm, 24000, channel="spotter", text="Car left")
        queue.enqueue(eng2_pcm, 24000, channel="engineer", text="Box this lap")
        assert queue.wait_until_idle(timeout_s=3.0) is True
        assert max_concurrent == 1
        assert len(playback_log) == 2
        assert playback_log[0][0] == "spotter"
        assert playback_log[1][0] == "eng2"
        # Inter-clip spacing >= ~0.10s (nominal 0.12s)
        assert (playback_log[1][1] - playback_log[0][2]) >= 0.09
        # Ducker engaged once & restored once after BOTH clips finished (zero pumping)
        assert len(duck_calls) == 1
        assert len(restore_calls) == 1

        # Scenario 2: Engineer speaking -> stale Spotter (>2.0s) dropped, fresh Spotter prioritizes ahead of Eng2
        playback_log.clear()
        first_eng_gate.clear()
        first_eng_started.clear()
        eng_gate_pcm = np.ones(30, dtype=np.float32) * 0.2
        completed_flags = {}

        queue.enqueue(eng_gate_pcm, 24000, channel="engineer", text="Long brief")
        assert first_eng_started.wait(timeout=1.0) is True

        # Enqueue Eng2 (priority 1), then Spotter_stale at t=100.0, then advance clock +2.5s
        queue.enqueue(eng2_pcm, 24000, channel="engineer", text="Later engineer")
        queue.enqueue(
            spot_pcm,
            24000,
            channel="spotter",
            text="Stale car left",
            on_complete=lambda ok: completed_flags.__setitem__("stale", ok),
        )
        clock[0] = 102.5
        queue.enqueue(
            np.ones(12, dtype=np.float32) * 0.2,
            24000,
            channel="spotter",
            text="Fresh Clear!",
            on_complete=lambda ok: completed_flags.__setitem__("fresh", ok),
        )
        first_eng_gate.set()
        assert queue.wait_until_idle(timeout_s=3.0) is True

        assert max_concurrent == 1
        assert completed_flags.get("stale") is False
        assert completed_flags.get("fresh") is True
        tags = [entry[0] for entry in playback_log]
        assert tags == ["eng_gate", "tone", "eng2"]  # Fresh spotter jumped ahead of Eng2!
    finally:
        queue.stop()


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


def test_radio_audio_queue_update_priority_and_expiry():
    import threading
    from src.audio_io import RadioAudioQueue

    clock = [100.0]
    first_started = threading.Event()
    release_first = threading.Event()
    playback_order = []
    status_flags = {}

    class _OrderedPlayer:
        def play(self, data, sample_rate=24000, blocking=True):
            tag = float(data[0]) if len(data) else 0.0
            playback_order.append(tag)
            if abs(tag - 0.1) < 0.01:
                first_started.set()
                release_first.wait(timeout=2.0)

        def stop(self):
            pass

    q = RadioAudioQueue(
        player=_OrderedPlayer(),
        inter_clip_gap_s=0.0,
        time_fn=lambda: clock[0],
    )
    try:
        # 1. Start blocker engineer item (0.1)
        q.enqueue(np.full(16, 0.1, dtype=np.float32), 24000, channel="engineer", text="Active PTT")
        assert first_started.wait(timeout=1.0) is True

        # 2. Enqueue low-priority periodic update (tag 0.3 -> channel="update" defaults to priority=2)
        upd_item = q.enqueue(
            np.full(16, 0.3, dtype=np.float32),
            24000,
            channel="update",
            text="Tyres look good.",
            on_complete=lambda ok: status_flags.__setitem__("upd1", ok),
        )
        assert upd_item.priority == 2
        assert upd_item.max_age_s == 15.0

        # 3. Enqueue manual engineer reply (0.2 -> prio=1) and spotter (0.9 -> prio=0)
        q.enqueue(np.full(16, 0.2, dtype=np.float32), 24000, channel="engineer", text="Queued PTT")
        q.enqueue(np.full(16, 0.9, dtype=np.float32), 24000, channel="spotter", text="Car right")

        release_first.set()
        assert q.wait_until_idle(timeout_s=2.0) is True

        # Expected playback order: active(0.1) -> spotter(0.9) -> engineer(0.2) -> update(0.3)
        rounded = [round(x, 1) for x in playback_order]
        assert rounded == [0.1, 0.9, 0.2, 0.3]
        assert status_flags.get("upd1") is True

        # 4. Stale update older than 15.0s is expired silently
        playback_order.clear()
        release_first.clear()
        first_started.clear()
        q.enqueue(np.full(16, 0.1, dtype=np.float32), 24000, channel="engineer", text="Long reply")
        assert first_started.wait(timeout=1.0) is True
        q.enqueue(
            np.full(16, 0.4, dtype=np.float32),
            24000,
            channel="update",
            text="Stale update",
            on_complete=lambda ok: status_flags.__setitem__("upd_stale", ok),
        )
        clock[0] = 120.0  # +20s > 15s max_age_s
        release_first.set()
        assert q.wait_until_idle(timeout_s=2.0) is True
        assert status_flags.get("upd_stale") is False
        assert [round(x, 1) for x in playback_order] == [0.1]
    finally:
        q.stop()


def test_radio_audio_queue_spotter_uses_250ms_duck_release():
    from src.audio_io import RadioAudioQueue

    release_calls = []

    class _MockDucker:
        def acquire_duck(self, holder_id="radio"):
            return True

        def release_duck(self, holder_id="radio", hold_ms=0, ramp_up_ms=None):
            release_calls.append((holder_id, ramp_up_ms))
            return True

    class _InstantPlayer:
        def play(self, data, sample_rate=24000, blocking=True):
            pass

        def stop(self):
            pass

    q = RadioAudioQueue(player=_InstantPlayer(), ducker=_MockDucker(), inter_clip_gap_s=0.0)
    try:
        q.enqueue(np.full(16, 0.1, dtype=np.float32), 24000, channel="spotter", text="Car left")
        q.enqueue(np.full(16, 0.2, dtype=np.float32), 24000, channel="engineer", text="Box this lap")
        assert q.wait_until_idle(timeout_s=2.0) is True
        assert len(release_calls) == 2
        assert release_calls[0][1] == 250
        assert release_calls[1][1] is None
    finally:
        q.stop()


def test_list_audio_devices_prefers_wasapi_exclusively_and_deduplicates(monkeypatch):
    from types import SimpleNamespace
    from src import audio_io as aio

    hostapis = [
        {"name": "MME", "default_input_device": 1, "default_output_device": 3},
        {"name": "Windows DirectSound", "default_input_device": 5, "default_output_device": 6},
        {"name": "Windows WASAPI", "default_input_device": 12, "default_output_device": 11},
        {"name": "Windows WDM-KS", "default_input_device": 20, "default_output_device": 21},
    ]
    devices = [
        {"name": "Microsoft Sound Mapper - Input", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Microphone Array (Senary Audio)", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Microsoft Sound Mapper - Output", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "FxSound Speakers (FxSound Audio", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Primary Sound Capture Driver", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Microphone Array (Senary Audio)", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Primary Sound Driver", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Speakers (Senary Audio)", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Input ()", "hostapi": 3, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Microphone Array 1 (Senary Audio capture)", "hostapi": 3, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "FxSound Speakers (FxSound Audio Enhancer)", "hostapi": 2, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Speakers (Senary Audio)", "hostapi": 2, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Microphone Array (Senary Audio) [Windows WASAPI]", "hostapi": 2, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Microphone Array (Senary Audio)", "hostapi": 2, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Headphones (@System32\\drivers\\bthhfenum.sys,#2)", "hostapi": 2, "max_input_channels": 0, "max_output_channels": 2},
    ]

    monkeypatch.setattr(aio.sd, "query_hostapis", lambda: hostapis)
    monkeypatch.setattr(aio.sd, "query_devices", lambda: devices)
    monkeypatch.setattr(aio.sd, "default", SimpleNamespace(device=(12, 11)), raising=False)

    res = aio.list_audio_devices()
    assert res["inputs"] == [
        {
            "index": 12,
            "name": "Microphone Array (Senary Audio)",
            "hostapi": "Windows WASAPI",
            "is_default": True,
        }
    ]
    assert [d["name"] for d in res["outputs"]] == [
        "FxSound Speakers (FxSound Audio Enhancer)",
        "Speakers (Senary Audio)",
    ]
    assert [d["index"] for d in res["outputs"]] == [10, 11]
    assert all(d["hostapi"] == "Windows WASAPI" for d in res["outputs"])


def test_list_audio_devices_falls_back_when_wasapi_absent(monkeypatch):
    from types import SimpleNamespace
    from src import audio_io as aio

    hostapis = [
        {"name": "MME", "default_input_device": 1, "default_output_device": 2},
        {"name": "Windows WASAPI", "default_input_device": None, "default_output_device": 3},
        {"name": "Windows WDM-KS", "default_input_device": 4, "default_output_device": 4},
    ]
    devices = [
        {"name": "Microsoft Sound Mapper - Input", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "USB Sim Mic", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0},
        {"name": "Desktop Speakers", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Studio Headphones", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Microphone Array 2 (Senary Audio capture)", "hostapi": 2, "max_input_channels": 2, "max_output_channels": 0},
    ]

    monkeypatch.setattr(aio.sd, "query_hostapis", lambda: hostapis)
    monkeypatch.setattr(aio.sd, "query_devices", lambda: devices)
    monkeypatch.setattr(aio.sd, "default", SimpleNamespace(device=(1, 3)), raising=False)

    res = aio.list_audio_devices()
    assert len(res["inputs"]) == 1
    assert res["inputs"][0]["name"] == "USB Sim Mic"
    assert res["inputs"][0]["hostapi"] == "MME"
    assert res["outputs"] == [
        {
            "index": 3,
            "name": "Studio Headphones",
            "hostapi": "Windows WASAPI",
            "is_default": True,
        }
    ]


def test_sanitize_audio_device_config_resets_unplugged_device(monkeypatch):
    from types import SimpleNamespace
    from src import audio_io as aio

    hostapis = [{"name": "Windows WASAPI", "default_input_device": 4, "default_output_device": 5}]
    devices = [
        {"name": "Microphone Array (Senary Audio)", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Speakers (Senary Audio)", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2},
    ]
    # Keep device list indices 0 & 1 matching
    monkeypatch.setattr(aio.sd, "query_hostapis", lambda: hostapis)
    monkeypatch.setattr(aio.sd, "query_devices", lambda: devices)
    monkeypatch.setattr(aio.sd, "default", SimpleNamespace(device=(0, 1)), raising=False)

    cfg = AudioConfig(
        input_device_index=99,
        output_device_index=None,
        input_device_name="Unplugged USB Headset",
        output_device_name="Speakers (Senary Audio)",
    )
    sanitized = aio.sanitize_audio_device_config(cfg)
    assert sanitized.input_device_index is None
    assert sanitized.input_device_name == "System default"
    assert sanitized.output_device_index == 1
    assert sanitized.output_device_name == "Speakers (Senary Audio)"
