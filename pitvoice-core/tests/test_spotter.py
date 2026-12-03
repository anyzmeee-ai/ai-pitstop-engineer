"""
Unit tests for ACC Live Spotter Engine (compass-invariant local projection,
state machine debounce, Calm/Normal/Chatty & Classic/Ultra-Short modes,
and pre-synthesized spotter_cache WAV bank).
"""

import asyncio
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_io import RadioDSPFilter
from src.config import AppConfig
from src.spotter import (
    SPOTTER_PHRASES,
    SpotterAudioCache,
    SpotterEngine,
    resolve_spotter_voice,
)
from src.telemetry import MockTelemetryProvider, TelemetrySnapshot


def _make_snap(
    px: float,
    pz: float,
    opponents: list,
    *,
    heading_rad=0.0,
    world_vel_x=0.0,
    world_vel_z=0.0,
    speed_kmh=140.0,
    is_live=True,
    is_in_pit=False,
) -> TelemetrySnapshot:
    cars = [
        {"car_id": 1, "is_player": True, "is_in_pit": is_in_pit, "x": px, "y": 1.0, "z": pz},
        *opponents,
    ]
    return TelemetrySnapshot(
        speed_kmh=speed_kmh,
        is_live=is_live,
        is_in_pit=is_in_pit,
        heading_rad=heading_rad,
        world_vel_x=world_vel_x,
        world_vel_z=world_vel_z,
        cars=cars,
    )


def test_spotter_geometry_compass_invariant_headings():
    engine = SpotterEngine(debounce_ms=0.0, min_speed_kmh=0.0, launch_grace_s=0.0)

    # ACC world coordinates are right-handed Y-up (X, Y, Z) with X x Y = Z:
    # Moving along fwd=(fwd_x, fwd_z), right=(fwd x up)=(-fwd_z, fwd_x).
    # Left opp -> rel_right < 0 ("LEFT"), Right opp -> rel_right > 0 ("RIGHT").
    test_cases = [
        # (vx, vz), heading, player(px, pz), left_opp(x, z), right_opp(x, z)
        ((0.0, 35.0), 0.0, (100.0, 200.0), (102.2, 201.0), (97.7, 199.0)),             # North (+Z)
        ((35.0, 0.0), math.pi / 2.0, (100.0, 200.0), (101.0, 197.6), (99.0, 202.5)),   # East (+X)
        ((0.0, -35.0), math.pi, (100.0, 200.0), (97.5, 198.5), (102.5, 201.2)),        # South (-Z)
        ((-35.0, 0.0), -math.pi / 2.0, (100.0, 200.0), (99.0, 202.2), (101.0, 197.8)), # West (-X)
    ]

    for (vx, vz), heading, (px, pz), (lx, lz), (rx, rz) in test_cases:
        # 1. Verify using live velocity vector (vx, vz) > 2 m/s (even if heading_rad is noisy)
        snap_left_vel = _make_snap(
            px, pz,
            [{"car_id": 2, "x": lx, "y": 1.0, "z": lz, "is_in_pit": False}],
            heading_rad=heading + 1.2,  # Intentionally offset heading to confirm (vx, vz) wins when > 2 m/s
            world_vel_x=vx,
            world_vel_z=vz,
        )
        assert engine.detect_relative_cars(snap_left_vel)[0] == "LEFT"

        snap_right_vel = _make_snap(
            px, pz,
            [{"car_id": 3, "x": rx, "y": 1.0, "z": rz, "is_in_pit": False}],
            heading_rad=heading,
            world_vel_x=vx,
            world_vel_z=vz,
        )
        assert engine.detect_relative_cars(snap_right_vel)[0] == "RIGHT"

        # 2. Verify heading_rad fallback when stationary/slow (vx=0, vz=0)
        snap_left_hdg = _make_snap(
            px, pz,
            [{"car_id": 2, "x": lx, "y": 1.0, "z": lz, "is_in_pit": False}],
            heading_rad=heading,
        )
        assert engine.detect_relative_cars(snap_left_hdg)[0] == "LEFT"

        snap_right_hdg = _make_snap(
            px, pz,
            [{"car_id": 3, "x": rx, "y": 1.0, "z": rz, "is_in_pit": False}],
            heading_rad=heading,
        )
        assert engine.detect_relative_cars(snap_right_hdg)[0] == "RIGHT"

        snap_three = _make_snap(
            px,
            pz,
            [
                {"car_id": 2, "x": lx, "y": 1.0, "z": lz, "is_in_pit": False},
                {"car_id": 3, "x": rx, "y": 1.0, "z": rz, "is_in_pit": False},
            ],
            heading_rad=heading,
            world_vel_x=vx,
            world_vel_z=vz,
        )
        assert engine.detect_relative_cars(snap_three)[0] == "THREE_WIDE"

    # Thresholds & exclusions: pitlane, uninitialized (0,0,0), >4.4m ahead enter, >3.8m wide enter, <=0.6m center
    snap_excluded = _make_snap(
        0.0,
        0.0,
        [
            {"car_id": 1, "is_player": False, "x": 2.5, "y": 1.0, "z": 0.0, "is_in_pit": False},   # playerCarID
            {"car_id": 10, "x": 2.5, "y": 1.0, "z": 0.0, "is_in_pit": True},   # in pitlane
            {"car_id": 11, "x": 0.0, "y": 0.0, "z": 0.0, "is_in_pit": False},  # zeroed ACC slot
            {"car_id": 12, "x": 2.5, "y": 1.0, "z": 4.6, "is_in_pit": False},  # >4.4m enter longitudinal
            {"car_id": 13, "x": -4.0, "y": 1.0, "z": 0.0, "is_in_pit": False}, # >3.8m enter lateral
            {"car_id": 14, "x": -0.5, "y": 1.0, "z": 0.0, "is_in_pit": False}, # <=0.6m center overlap
        ],
        heading_rad=0.0,
    )
    assert engine.detect_relative_cars(snap_excluded)[0] == "CLEAR"


def test_spotter_state_machine_debounce_and_modes():
    clock = [10.0]
    engine = SpotterEngine(
        enter_debounce_ms=180.0,
        clear_debounce_ms=500.0,
        side_cooldown_s=2.5,
        min_speed_kmh=40.0,
        normal_still_there_s=2.8,
        chatty_still_there_s=1.8,
        time_fn=lambda: clock[0],
    )
    cfg = AppConfig()
    cfg.ai.tts_voice_en = "en-GB-RyanNeural"
    cfg.ui.spotter_enabled = True
    cfg.ui.spotter_calls = "normal"
    cfg.ui.spotter_style = "classic"
    cfg.ui.spotter_voice = "same"
    assert resolve_spotter_voice(cfg) == "en-GB-RyanNeural"

    # Under ACC coords facing +Z (vx=0, vz=35): x=+2.4 is LEFT, x=-2.4 is RIGHT
    snap_left = _make_snap(
        0.0, 0.0,
        [{"car_id": 7, "x": 2.4, "y": 1.0, "z": 0.5, "is_in_pit": False}],
        world_vel_x=0.0, world_vel_z=35.0,
    )
    snap_clear = _make_snap(0.0, 0.0, [], world_vel_x=0.0, world_vel_z=35.0)

    # Single jitter frame < 180ms must NOT trigger
    assert engine.evaluate(snap_left, cfg) is None
    clock[0] = 10.10
    assert engine.evaluate(snap_left, cfg) is None
    clock[0] = 10.19
    callout1 = engine.evaluate(snap_left, cfg)
    assert callout1 is not None
    assert callout1.phrase_key == "car_left"
    assert callout1.text == "Car left."
    assert callout1.voice == "en-GB-RyanNeural"

    # Normal mode emits "Still there." if overlap persists >2.8s
    clock[0] = 12.0
    assert engine.evaluate(snap_left, cfg) is None
    clock[0] = 13.05
    callout_still = engine.evaluate(snap_left, cfg)
    assert callout_still is not None
    assert callout_still.phrase_key == "still_there"
    assert callout_still.text == "Still there."

    # Clear transition requires 500ms clear dwell before calling "Clear."
    clock[0] = 13.20
    assert engine.evaluate(snap_clear, cfg) is None
    clock[0] = 13.55  # Only 350ms clear < 500ms
    assert engine.evaluate(snap_clear, cfg) is None
    clock[0] = 13.72  # 520ms >= 500ms
    callout_clear = engine.evaluate(snap_clear, cfg)
    assert callout_clear is not None
    assert callout_clear.phrase_key == "clear"
    assert callout_clear.text == "Clear."

    # Calm mode + Ultra-Short + Custom voice -> NO Clear, NO Still there, short callouts
    cfg.ui.spotter_calls = "calm"
    cfg.ui.spotter_style = "ultra_short"
    cfg.ui.spotter_voice = "en-GB-SoniaNeural"
    assert resolve_spotter_voice(cfg) == "en-GB-SoniaNeural"

    snap_three = _make_snap(
        0.0,
        0.0,
        [
            {"car_id": 7, "x": 2.4, "y": 1.0, "z": 0.0, "is_in_pit": False},
            {"car_id": 8, "x": -2.4, "y": 1.0, "z": 0.0, "is_in_pit": False},
        ],
        world_vel_x=0.0,
        world_vel_z=35.0,
    )
    clock[0] = 20.0
    engine.evaluate(snap_three, cfg)
    clock[0] = 20.20
    c_mid = engine.evaluate(snap_three, cfg)
    assert c_mid is not None
    assert c_mid.text == "Middle!"
    assert c_mid.voice == "en-GB-SoniaNeural"

    clock[0] = 25.0
    assert engine.evaluate(snap_three, cfg) is None  # Calm does not spam "Still there"
    clock[0] = 25.2
    engine.evaluate(snap_clear, cfg)
    clock[0] = 25.75
    assert engine.evaluate(snap_clear, cfg) is None  # Calm suppresses "Clear"

    # Chatty mode emits hold_line / still_there rapidly
    cfg.ui.spotter_calls = "chatty"
    clock[0] = 30.0
    engine.evaluate(snap_left, cfg)
    clock[0] = 30.20
    c_l = engine.evaluate(snap_left, cfg)
    assert c_l is not None and c_l.text == "Left!"
    clock[0] = 32.10
    c_chat1 = engine.evaluate(snap_left, cfg)
    assert c_chat1 is not None and c_chat1.phrase_key == "still_there"
    clock[0] = 34.00
    c_chat2 = engine.evaluate(snap_left, cfg)
    assert c_chat2 is not None and c_chat2.phrase_key == "hold_line"
    assert c_chat2.text == "Hold line!"


def test_spotter_hysteresis_cooldown_speed_gate_and_launch_grace():
    clock = [10.0]
    engine = SpotterEngine(
        enter_debounce_ms=180.0,
        clear_debounce_ms=500.0,
        side_cooldown_s=2.5,
        min_speed_kmh=40.0,
        launch_grace_s=4.0,
        time_fn=lambda: clock[0],
    )
    cfg = AppConfig()
    cfg.ui.spotter_enabled = True
    cfg.ui.spotter_calls = "normal"
    cfg.ui.spotter_style = "classic"

    # 1. Starting grid (< 5 km/h) -> accelerating -> suppressed during 4.0s grace & below 40 km/h
    opp_left_in = [{"car_id": 2, "x": 3.5, "y": 1.0, "z": 1.0, "is_in_pit": False}]
    assert engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=0.0, world_vel_z=0.0), cfg) is None
    clock[0] = 10.5
    assert engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=15.0, world_vel_z=4.2), cfg) is None
    clock[0] = 12.5  # 2.0s after leaving standstill -> fast (75 km/h) but STILL inside 4.0s grace
    assert engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=75.0, world_vel_z=20.8), cfg) is None
    clock[0] = 14.6  # 4.1s after leaving standstill, wait 180ms enter dwell
    assert engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=120.0, world_vel_z=33.0), cfg) is None
    clock[0] = 14.80
    first_call = engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=120.0, world_vel_z=33.0), cfg)
    assert first_call is not None and first_call.phrase_key == "car_left"

    # 2. Hysteresis: opp drifts slightly outside enter (3.8m) to 4.5m lat / 5.0m lon (<5.4/4.8 exit) -> stays LEFT!
    opp_borderline = [{"car_id": 2, "x": 4.5, "y": 1.0, "z": 5.0, "is_in_pit": False}]
    clock[0] = 15.6
    assert engine.evaluate(_make_snap(0, 0, opp_borderline, speed_kmh=120.0, world_vel_z=33.0), cfg) is None
    assert engine.confirmed_state == "LEFT"

    # Opp moves beyond exit boundary (>4.8m lat) -> clears after 500ms
    opp_far = [{"car_id": 2, "x": 5.1, "y": 1.0, "z": 0.0, "is_in_pit": False}]
    clock[0] = 15.7
    assert engine.evaluate(_make_snap(0, 0, opp_far, speed_kmh=120.0, world_vel_z=33.0), cfg) is None
    clock[0] = 16.25
    clr_call = engine.evaluate(_make_snap(0, 0, opp_far, speed_kmh=120.0, world_vel_z=33.0), cfg)
    assert clr_call is not None and clr_call.phrase_key == "clear"

    # 3. Per-side 2.5s cooldown: re-entering LEFT at t=16.5s (< 2.5s since 14.80s) is suppressed!
    clock[0] = 16.5
    engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=120.0, world_vel_z=33.0), cfg)
    clock[0] = 16.72  # 16.72 - 14.80 = 1.92s < 2.5s -> NO duplicate Car left!
    assert engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=120.0, world_vel_z=33.0), cfg) is None

    # After separating cleanly and waiting > 2.5s since 14.80s, Car left speaks again
    clock[0] = 17.5
    engine.evaluate(_make_snap(0, 0, [], speed_kmh=120.0, world_vel_z=33.0), cfg)
    clock[0] = 18.05  # 550ms clear dwell
    engine.evaluate(_make_snap(0, 0, [], speed_kmh=120.0, world_vel_z=33.0), cfg)
    clock[0] = 18.2
    engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=120.0, world_vel_z=33.0), cfg)
    clock[0] = 18.42  # 18.42 - 14.80 = 3.62s >= 2.5s -> speaks cleanly
    re_call = engine.evaluate(_make_snap(0, 0, opp_left_in, speed_kmh=120.0, world_vel_z=33.0), cfg)
    assert re_call is not None and re_call.phrase_key == "car_left"


def test_spotter_audio_cache_warm_and_lookup(tmp_path, monkeypatch):
    from src import spotter as spotter_mod

    sr = 24000
    synth_pcm = (0.15 * np.sin(2 * np.pi * 1100 * np.linspace(0, 0.25, int(sr * 0.25)))).astype(np.float32)
    tts_calls = []

    class FakeTTS:
        async def _stream_edge_tts_mp3(self, text, voice, rate="+8%"):
            tts_calls.append((text, voice, rate))
            return b"fake_mp3_data"

    monkeypatch.setattr(spotter_mod, "decode_mp3_bytes_to_pcm", lambda _b, _sr=24000: synth_pcm)

    cache = SpotterAudioCache(cache_dir=tmp_path / "spotter_cache", sample_rate=sr)
    assert cache.phrase_path("en-GB-RyanNeural", "classic", "car_left").name.startswith("v2__")
    warmed_count = asyncio.run(cache.warm_voice_style(FakeTTS(), "en-GB-RyanNeural", "classic"))
    assert warmed_count == len(SPOTTER_PHRASES["classic"])
    assert len(tts_calls) == len(SPOTTER_PHRASES["classic"])
    assert all(r == "+8%" for _, _, r in tts_calls)

    # Warm again -> skips all cached phrases
    warmed_again = asyncio.run(cache.warm_voice_style(FakeTTS(), "en-GB-RyanNeural", "classic"))
    assert warmed_again == 0

    # Reload cache cleanly from disk with cleared RAM cache
    cache._ram_cache.clear()
    dsp = spotter_mod.create_spotter_dsp_filter()
    assert dsp.bandpass_high == 3800
    assert dsp.static_gain == 0.0
    res = cache.get_processed_pcm("car_left", "en-GB-RyanNeural", "classic", dsp=dsp, radio_volume=1.35, dsp_enabled=True)
    assert res is not None
    pcm_out, out_sr = res
    assert out_sr == sr
    assert len(pcm_out) == len(synth_pcm)
    assert float(np.max(np.abs(pcm_out))) <= 0.892


def test_telemetry_snapshot_extracts_heading_and_world_vel():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    assert snap.heading_rad is not None
    assert math.isfinite(snap.heading_rad)
    assert math.hypot(snap.world_vel_x, snap.world_vel_z) > 10.0
    assert len(snap.cars) >= 3
    assert "y" not in snap.cars[0]


def test_server_spotter_pipeline_enqueues_on_live_telemetry(tmp_path, monkeypatch):
    from src import server

    enqueued = []
    monkeypatch.setattr(server.radio_hub.audio_queue, "enqueue", lambda *a, **kw: enqueued.append((a, kw)))
    # Seed cached phrase so zero network TTS needed
    pcm_fake = (0.15 * np.sin(2 * np.pi * 880 * np.linspace(0, 0.15, 3600))).astype(np.float32)
    orig_cache = server.radio_hub.spotter_cache
    server.radio_hub.spotter_cache = SpotterAudioCache(cache_dir=tmp_path / "sc", sample_rate=24000)
    server.radio_hub.spotter_engine = SpotterEngine(debounce_ms=0.0, min_speed_kmh=0.0, launch_grace_s=0.0)
    try:
        server.telemetry_hub.config.ui.spotter_enabled = True
        server.telemetry_hub.config.ui.spotter_calls = "normal"
        server.telemetry_hub.config.ui.spotter_style = "classic"
        server.telemetry_hub.config.ui.spotter_voice = "same"
        voice = resolve_spotter_voice(server.telemetry_hub.config)
        server.radio_hub.spotter_cache.save_wav_pcm(voice, "classic", "car_right", pcm_fake, 24000)

        # In ACC right-handed (X, Y, Z) facing +Z (vz=35): x=-2.3 is RIGHT -> "car_right"
        snap = _make_snap(0.0, 0.0, [{"car_id": 22, "x": -2.3, "y": 1.0, "z": 0.0, "is_in_pit": False}], heading_rad=0.0, world_vel_z=35.0)
        callout = server.radio_hub.spotter_engine.evaluate(snap, server.telemetry_hub.config)
        assert callout is not None
        assert callout.phrase_key == "car_right"
        asyncio.run(server.radio_hub.enqueue_spotter_callout(callout))
        assert len(enqueued) == 1
        assert enqueued[0][1]["channel"] == "spotter"
        assert enqueued[0][1]["max_age_s"] == 2.0

        # Confirm offline/uncached spotter callout never emits harsh PTT radio chirp fallback
        missing_callout = server.radio_hub.spotter_engine.evaluate(
            _make_snap(0.0, 0.0, [{"car_id": 23, "x": 2.3, "y": 1.0, "z": 0.0, "is_in_pit": False}], heading_rad=0.0, world_vel_z=35.0),
            server.telemetry_hub.config,
        )
        assert missing_callout is not None and missing_callout.phrase_key == "car_left"
        monkeypatch.setattr(server.radio_hub.spotter_cache, "warm_voice_style", lambda *a, **kw: asyncio.sleep(0))
        asyncio.run(server.radio_hub.enqueue_spotter_callout(missing_callout))
        assert len(enqueued) == 1  # No harsh PTT beep queued!
    finally:
        server.radio_hub.spotter_cache = orig_cache
        server.radio_hub.spotter_engine.reset()
