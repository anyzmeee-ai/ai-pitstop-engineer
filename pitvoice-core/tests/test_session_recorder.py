"""
Unit tests for SessionRecorder automatic JSON saving on checkered flag / race finish.
"""

import json
from pathlib import Path
import pytest
from src.session_recorder import SessionRecorder
from src.telemetry import TelemetrySnapshot


@pytest.fixture
def temp_session_dir(tmp_path):
    d = tmp_path / "sessions"
    d.mkdir()
    return d


def test_session_recorder_no_save_during_active_race(temp_session_dir):
    recorder = SessionRecorder(output_dir=temp_session_dir)
    recorder.start_session(
        session_id="monza_test_01",
        track_name="Autodromo Nazionale Monza",
        car_model="Ferrari 296 GT3 (#27)",
        session_type="RACE 60 MIN",
        start_position=4
    )

    # Lap 10 of 28, green flag
    snap = TelemetrySnapshot(
        speed_kmh=240.0,
        rpm=7500,
        gear=5,
        fuel_liters=45.0,
        completed_laps=10,
        total_laps=28,
        flag=7,  # Green flag
        position=3,
        track="Monza",
        car_model="Ferrari 296 GT3"
    )

    saved_path = recorder.check_and_auto_save(snap)
    assert saved_path is None
    assert recorder.is_session_saved is False
    assert len(list(temp_session_dir.glob("*.json"))) == 0


def test_session_recorder_auto_save_on_checkered_flag(temp_session_dir):
    recorder = SessionRecorder(output_dir=temp_session_dir)
    recorder.start_session(
        session_id="monza_race_test",
        track_name="Autodromo Nazionale Monza",
        car_model="Ferrari 296 GT3 (#27)",
        session_type="RACE 60 MIN",
        start_position=4
    )

    # Record some sample laps
    recorder.record_lap(1, "1:48.500", 108.5, 27.6, 36.4, 44.5)
    recorder.record_lap(24, "1:47.892", 107.892, 27.42, 36.18, 44.292)
    recorder.record_lap(26, "1:48.410", 108.41, 27.61, 36.35, 44.45)
    recorder.pit_stop_count = 1

    # Checkered flag (flag == 5)
    snap = TelemetrySnapshot(
        speed_kmh=120.0,
        rpm=4000,
        gear=2,
        fuel_liters=38.4,
        completed_laps=28,
        total_laps=28,
        flag=5,  # Checkered Flag
        position=2,
        track="Autodromo Nazionale Monza",
        car_model="Ferrari 296 GT3 (#27)"
    )

    saved_path = recorder.check_and_auto_save(snap)
    assert saved_path is not None
    assert saved_path.exists()
    assert recorder.is_session_saved is True

    # Validate JSON payload structure matches Analysis UI
    with open(saved_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "session" in data
    assert "kpis" in data
    assert "slowestLap" in data
    assert data["session"]["track"] == "AUTODROMO NAZIONALE MONZA"
    assert data["kpis"]["bestLap"] == "1:47.892"
    assert data["kpis"]["bestLapNumber"] == "LAP 24"
    assert data["kpis"]["startFinish"] == "P4 → P2"
    assert data["kpis"]["positionGain"] == "+2 GAIN"
    assert data["slowestLap"]["lapNumber"] == 26
    assert data["slowestLap"]["lapTime"] == "1:48.410"

    # Second check should return None (already auto-saved once)
    assert recorder.check_and_auto_save(snap) is None


def test_session_recorder_observe_snapshot_live_lifecycle(temp_session_dir):
    recorder = SessionRecorder(output_dir=temp_session_dir, record_mock=False)

    # 1. Mock snapshots never write real session history files
    mock_snap = TelemetrySnapshot(
        speed_kmh=225.0, completed_laps=2, total_laps=10, flag=5,
        track="monza", car_model="Ferrari 296 GT3", is_live=True, is_mock=True,
    )
    assert recorder.observe_snapshot(mock_snap) is None
    assert list(temp_session_dir.glob("*.json")) == []

    # 2. Live ACC Practice session on Spa-Francorchamps (no flag == 5 in Practice)
    t0 = 1000.0
    for i, norm in enumerate([0.05, 0.25, 0.50, 0.75, 0.95]):
        s = TelemetrySnapshot(
            speed_kmh=180.0 + i * 20.0,
            fuel_liters=50.0 - i * 0.4,
            fuel_per_lap=3.6,
            throttle_input=0.95,
            brake_input=0.0 if i != 2 else 0.7,
            completed_laps=0,
            total_laps=0,
            position=1,
            current_lap_time="0:45.000",
            last_lap_time="--:--.---",
            best_lap_time="--:--.---",
            car_model="BMW M4 GT3",
            track="Spa",
            track_id="spa",
            track_length_m=7004.0,
            normalized_car_position=norm,
            session_type_id=0,  # Practice
            is_live=True,
            is_in_pit=False,
            timestamp=t0 + i * 20.0,
        )
        assert recorder.observe_snapshot(s) is None

    # Cross finish line -> Lap 1 committed (2:18.450 = 138450ms)
    lap1_snap = TelemetrySnapshot(
        speed_kmh=262.0,
        fuel_liters=46.8,
        fuel_per_lap=3.6,
        throttle_input=1.0,
        brake_input=0.0,
        completed_laps=1,
        total_laps=0,
        position=1,
        current_lap_time="0:01.200",
        last_lap_time="2:18.450",
        best_lap_time="2:18.450",
        current_lap_ms=1200,
        last_lap_ms=138450,
        best_lap_ms=138450,
        car_model="BMW M4 GT3",
        track="Spa",
        track_id="spa",
        track_length_m=7004.0,
        normalized_car_position=0.02,
        session_type_id=0,
        is_live=True,
        is_in_pit=False,
        timestamp=t0 + 138.5,
    )
    saved_1 = recorder.observe_snapshot(lap1_snap)
    assert saved_1 is not None and saved_1.exists()
    files = list(temp_session_dir.glob("*.json"))
    assert len(files) == 1

    payload_1 = json.loads(saved_1.read_text(encoding="utf-8"))
    assert payload_1["session"]["type"] == "PRACTICE"
    assert payload_1["session"]["track"] == "SPA"
    assert payload_1["kpis"]["bestLap"] == "2:18.450"
    assert payload_1["kpis"]["avgLapPace"] == "2:18.450"
    assert payload_1["kpis"]["totalDistance"] == "7.0 km"
    assert payload_1["kpis"]["topSpeed"] == "262 km/h"
    assert len(payload_1["laps"]) == 1
    assert len(payload_1["telemetryTrace"]) >= 5

    # Cross finish line -> Lap 2 (2:17.900 = 137900ms) updates SAME JSON file
    for norm in (0.10, 0.35, 0.60, 0.85):
        recorder.observe_snapshot(TelemetrySnapshot(
            speed_kmh=210.0, throttle_input=0.8, brake_input=0.1,
            completed_laps=1, position=1, car_model="BMW M4 GT3",
            track="Spa", track_id="spa", track_length_m=7004.0,
            normalized_car_position=norm, session_type_id=0, is_live=True,
            last_lap_ms=138450, best_lap_ms=138450, timestamp=t0 + 150.0 + norm * 100.0,
        ))
    lap2_snap = TelemetrySnapshot(
        speed_kmh=268.0,
        fuel_liters=43.2,
        fuel_per_lap=3.6,
        completed_laps=2,
        position=1,
        last_lap_time="2:17.900",
        best_lap_time="2:17.900",
        last_lap_ms=137900,
        best_lap_ms=137900,
        car_model="BMW M4 GT3",
        track="Spa",
        track_id="spa",
        track_length_m=7004.0,
        normalized_car_position=0.01,
        session_type_id=0,
        is_live=True,
        timestamp=t0 + 276.4,
    )
    saved_2 = recorder.observe_snapshot(lap2_snap)
    assert saved_2 == saved_1
    assert len(list(temp_session_dir.glob("*.json"))) == 1
    payload_2 = json.loads(saved_2.read_text(encoding="utf-8"))
    assert payload_2["kpis"]["bestLap"] == "2:17.900"
    assert payload_2["kpis"]["avgLapPace"] == "2:18.175"
    assert payload_2["kpis"]["totalDistance"] == "14.0 km"
    assert payload_2["kpis"]["topSpeed"] == "268 km/h"
    assert len(payload_2["laps"]) == 2

    # Disconnecting/exiting to menu finalizes same session cleanly
    exit_snap = TelemetrySnapshot(is_live=False, track="Not Connected", car_model="Waiting for ACC...", timestamp=t0 + 280.0)
    final_path = recorder.observe_snapshot(exit_snap)
    assert final_path == saved_1
    assert recorder.is_session_saved is True
