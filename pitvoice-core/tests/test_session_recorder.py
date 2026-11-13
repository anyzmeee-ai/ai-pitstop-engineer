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
