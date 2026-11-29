"""
Unit tests for PitVoice Pro Web Server & Telemetry WebSocket.
"""
import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

# Ensure pitvoice-core root is in sys.path
_CORE_DIR = Path(__file__).resolve().parent.parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from src.server import app, telemetry_hub
from src.telemetry import MockTelemetryProvider, TelemetrySnapshot


@pytest.fixture
def client():
    # Use mock provider for testing
    telemetry_hub.set_provider(MockTelemetryProvider())
    with TestClient(app) as test_client:
        yield test_client


def test_status_endpoint(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "provider" in data
    assert "car_model" in data
    assert "track" in data
    assert data["status"] in ["live", "standby", "mock"]


def test_root_serves_preview_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "PitVoice" in response.text or "ACC" in response.text or "RaceEng" in response.text


def test_telemetry_websocket(client):
    with client.websocket_connect("/ws/telemetry") as websocket:
        data = websocket.receive_json()
        assert "speed_kmh" in data
        assert "gear_str" in data
        assert "rpm" in data
        assert "fuel_liters" in data
        assert "tyres_psi" in data
        assert len(data["tyres_psi"]) == 4
        assert "is_live" in data
        assert "circuit_trace" in data
        assert "track_id" in data
        assert "cars" in data
        assert "track_outline" in data
        assert "track_outline_saved" in data
        assert "is_track_mapped" in data


def test_track_spline_recorder_samples_and_saves_on_lap_complete(tmp_path):
    from src.server import TrackSplineRecorder

    rec = TrackSplineRecorder(tracks_dir=tmp_path, sample_distance_m=5.0)

    def make_snap(x, z, laps=0, track_id="test_circuit"):
        return TelemetrySnapshot(
            is_live=True,
            track=track_id,
            track_id=track_id,
            completed_laps=laps,
            cars=[{"car_id": 1, "is_player": True, "x": x, "z": z, "normalized_pos": 0.1}],
        )

    # Initial point recorded
    rec.update(make_snap(0.0, 0.0, laps=0))
    # Point within 5m ignored
    rec.update(make_snap(3.0, 2.0, laps=0))
    assert len(rec.get_outline_payload("test_circuit")["track_outline_live"]) == 1

    # Distinct points > 5m apart recorded
    rec.update(make_snap(10.0, 0.0, laps=0))
    rec.update(make_snap(10.0, 12.0, laps=0))
    rec.update(make_snap(0.0, 12.0, laps=0))
    info = rec.get_outline_payload("test_circuit")
    assert len(info["track_outline_live"]) == 4
    assert info["track_outline_saved"] is False
    assert not (tmp_path / "test_circuit.json").exists()

    # Complete lap -> saves closed loop JSON to tracks/test_circuit.json
    rec.update(make_snap(0.5, 0.5, laps=1))
    saved_file = tmp_path / "test_circuit.json"
    assert saved_file.exists()

    info_after = rec.get_outline_payload("test_circuit")
    assert info_after["track_outline_saved"] is True
    assert len(info_after["track_outline"]) >= 4


def test_tracks_api_endpoints(client, tmp_path):
    orig_rec = telemetry_hub.track_recorder
    from src.server import TrackSplineRecorder
    telemetry_hub.track_recorder = TrackSplineRecorder(tracks_dir=tmp_path)
    try:
        res_list = client.get("/api/tracks")
        assert res_list.status_code == 200
        assert "tracks" in res_list.json()

        res_track = client.get("/api/tracks/monza")
        assert res_track.status_code == 200
        body = res_track.json()
        assert body["track_id"] == "monza"
        assert "track_outline" in body
        assert "cars" in body
    finally:
        telemetry_hub.track_recorder = orig_rec


def test_spline_leaderboard_tracker_ranking_and_lap_wrap():
    from src.server import SplineLeaderboardTracker

    tracker = SplineLeaderboardTracker()
    # Closed 100x100 square loop starting at (0, 0)
    square = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [0.0, 0.0]]

    # Tick 1: car 10 at ~0.95 (approaching S/F), player car 20 at ~0.50, car 30 at ~0.20
    cars_t1 = [
        {"car_id": 10, "is_player": False, "x": 0.0, "z": 20.0, "race_number": 46},
        {"car_id": 20, "is_player": True, "x": 100.0, "z": 100.0, "race_number": 27},
        {"car_id": 30, "is_player": False, "x": 80.0, "z": 0.0},
    ]
    res1 = tracker.enrich_cars("test_sq", square, cars_t1, player_completed_laps=2, use_spline_ranking=True)
    by_id1 = {c["car_id"]: c for c in res1}
    assert by_id1[10]["position"] == 1
    assert by_id1[10]["race_number"] == 46
    assert by_id1[20]["position"] == 2
    assert by_id1[30]["position"] == 3

    # Tick 2: car 10 wraps S/F from 0.95 -> 0.05 (completed_laps increments 2 -> 3), staying P1!
    cars_t2 = [
        {"car_id": 10, "is_player": False, "x": 20.0, "z": 0.0, "race_number": 46},
        {"car_id": 20, "is_player": True, "x": 90.0, "z": 100.0, "race_number": 27},
        {"car_id": 30, "is_player": False, "x": 100.0, "z": 20.0},
    ]
    res2 = tracker.enrich_cars("test_sq", square, cars_t2, player_completed_laps=2, use_spline_ranking=True)
    by_id2 = {c["car_id"]: c for c in res2}
    assert tracker.completed_laps[10] == 3
    assert tracker.completed_laps[20] == 2
    assert by_id2[10]["position"] == 1
    assert by_id2[20]["position"] == 2
    assert by_id2[30]["position"] == 3


def test_websocket_cars_include_position_and_race_number(client):
    with client.websocket_connect("/ws/telemetry") as websocket:
        data = websocket.receive_json()
        assert len(data["cars"]) >= 1
        for car in data["cars"]:
            assert "position" in car
            assert "race_number" in car
            assert "is_in_pit" in car


def test_spline_pitlane_spatial_and_speed_heuristic():
    from src.server import SplineLeaderboardTracker

    tracker = SplineLeaderboardTracker()
    square = [[0.0, 0.0], [500.0, 0.0], [500.0, 500.0], [0.0, 500.0], [0.0, 0.0]]

    # Sample 1 at t=10.0
    cars_t1 = [
        {"car_id": 10, "is_player": False, "is_in_pit": False, "x": 100.0, "z": 20.0},   # In pitlane band (z=20m)
        {"car_id": 11, "is_player": False, "is_in_pit": False, "x": 100.0, "z": 20.0},   # Fast car at z=20m (not pitting)
        {"car_id": 12, "is_player": False, "is_in_pit": False, "x": 100.0, "z": 2.0},    # Slow on-track car (lateral dist 2m)
        {"car_id": 13, "is_player": False, "is_in_pit": True, "pit_source": "udp", "x": 100.0, "z": 0.0},  # UDP override
    ]
    tracker.enrich_cars("test_pit", square, cars_t1, use_spline_ranking=True, flag=7, snapshot_ts=10.0)

    # Sample 2 at t=11.0 (dt=1.0s):
    # - car 10 moves 10m -> 36.0 km/h <= 54.0 and lateral dist = 20m -> is_in_pit True!
    # - car 11 moves 30m -> 108.0 km/h > 54.0 -> is_in_pit False!
    # - car 12 moves 10m -> 36.0 km/h, lateral dist 2m < 10m -> is_in_pit False!
    # - car 13 UDP is_in_pit=True stays True!
    cars_t2 = [
        {"car_id": 10, "is_player": False, "is_in_pit": False, "x": 110.0, "z": 20.0},
        {"car_id": 11, "is_player": False, "is_in_pit": False, "x": 130.0, "z": 20.0},
        {"car_id": 12, "is_player": False, "is_in_pit": False, "x": 110.0, "z": 2.0},
        {"car_id": 13, "is_player": False, "is_in_pit": True, "pit_source": "udp", "x": 115.0, "z": 0.0},
    ]
    res2 = {
        c["car_id"]: c
        for c in tracker.enrich_cars("test_pit", square, cars_t2, use_spline_ranking=True, flag=7, snapshot_ts=11.0)
    }
    assert res2[10]["is_in_pit"] is True
    assert res2[10]["pit_source"] == "spatial_heuristic"
    assert res2[11]["is_in_pit"] is False
    assert res2[12]["is_in_pit"] is False
    assert res2[13]["is_in_pit"] is True

    # Under yellow flag (flag=2), fallback heuristic must not trigger even for slow car in lateral band
    cars_t3 = [
        {"car_id": 10, "is_player": False, "is_in_pit": False, "x": 120.0, "z": 20.0},
        {"car_id": 13, "is_player": False, "is_in_pit": True, "pit_source": "udp", "x": 120.0, "z": 0.0},
    ]
    res3 = {
        c["car_id"]: c
        for c in tracker.enrich_cars("test_pit", square, cars_t3, use_spline_ranking=True, flag=2, snapshot_ts=12.0)
    }
    assert res3[10]["is_in_pit"] is False
    assert res3[13]["is_in_pit"] is True


def test_track_spline_recorder_prebundled_cache_and_25m_closure(tmp_path):
    import json
    from src.server import TrackSplineRecorder

    # 1. Pre-bundled tracks/{track_id}.json loads immediately with is_track_mapped=True
    (tmp_path / "monza.json").write_text(
        json.dumps({"track_id": "monza", "points": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 0.0]]}),
        encoding="utf-8",
    )
    rec = TrackSplineRecorder(tracks_dir=tmp_path)
    assert rec.sample_distance_m == 4.0
    payload_cached = rec.get_outline_payload("Monza")
    assert payload_cached["is_track_mapped"] is True
    assert len(payload_cached["track_outline"]) == 4

    # 2. Unmapped track samples every 4.0m and requires start/end closure within 25m on lap completion
    def make_snap(x, z, laps=0):
        return TelemetrySnapshot(
            is_live=True,
            track="new_circuit",
            track_id="new_circuit",
            completed_laps=laps,
            cars=[{"car_id": 1, "is_player": True, "x": x, "z": z}],
        )

    assert rec.get_outline_payload("new_circuit")["is_track_mapped"] is False

    # Outlap starting in pit box 100m away from S/F -> crossing S/F (laps 0->1) must NOT save bogus unclosed loop
    rec.update(make_snap(0.0, 100.0, laps=0))
    rec.update(make_snap(50.0, 100.0, laps=0))
    rec.update(make_snap(100.0, 100.0, laps=0))
    rec.update(make_snap(100.0, 0.0, laps=1))  # 141m away from (0,100) -> > 25m
    assert rec.get_outline_payload("new_circuit")["is_track_mapped"] is False
    assert not (tmp_path / "new_circuit.json").exists()

    # Valid closed lap from (100, 0) around a circuit and back within 25m -> saves & switches is_track_mapped=True
    rec.update(make_snap(200.0, 0.0, laps=1))
    rec.update(make_snap(200.0, 80.0, laps=1))
    rec.update(make_snap(150.0, 80.0, laps=1))
    rec.update(make_snap(100.0, 80.0, laps=1))
    rec.update(make_snap(105.0, 5.0, laps=2))  # ~7m from (100, 0) <= 25m!

    assert (tmp_path / "new_circuit.json").exists()
    payload_done = rec.get_outline_payload("new_circuit")
    assert payload_done["is_track_mapped"] is True
    assert payload_done["track_outline"][0] == payload_done["track_outline"][-1]
