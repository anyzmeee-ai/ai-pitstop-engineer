import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.telemetry import (
    TelemetrySnapshot,
    BaseTelemetryProvider,
    MockTelemetryProvider,
    LiveSharedMemoryProvider,
    create_telemetry_provider
)
from src.config import AppConfig, TelemetryConfig

def test_mock_telemetry_snapshot():
    provider = MockTelemetryProvider()
    assert provider.is_connected() is True
    snap = provider.get_snapshot()
    assert isinstance(snap, TelemetrySnapshot)
    assert len(snap.tyres_psi) == 4
    # Check that pressures are in realistic GT3 range (25-30 PSI)
    assert 25.0 <= snap.tyres_psi[0] <= 30.0
    assert snap.fuel_liters > 0.0
    assert snap.fuel_per_lap > 0.0
    assert snap.laps_remaining > 0.0
    assert isinstance(snap.is_high_load, bool)
    assert isinstance(snap.is_safe, bool)

def test_telemetry_fuel_calculation():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    expected_laps = snap.fuel_liters / max(0.1, snap.fuel_per_lap)
    assert pytest.approx(snap.laps_remaining, 0.1) == expected_laps

def test_driver_load_invariants():
    # High brake input triggers high load
    snap_heavy_brake = TelemetrySnapshot(
        speed_kmh=180.0, gear=4, rpm=6500, fuel_liters=25.0, fuel_per_lap=3.2,
        laps_remaining=7.8, tyres_psi=[27.1]*4, tyres_temp=[85.0]*4,
        brake_temps=[500.0]*4, brake_input=0.85, lateral_g=0.2, longitudinal_g=-1.5,
        flag=0, completed_laps=12, total_laps=25, position=3, last_lap_time="1:48.24",
        best_lap_time="1:47.90", car_model="Ferrari 296 GT3", track="monza",
        is_live=True, is_in_pit=False
    )
    assert snap_heavy_brake.is_high_load is True
    assert snap_heavy_brake.is_safe is False

    # Low load on straightaway triggers safe state
    snap_straight = TelemetrySnapshot(
        speed_kmh=240.0, gear=6, rpm=7200, fuel_liters=25.0, fuel_per_lap=3.2,
        laps_remaining=7.8, tyres_psi=[27.1]*4, tyres_temp=[85.0]*4,
        brake_temps=[500.0]*4, brake_input=0.0, lateral_g=0.1, longitudinal_g=0.4,
        flag=0, completed_laps=12, total_laps=25, position=3, last_lap_time="1:48.24",
        best_lap_time="1:47.90", car_model="Ferrari 296 GT3", track="monza",
        is_live=True, is_in_pit=False
    )
    assert snap_straight.is_high_load is False
    assert snap_straight.is_safe is True

def test_live_provider_disconnected_when_no_acc(monkeypatch):
    # Test disconnected behavior with non-existent tag
    monkeypatch.setattr(LiveSharedMemoryProvider, "PHYSICS_TAG", "Local\\non_existent_acc_tag")
    provider = LiveSharedMemoryProvider()
    assert provider.is_connected() is False
    snap = provider.get_snapshot()
    assert isinstance(snap, TelemetrySnapshot)
    assert snap.is_live is False

def test_create_telemetry_provider_factory():
    cfg_mock = AppConfig(telemetry=TelemetryConfig(mock_telemetry_enabled=True))
    provider_mock = create_telemetry_provider(cfg_mock)
    assert isinstance(provider_mock, MockTelemetryProvider)

    cfg_live = AppConfig(telemetry=TelemetryConfig(mock_telemetry_enabled=False))
    provider_live = create_telemetry_provider(cfg_live)
    assert isinstance(provider_live, LiveSharedMemoryProvider)

def test_telemetry_gear_string_formatting():
    assert TelemetrySnapshot(gear=-1).gear_str == "R"
    assert TelemetrySnapshot(gear=0).gear_str == "N"
    assert TelemetrySnapshot(gear=1).gear_str == "1"
    assert TelemetrySnapshot(gear=6).gear_str == "6"


def test_mock_telemetry_cars_and_track_id():
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    assert snap.track_id == "monza"
    assert len(snap.cars) >= 2
    players = [c for c in snap.cars if c["is_player"]]
    assert len(players) == 1
    assert players[0]["normalized_pos"] == snap.normalized_car_position
    assert isinstance(players[0]["x"], float)
    assert isinstance(players[0]["z"], float)


def test_live_shared_memory_car_coordinates_xz_extraction(monkeypatch):
    from src.telemetry import SPageFilePhysics, SPageFileGraphic, SPageFileStatic

    provider = LiveSharedMemoryProvider.__new__(LiveSharedMemoryProvider)
    provider._active_prefix = "Local\\"

    phys = SPageFilePhysics()
    phys.speedKmh = 210.0
    phys.gear = 5
    phys.rpm = 6500
    phys.fuel = 40.0

    graph = SPageFileGraphic()
    graph.status = 2
    graph.activeCars = 2
    graph.playerCarID = 27
    graph.carID[0] = 51
    graph.carCoordinates[0][0] = 100.5   # X
    graph.carCoordinates[0][1] = 999.0   # Y elevation (must be ignored)
    graph.carCoordinates[0][2] = -250.25 # Z
    graph.carID[1] = 27
    graph.carCoordinates[1][0] = 85.2    # X
    graph.carCoordinates[1][1] = 888.0   # Y elevation (must be ignored)
    graph.carCoordinates[1][2] = -210.75 # Z
    graph.normalizedCarPosition = 0.4321
    graph.position = 2
    graph.isInPitLane = 1

    stat = SPageFileStatic()
    stat.carModel = "Ferrari 296 GT3"
    stat.track = "Spa_Francorchamps"

    provider._mm_physics = bytearray(phys)
    provider._mm_graphics = bytearray(graph)
    provider._mm_static = bytearray(stat)
    monkeypatch.setattr(provider, "_try_connect", lambda: True)
    provider._udp_client = None

    snap = provider.get_snapshot()
    assert snap.track_id == "spa_francorchamps"
    assert len(snap.cars) == 2

    opp = snap.cars[0]
    assert opp["car_id"] == 51
    assert opp["is_player"] is False
    assert opp["is_in_pit"] is False
    assert opp["x"] == 100.5
    assert opp["z"] == -250.25
    assert "y" not in opp

    player = snap.cars[1]
    assert player["car_id"] == 27
    assert player["is_player"] is True
    assert player["is_in_pit"] is True
    assert player["x"] == 85.2
    assert player["z"] == -210.75
    assert player["normalized_pos"] == pytest.approx(0.4321, abs=1e-4)


def test_acc_udp_broadcast_packet_parsing():
    import struct
    from src.telemetry import ACCUdpBroadcastClient

    client = ACCUdpBroadcastClient(auto_bind=False)

    # 1. Synthetic ENTRY_LIST_CAR (type 6): carIndex=12, modelType=1, team="AF Corse", raceNumber=46
    team_bytes = b"AF Corse"
    pkt_entry = (
        struct.pack("<BHBH", 6, 12, 1, len(team_bytes))
        + team_bytes
        + struct.pack("<i", 46)
    )
    client.parse_packet(pkt_entry)

    # 2. Synthetic REALTIME_CAR_UPDATE (type 3): carIndex=12, carLocation=2 (Pitlane, offset 19), position=2 (offset 22), laps=5 (offset 32)
    buf = bytearray(36)
    buf[0] = 3
    struct.pack_into("<H", buf, 1, 12)   # carIndex = 12
    struct.pack_into("<B", buf, 19, 2)   # carLocation = 2 (Pitlane)
    struct.pack_into("<H", buf, 22, 2)   # position = 2
    struct.pack_into("<f", buf, 28, 0.425)  # splinePosition = 0.425
    struct.pack_into("<H", buf, 32, 5)   # laps = 5
    client.parse_packet(bytes(buf))

    info = client.get_car_enrichment(12)
    assert info["race_number"] == 46
    assert info["position"] == 2
    assert info["laps"] == 5
    assert info["car_location"] == 2
    assert info["spline_pos"] == pytest.approx(0.425, abs=0.001)

    # Update carLocation to Track (1)
    struct.pack_into("<B", buf, 19, 1)
    client.parse_packet(bytes(buf))
    assert client.get_car_enrichment(12)["car_location"] == 1

    # Ensure poll() without UDP server never blocks or raises
    client.poll()
    client.close()


def test_acc_lap_time_validation_and_sentinel_rejection(monkeypatch):
    from src.telemetry import (
        SPageFilePhysics,
        SPageFileGraphic,
        SPageFileStatic,
        format_lap_time_ms,
        format_acc_lap_time,
    )

    assert format_lap_time_ms(108245) == "1:48.245"
    assert format_lap_time_ms(0) is None
    assert format_lap_time_ms(-1) is None
    assert format_lap_time_ms(2147483647) is None
    assert format_lap_time_ms(3_600_000) is None

    # Sentinel string placeholders & invalid out-of-range strings must return --:--.---
    assert format_acc_lap_time(2147483647, "35791:23.647", is_completed_lap=True, is_live=True) == "--:--.---"
    assert format_acc_lap_time(0, "59:59:999", is_completed_lap=True, is_live=True) == "--:--.---"
    assert format_acc_lap_time(0, "-:--.---", is_completed_lap=True, is_live=True) == "--:--.---"
    assert format_acc_lap_time(0, "0:00:000", is_completed_lap=True, is_live=True) == "--:--.---"
    assert format_acc_lap_time(108245, "1:48:245", is_completed_lap=True, is_live=True) == "1:48.245"
    assert format_acc_lap_time(0, "1:48:245", is_completed_lap=True, is_live=True) == "1:48.245"
    assert format_acc_lap_time(0, "", is_completed_lap=False, is_live=True) == "0:00.000"
    assert format_acc_lap_time(12450, "", is_completed_lap=False, is_live=False) == "--:--.---"

    # End-to-end LiveSharedMemoryProvider snapshot sanitization & struct alignment
    provider = LiveSharedMemoryProvider.__new__(LiveSharedMemoryProvider)
    provider._active_prefix = "Local\\"

    phys = SPageFilePhysics()
    phys.speedKmh = 205.0
    phys.gear = 5
    phys.rpm = 6800
    phys.fuel = 42.0
    phys.gas = 0.85

    graph = SPageFileGraphic()
    graph.status = 2
    graph.session = 0
    graph.iCurrentTime = 18345
    graph.currentTime = "0:18:345"
    graph.iLastTime = 2147483647
    graph.lastTime = "59:59:999"
    graph.iBestTime = -1
    graph.bestTime = "-:--.---"
    graph.gapAhead = 1420
    graph.gapBehind = 2890
    graph.isValidLap = 1

    stat = SPageFileStatic()
    stat.carModel = "Porsche 992 GT3 R"
    stat.track = "Spa"
    stat.trackSPlineLength = 7004.0

    provider._mm_physics = bytearray(phys)
    provider._mm_graphics = bytearray(graph)
    provider._mm_static = bytearray(stat)
    monkeypatch.setattr(provider, "_try_connect", lambda: True)
    provider._udp_client = None

    snap = provider.get_snapshot()
    assert snap.current_lap_time == "0:18.345"
    assert snap.last_lap_time == "--:--.---"
    assert snap.best_lap_time == "--:--.---"
    assert snap.gap_ahead == 1.42
    assert snap.gap_behind == 2.89
    assert snap.track_length_m == 7004.0
    assert snap.is_valid_lap is True
