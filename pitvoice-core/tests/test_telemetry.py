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
