import pytest
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.proactive_watcher import (
    RadioState,
    RadioCoordinator,
    DriverSafetyGuard,
    ProactiveWatcher,
    ProactiveAlert
)
from src.telemetry import TelemetrySnapshot
from src.config import SafetyGuardConfig, ProactiveWatcherConfig

def test_driver_safety_guard_high_load():
    cfg = SafetyGuardConfig(brake_threshold=0.40, lateral_g_threshold=1.20, stability_duration_ms=200)
    guard = DriverSafetyGuard(cfg)
    
    snap_braking = TelemetrySnapshot(
        speed_kmh=180.0, gear=4, fuel_liters=20.0, fuel_per_lap=3.0,
        laps_remaining=6.6, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.85, lateral_g=0.2, longitudinal_g=-1.5,
        flag=0, completed_laps=10, position=3
    )
    assert guard.is_safe(snap_braking) is False

def test_driver_safety_guard_stability_timing():
    cfg = SafetyGuardConfig(brake_threshold=0.40, lateral_g_threshold=1.20, stability_duration_ms=100)
    guard = DriverSafetyGuard(cfg)
    
    snap_stable = TelemetrySnapshot(
        speed_kmh=200.0, gear=5, fuel_liters=20.0, fuel_per_lap=3.0,
        laps_remaining=6.6, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.0, lateral_g=0.1, longitudinal_g=0.5,
        flag=0, completed_laps=10, position=3
    )
    # First check: initializes stable timer
    guard.is_safe(snap_stable)
    time.sleep(0.12)
    # After 120ms stable (>100ms threshold): should be safe
    assert guard.is_safe(snap_stable) is True

def test_proactive_watcher_edge_triggered_flag():
    cfg = ProactiveWatcherConfig()
    watcher = ProactiveWatcher(cfg)
    
    snap_green = TelemetrySnapshot(
        speed_kmh=200.0, gear=5, fuel_liters=20.0, fuel_per_lap=3.0,
        laps_remaining=6.6, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.0, lateral_g=0.1, longitudinal_g=0.5,
        flag=0, completed_laps=10, position=3, is_live=True
    )
    snap_yellow = TelemetrySnapshot(
        speed_kmh=200.0, gear=5, fuel_liters=20.0, fuel_per_lap=3.0,
        laps_remaining=6.6, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.0, lateral_g=0.1, longitudinal_g=0.5,
        flag=2, completed_laps=10, position=3, is_live=True
    )
    
    # First transition to yellow flag -> generates alert!
    alert1 = watcher.evaluate_telemetry(snap_yellow, language="en")
    assert alert1 is not None
    assert "yellow" in alert1.message_text.lower()
    
    # Next poll while still in yellow flag -> suppressed (edge-triggered, no spam!)
    alert2 = watcher.evaluate_telemetry(snap_yellow, language="en")
    assert alert2 is None
    
    # Reset back to green
    watcher.evaluate_telemetry(snap_green, language="en")
    # Transition to yellow again -> generates alert again!
    alert3 = watcher.evaluate_telemetry(snap_yellow, language="en")
    assert alert3 is not None

def test_proactive_watcher_critical_fuel_alert():
    cfg = ProactiveWatcherConfig(critical_fuel_laps=1.5, low_fuel_warning_laps=3.0)
    watcher = ProactiveWatcher(cfg)
    
    snap_crit_fuel = TelemetrySnapshot(
        speed_kmh=200.0, gear=5, fuel_liters=4.2, fuel_per_lap=3.0,
        laps_remaining=1.4, tyres_psi=[27.0]*4, tyres_temp=[85.0]*4,
        brake_temps=[450.0]*4, brake_input=0.0, lateral_g=0.1, longitudinal_g=0.5,
        flag=0, completed_laps=10, position=3, is_in_pit=False, is_live=True
    )
    alert = watcher.evaluate_telemetry(snap_crit_fuel, language="en")
    assert alert is not None
    assert "critical" in alert.message_text.lower() or "box" in alert.message_text.lower()

def test_radio_coordinator_preemption():
    coord = RadioCoordinator()
    assert coord.state == RadioState.IDLE
    assert coord.is_idle is True
    
    # Start an alert
    coord.transition_to(RadioState.ALERT_SPEAKING)
    assert coord.state == RadioState.ALERT_SPEAKING
    assert coord.is_idle is False
    
    # Driver hits PTT -> immediate preemption!
    coord.preempt_to_listening()
    assert coord.state == RadioState.LISTENING
    assert coord.is_idle is False
    
    # Release PTT -> Thinking -> Speaking -> Idle
    coord.transition_to(RadioState.THINKING)
    assert coord.state == RadioState.THINKING
    coord.transition_to(RadioState.SPEAKING)
    assert coord.state == RadioState.SPEAKING
    coord.transition_to(RadioState.IDLE)
    assert coord.state == RadioState.IDLE
    assert coord.is_idle is True
