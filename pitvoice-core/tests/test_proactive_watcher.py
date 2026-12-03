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


def _make_live_snap(**overrides):
    defaults = dict(
        is_live=True,
        acc_status=2,
        speed_kmh=210.0,
        is_in_pit=False,
        brake_input=0.0,
        throttle_input=1.0,
        steer_angle=0.0,
        lateral_g=0.1,
        longitudinal_g=0.1,
        tyres_psi=[27.0, 27.1, 26.9, 27.0],
        tyres_temp=[86.0, 88.0, 82.0, 83.0],
        fuel_liters=38.0,
        fuel_per_lap=2.8,
        laps_remaining=13.5,
        used_fuel=5.6,
        completed_laps=2,
        total_laps=15,
        position=4,
        active_cars=18,
        gap_ahead=1.4,
        gap_behind=2.2,
        last_lap_time="1:48.520",
        last_lap_ms=108520,
        best_lap_time="1:48.100",
        best_lap_ms=108100,
        road_temp=31.0,
        air_temp=24.0,
        track_grip_status=2,
        rain_intensity=0,
        session_time_left_s=1200.0,
        brake_temps=[420.0, 425.0, 360.0, 365.0],
        car_damage=[0.0, 0.0, 0.0, 0.0, 0.0],
    )
    defaults.update(overrides)
    return TelemetrySnapshot(**defaults)


def test_periodic_update_frequency_lap_and_time_presets():
    import random
    from src.config import RaceUpdatesConfig

    # Verify jitter bounds stay strictly inside +/- 10-20s for each frequency preset
    for freq, base_s in (("calm", 300.0), ("normal", 180.0), ("frequent", 90.0)):
        w = ProactiveWatcher(race_updates_config=RaceUpdatesConfig(enabled=True, frequency=freq), rng=random.Random(7))
        for _ in range(15):
            thr = w._compute_jittered_threshold(freq)
            assert (base_s - 20.0) <= thr <= (base_s + 20.0)

    # Lap trigger for "normal" (2 laps)
    watcher = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="normal"),
        rng=random.Random(1),
    )
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2), now=100.0) is None
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=3), now=150.0) is None
    alert = watcher.evaluate_periodic_update(_make_live_snap(completed_laps=4), now=200.0)
    assert alert is not None
    assert alert.event_type.startswith("periodic_")
    assert len(alert.message_text) > 10

    # Time trigger for "frequent" (90s +/- 20s) without lap change
    freq_watcher = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="frequent"),
        rng=random.Random(2),
    )
    assert freq_watcher.evaluate_periodic_update(_make_live_snap(completed_laps=1), now=10.0) is None
    # Before minimum possible jitter (90 - 20 = 70s) must not trigger
    assert freq_watcher.evaluate_periodic_update(_make_live_snap(completed_laps=1), now=75.0) is None
    # Past max jitter (10 + 110 = 120s) definitely triggers
    t_alert = freq_watcher.evaluate_periodic_update(_make_live_snap(completed_laps=1), now=125.0)
    assert t_alert is not None

    # Disabled toggle suppresses updates
    freq_watcher.race_updates_config.enabled = False
    assert freq_watcher.evaluate_periodic_update(_make_live_snap(completed_laps=5), now=500.0) is None


def test_periodic_update_ptt_cooldown_resets_timers():
    import random
    from src.config import RaceUpdatesConfig

    watcher = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="normal"),
        rng=random.Random(3),
    )
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2), now=100.0) is None
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=3), now=210.0) is None

    # Driver completed manual PTT on lap 3 at t=215 -> resets lap counter AND time clock
    watcher.notify_ptt_completed(now=215.0, completed_laps=3)

    # Lap 4 (+1 lap since PTT) and t=290 (+75s since PTT) must NOT fire yet
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=4), now=290.0) is None
    # Lap 5 (+2 laps since PTT) fires cleanly
    alert = watcher.evaluate_periodic_update(_make_live_snap(completed_laps=5), now=320.0)
    assert alert is not None


def test_periodic_update_safety_guard_deferral_and_45s_timeout():
    import random
    from src.config import RaceUpdatesConfig

    watcher = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="frequent"),
        rng=random.Random(4),
    )
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=1), now=100.0) is None

    # Lap triggers at t=150, but driver is steering mid-corner -> deferred
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2, steer_angle=0.22), now=150.0) is None
    # Heavy braking -> still deferred
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2, brake_input=0.35), now=160.0) is None
    # Spotter active -> still deferred
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2), now=170.0, is_spotter_active=True) is None
    # PTT active -> still deferred
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2), now=180.0, is_ptt_active=True) is None
    # Clean straightaway at t=185 (within 45s) -> deferred message finally speaks
    deferred_ok = watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2), now=185.0)
    assert deferred_ok is not None

    # Second case: trigger pending at t=300, remain mid-corner past 45s timeout -> silently dropped!
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=3, steer_angle=0.30), now=300.0) is None
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=3, steer_angle=0.30), now=346.5) is None
    # Straightaway at t=347.0 after expiry must NOT fire stale update
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=3), now=347.0) is None


def test_periodic_update_non_repeating_shuffle_bag_and_eligibility():
    import random
    from src.config import RaceUpdatesConfig

    watcher = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="normal"),
        rng=random.Random(11),
    )
    watcher.evaluate_periodic_update(_make_live_snap(completed_laps=2), now=10.0)

    seen_topics = []
    lap = 2
    t = 10.0
    for _ in range(7):
        lap += 2
        t += 40.0
        alert = watcher.evaluate_periodic_update(_make_live_snap(completed_laps=lap), now=t)
        assert alert is not None
        seen_topics.append(alert.event_type)

    # All 7 distinct topics appeared in one full cycle without duplicates
    assert len(set(seen_topics)) == 7
    # Pull an 8th topic -> must not immediately repeat the 7th topic
    lap += 2
    t += 40.0
    eighth = watcher.evaluate_periodic_update(_make_live_snap(completed_laps=lap), now=t)
    assert eighth is not None
    assert eighth.event_type != seen_topics[-1]

    # Solo practice (active_cars=1) with 0 completed laps skips gaps & pace
    solo = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="frequent"),
        rng=random.Random(12),
    )
    solo_snap = _make_live_snap(
        active_cars=1,
        position=1,
        completed_laps=0,
        last_lap_time="--:--.---",
        last_lap_ms=0,
        used_fuel=0.0,
    )
    assert solo.evaluate_periodic_update(solo_snap, now=0.0) is None
    for step in range(1, 12):
        res = solo.evaluate_periodic_update(solo_snap, now=float(step * 120))
        if res is not None:
            assert res.event_type not in ("periodic_gaps", "periodic_pace", "periodic_fuel")


def test_periodic_update_bilingual_templates_en_and_id():
    import random
    from src.config import RaceUpdatesConfig
    from src.proactive_watcher import PERIODIC_TOPIC_POOL

    watcher = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="normal"),
        rng=random.Random(5),
    )
    snap = _make_live_snap(car_damage=[0.0, 2.5, 0.0, 0.0, 0.0])
    for topic in PERIODIC_TOPIC_POOL:
        for lang in ("en", "id"):
            msg = watcher._format_periodic_message(topic, snap, language=lang)
            assert isinstance(msg, str) and len(msg.strip()) > 8
            assert "{" not in msg and "}" not in msg
            assert len(msg.split()) <= 24


def test_periodic_update_relaxed_guard_degrees_pit_pause_and_logs(caplog):
    import logging
    import random
    from src.config import RaceUpdatesConfig

    caplog.set_level(logging.INFO, logger="raceeng.proactive")
    watcher = ProactiveWatcher(
        race_updates_config=RaceUpdatesConfig(enabled=True, frequency="frequent"),
        rng=random.Random(19),
    )

    # Joining mid-session at lap 6 initializes baseline lap to 6
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=6, acc_status="AC_LIVE"), now=10.0) is None
    assert any("[PROACTIVE] Tick active" in r.message for r in caplog.records)

    # Accumulate 50s of active driving
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=6), now=60.0) is None
    # Sit in pitlane for 200s -> must pause active timer rather than firing immediately at pit exit
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=6, is_in_pit=True, speed_kmh=0.0), now=260.0) is None
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=6, is_in_pit=False, speed_kmh=140.0), now=261.0) is None

    # Advance another lap -> Update DUE, test steering/brake deferral (both normalized & degrees)
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=7, steer_angle=0.25), now=262.0) is None
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=7, steer_angle=120.0), now=263.0) is None
    assert watcher.evaluate_periodic_update(_make_live_snap(completed_laps=7, brake_input=0.21), now=264.0) is None

    # Mild turn steer=0.20 (<0.22) and light trail brake=0.18 (<0.20) are allowed cleanly!
    alert = watcher.evaluate_periodic_update(
        _make_live_snap(completed_laps=7, steer_angle=0.20, brake_input=0.18, acc_status="AC_LIVE"),
        now=265.0,
    )
    assert alert is not None
    messages = [r.message for r in caplog.records]
    assert any("[PROACTIVE] Update DUE" in m for m in messages)
    assert any("[PROACTIVE] Deferred by safety guard" in m for m in messages)
    assert any("[PROACTIVE] Speaking update" in m for m in messages)
