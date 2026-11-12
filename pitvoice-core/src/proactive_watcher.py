"""
Autonomous Proactive Event Watcher & Driver Safety Guard.
Edge-triggered racing alarms with G-load suppression and RadioCoordinator arbitration.
"""

from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Optional
from src.config import SafetyGuardConfig, ProactiveWatcherConfig
from src.telemetry import TelemetrySnapshot


class RadioState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    ALERT_SPEAKING = "ALERT_SPEAKING"


# ==============================================================================
# RADIO CHANNEL COORDINATOR (ARBITRATION & PREEMPTION)
# ==============================================================================

class RadioCoordinator:
    """
    Central thread-safe arbiter managing radio state, driver priority,
    barge-in preemption, and audio ducking hold.
    """
    def __init__(self):
        self._state = RadioState.IDLE
        self._lock = threading.Lock()

    @property
    def state(self) -> RadioState:
        with self._lock:
            return self._state

    @property
    def is_idle(self) -> bool:
        with self._lock:
            return self._state == RadioState.IDLE

    def transition_to(self, new_state: RadioState):
        with self._lock:
            self._state = new_state

    def preempt_to_listening(self):
        """
        Instant driver barge-in: immediately overrides any active alert or speech.
        """
        with self._lock:
            self._state = RadioState.LISTENING


# ==============================================================================
# DRIVER SAFETY GUARD (ANTI-DISTRACTION G-LOAD EVALUATOR)
# ==============================================================================

class DriverSafetyGuard:
    """
    Suppresses proactive alerts during heavy braking or mid-corner lateral loads.
    Releases queued alerts only after stability is sustained on a straightaway.
    """
    def __init__(self, config: SafetyGuardConfig):
        self.config = config
        self._stable_since: Optional[float] = None
        self._lock = threading.Lock()

    def is_safe(self, snap: TelemetrySnapshot) -> bool:
        """
        Returns True if the vehicle is in a stable, straight-line state
        for at least stability_duration_ms.
        """
        if not self.config.enabled:
            return True

        with self._lock:
            # Check high-load criteria
            is_braking = snap.brake_input >= self.config.brake_threshold
            is_turning = abs(snap.lateral_g) >= self.config.lateral_g_threshold

            if is_braking or is_turning:
                self._stable_since = None
                return False

            now = time.time()
            if self._stable_since is None:
                self._stable_since = now
                return False

            elapsed_ms = (now - self._stable_since) * 1000.0
            return elapsed_ms >= self.config.stability_duration_ms


# ==============================================================================
# AUTONOMOUS PROACTIVE EVENT WATCHER
# ==============================================================================

@dataclass
class ProactiveAlert:
    priority: int  # 1 = Critical, 2 = Warning, 3 = Strategy / Info
    event_type: str
    message_text: str
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


class ProactiveWatcher:
    """
    Statefully monitors live telemetry and generates edge-triggered alerts
    (Yellow Flag, Low Fuel, Tyre Overheating, Pit Window Opening).
    """
    def __init__(self, config: Optional[ProactiveWatcherConfig] = None):
        self.config = config or ProactiveWatcherConfig()
        self._prev_flag = 0
        self._fuel_alert_triggered = False
        self._crit_fuel_triggered = False
        self._last_routine_alert_time = 0.0
        self._prev_pit_window_status = "CLOSED"
        self._lock = threading.Lock()

    def evaluate_telemetry(self, snap: TelemetrySnapshot, language: str = "en") -> Optional[ProactiveAlert]:
        """
        Evaluates telemetry state transitions.
        Returns ProactiveAlert on rising edge, or None if conditions unchanged.
        """
        if not self.config.enabled or not snap.is_live:
            return None

        with self._lock:
            now = time.time()

            # 1. Yellow Flag Alert (Critical, Priority 1, Edge-Triggered)
            # ACC flag: 2 = Yellow Flag
            if self.config.yellow_flag_alerts_enabled:
                if snap.flag == 2 and self._prev_flag != 2:
                    self._prev_flag = snap.flag
                    msg = "Yellow flag, yellow flag ahead. Watch for incidents." if language == "en" else "Bendera kuning di depan. Waspada insiden."
                    return ProactiveAlert(priority=1, event_type="yellow_flag", message_text=msg)
                elif snap.flag != 2 and self._prev_flag == 2:
                    self._prev_flag = snap.flag  # Re-arm on green
                else:
                    self._prev_flag = snap.flag

            # If in pit lane, reset pit-related triggers and return
            if snap.is_in_pit:
                self._fuel_alert_triggered = False
                self._crit_fuel_triggered = False
                return None

            # 2. Critical Fuel Alert (< 1.5 laps, Priority 1)
            if snap.laps_remaining <= self.config.critical_fuel_laps:
                if not self._crit_fuel_triggered:
                    self._crit_fuel_triggered = True
                    msg = "Box this lap, box this lap. Fuel is critical." if language == "en" else "Masuk pit lap ini. Bensin kritis."
                    return ProactiveAlert(priority=1, event_type="critical_fuel", message_text=msg)

            # 3. Routine Low Fuel Warning (< 3.0 laps, Priority 2)
            elif snap.laps_remaining <= self.config.low_fuel_warning_laps:
                if not self._fuel_alert_triggered and (now - self._last_routine_alert_time) > self.config.routine_alert_cooldown_s:
                    self._fuel_alert_triggered = True
                    self._last_routine_alert_time = now
                    msg = f"Fuel notice: roughly {snap.laps_remaining:.0f} laps of fuel remaining." if language == "en" else f"Peringatan bensin: tersisa sekitar {snap.laps_remaining:.0f} lap lagi."
                    return ProactiveAlert(priority=2, event_type="low_fuel", message_text=msg)

            # 4. Pit Window Status Transitions
            if self.config.pit_window_alerts_enabled and snap.pit_window_status:
                if snap.pit_window_status == "OPEN" and self._prev_pit_window_status != "OPEN":
                    self._prev_pit_window_status = "OPEN"
                    msg = "Pit window is open. Plan your stop." if language == "en" else "Jendela pit sudah terbuka. Rencanakan pit stop."
                    return ProactiveAlert(priority=3, event_type="pit_window_open", message_text=msg)
                elif snap.pit_window_status != self._prev_pit_window_status:
                    self._prev_pit_window_status = snap.pit_window_status

            return None
