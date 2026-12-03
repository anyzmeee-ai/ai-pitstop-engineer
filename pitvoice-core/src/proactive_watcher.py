"""
Autonomous Proactive Event Watcher & Driver Safety Guard.
Edge-triggered racing alarms with G-load suppression and RadioCoordinator arbitration.
"""

from dataclasses import dataclass
from enum import Enum
import logging
import random
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
from src.config import (
    ProactiveWatcherConfig,
    RaceUpdatesConfig,
    SafetyGuardConfig,
    TelemetryConfig,
)
from src.telemetry import TelemetrySnapshot

logger = logging.getLogger("raceeng.proactive")


def _is_acc_live_status(snap: TelemetrySnapshot) -> bool:
    """Checks both `is_live` and `acc_status` (supports int 2 or strings like 'AC_LIVE')."""
    if not bool(getattr(snap, "is_live", False)):
        return False
    raw = getattr(snap, "acc_status", 2)
    if raw is None:
        return True
    if isinstance(raw, (int, float)):
        return int(raw) == 2
    s = str(raw).strip().upper()
    return s in ("2", "AC_LIVE", "LIVE")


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

    @staticmethod
    def normalize_steer_angle(raw_steer: Optional[float]) -> float:
        val = abs(float(raw_steer or 0.0))
        if val > 1.5:
            # Handle sims or custom mocks providing steering wheel angle in degrees
            return min(1.0, val / 450.0)
        return val

    def is_safe_for_periodic_update(
        self,
        snap: TelemetrySnapshot,
        *,
        is_spotter_active: bool = False,
        is_ptt_active: bool = False,
    ) -> bool:
        """
        Relaxed straightaway and clear-radio gate for periodic race check-ins:
        normalized steer < 0.22, brake < 0.20, Spotter idle, and driver not pressing PTT.
        """
        if is_spotter_active or is_ptt_active:
            return False
        if self.normalize_steer_angle(getattr(snap, "steer_angle", 0.0)) >= 0.22:
            return False
        if float(getattr(snap, "brake_input", 0.0) or 0.0) >= 0.20:
            return False
        return True


# ==============================================================================
# AUTONOMOUS PROACTIVE EVENT WATCHER & PERIODIC RACE CHECK-IN SCHEDULER
# ==============================================================================

RACE_UPDATE_PRESETS: Dict[str, Tuple[int, float]] = {
    "calm": (4, 300.0),      # Every 4 laps OR 5 minutes
    "normal": (2, 180.0),    # Every 2 laps OR 3 minutes
    "frequent": (1, 90.0),   # Every 1 lap OR 90 seconds
}

PERIODIC_TOPIC_POOL: Tuple[str, ...] = (
    "tyres",
    "fuel",
    "gaps",
    "pace",
    "track",
    "session",
    "health",
)

_GRIP_LABELS: Dict[int, Tuple[str, str]] = {
    0: ("green", "masih hijau"),
    1: ("fast", "cepat"),
    2: ("optimum", "optimum"),
    3: ("greasy", "agak licin"),
    4: ("damp", "lembap"),
    5: ("wet", "basah"),
    6: ("flooded", "tergenang"),
}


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
    Statefully monitors live telemetry, generates edge-triggered racing alarms,
    and dispatches randomized periodic check-ins on safe straightaways.
    """

    def __init__(
        self,
        config: Optional[ProactiveWatcherConfig] = None,
        *,
        race_updates_config: Optional[RaceUpdatesConfig] = None,
        telemetry_config: Optional[TelemetryConfig] = None,
        safety_guard_config: Optional[SafetyGuardConfig] = None,
        time_fn: Callable[[], float] = time.monotonic,
        rng: Optional[random.Random] = None,
    ):
        self.config = config or ProactiveWatcherConfig()
        self.race_updates_config = race_updates_config or RaceUpdatesConfig()
        self.telemetry_config = telemetry_config or TelemetryConfig()
        self.safety_guard = DriverSafetyGuard(safety_guard_config or SafetyGuardConfig())
        self._time_fn = time_fn
        self._rng = rng or random.Random()

        self._prev_flag = 0
        self._fuel_alert_triggered = False
        self._crit_fuel_triggered = False
        self._last_routine_alert_time = 0.0
        self._prev_pit_window_status = "CLOSED"
        self._lock = threading.Lock()

        # Periodic check-in scheduler state
        self._active_frequency: str = str(getattr(self.race_updates_config, "frequency", "normal") or "normal").lower()
        self._last_reset_ts: Optional[float] = None
        self._last_tick_ts: Optional[float] = None
        self._active_elapsed_s: float = 0.0
        self._last_reset_lap: Optional[int] = None
        self._last_seen_lap: int = 0
        self._next_time_threshold_s: float = self._compute_jittered_threshold(self._active_frequency)
        self._pending_update: bool = False
        self._pending_since: float = 0.0
        self._pending_timeout_s: float = 45.0
        self._topic_bag: List[str] = []
        self._last_topic: Optional[str] = None
        self._last_heartbeat_log_ts: Optional[float] = None
        self._last_defer_log_ts: float = -1e9

    def _normalize_frequency(self, freq: Optional[str]) -> str:
        low = str(freq or "normal").strip().lower()
        return low if low in RACE_UPDATE_PRESETS else "normal"

    def _compute_jittered_threshold(self, freq: str) -> float:
        _laps, base_s = RACE_UPDATE_PRESETS.get(self._normalize_frequency(freq), RACE_UPDATE_PRESETS["normal"])
        sign = 1.0 if self._rng.random() >= 0.5 else -1.0
        jitter = sign * self._rng.uniform(10.0, 20.0)
        return max(30.0, base_s + jitter)

    def _reset_periodic_window_unlocked(self, now_ts: float, current_lap: int) -> None:
        freq = self._normalize_frequency(getattr(self.race_updates_config, "frequency", "normal"))
        self._active_frequency = freq
        self._last_reset_ts = float(now_ts)
        self._last_tick_ts = float(now_ts)
        self._active_elapsed_s = 0.0
        self._last_reset_lap = max(0, int(current_lap))
        self._pending_update = False
        self._pending_since = 0.0
        self._next_time_threshold_s = self._compute_jittered_threshold(freq)

    def notify_ptt_completed(self, now: Optional[float] = None, completed_laps: Optional[int] = None) -> None:
        """Resets periodic race update lap & time counters after manual PTT completes."""
        ts = float(self._time_fn() if now is None else now)
        with self._lock:
            lap_val = self._last_seen_lap if completed_laps is None else int(completed_laps)
            self._reset_periodic_window_unlocked(ts, lap_val)

    def reset_periodic_state(self) -> None:
        with self._lock:
            self._last_reset_ts = None
            self._last_tick_ts = None
            self._active_elapsed_s = 0.0
            self._last_reset_lap = None
            self._pending_update = False
            self._pending_since = 0.0
            self._last_heartbeat_log_ts = None
            self._last_defer_log_ts = -1e9

    def _get_eligible_topics(self, snap: TelemetrySnapshot) -> List[str]:
        eligible: List[str] = []

        # 1. Tyres
        psi_list = [float(p) for p in (getattr(snap, "tyres_psi", None) or []) if p is not None and float(p) > 5.0]
        if len(psi_list) >= 4:
            eligible.append("tyres")

        # 2. Fuel (only once consumption is active)
        fuel_l = float(getattr(snap, "fuel_liters", 0.0) or 0.0)
        burn = float(getattr(snap, "fuel_per_lap", 0.0) or 0.0)
        used = float(getattr(snap, "used_fuel", 0.0) or 0.0)
        if fuel_l > 0.2 and 0.1 < burn < 20.0 and (int(getattr(snap, "completed_laps", 0) or 0) >= 1 or used > 0.2):
            eligible.append("fuel")

        # 3. Gaps & Position (skip in solo hotlap / practice)
        cars_count = max(
            int(getattr(snap, "active_cars", 0) or 0),
            len(getattr(snap, "cars", None) or []),
        )
        if cars_count > 1 and int(getattr(snap, "position", 0) or 0) > 0:
            eligible.append("gaps")

        # 4. Pace & Lap Delta (only after at least 1 completed lap)
        last_str = str(getattr(snap, "last_lap_time", "") or "")
        last_ms = int(getattr(snap, "last_lap_ms", 0) or 0)
        if int(getattr(snap, "completed_laps", 0) or 0) >= 1 and (last_ms > 0 or (last_str and last_str != "--:--.---")):
            eligible.append("pace")

        # 5. Track & Weather Conditions
        if float(getattr(snap, "road_temp", 0.0) or 0.0) > 0.0 or float(getattr(snap, "air_temp", 0.0) or 0.0) > 0.0:
            eligible.append("track")

        # 6. Session Progress / Time Left
        if float(getattr(snap, "session_time_left_s", 0.0) or 0.0) > 0.0 or int(getattr(snap, "total_laps", 0) or 0) > 0:
            eligible.append("session")

        # 7. Brakes & Car Health
        brakes = list(getattr(snap, "brake_temps", None) or [])
        damage = list(getattr(snap, "car_damage", None) or [])
        if len(brakes) >= 4 or len(damage) >= 5:
            eligible.append("health")

        return eligible

    def _pick_next_topic_unlocked(self, snap: TelemetrySnapshot) -> Optional[str]:
        eligible = self._get_eligible_topics(snap)
        if not eligible:
            return None
        eligible_set = set(eligible)

        # Look for an already-queued eligible topic that avoids consecutive repeats when alternatives exist
        for idx, topic in enumerate(self._topic_bag):
            if topic in eligible_set and (topic != self._last_topic or len(eligible) == 1):
                chosen = self._topic_bag.pop(idx)
                self._last_topic = chosen
                return chosen

        # Refill and shuffle bag cleanly
        fresh = list(PERIODIC_TOPIC_POOL)
        self._rng.shuffle(fresh)
        self._topic_bag = fresh

        for idx, topic in enumerate(self._topic_bag):
            if topic in eligible_set and (topic != self._last_topic or len(eligible) == 1):
                chosen = self._topic_bag.pop(idx)
                self._last_topic = chosen
                return chosen

        chosen = eligible[0]
        self._last_topic = chosen
        return chosen

    def _format_periodic_message(self, topic: str, snap: TelemetrySnapshot, language: str = "en") -> str:
        is_id = str(language or "en").strip().lower().startswith("id")

        if topic == "tyres":
            psis = [float(p) for p in (snap.tyres_psi or [27.0] * 4)[:4]]
            temps = [float(t) for t in (snap.tyres_temp or [85.0] * 4)[:4]]
            avg_psi = sum(psis) / len(psis)
            avg_temp = sum(temps) / len(temps)
            min_w = float(getattr(self.telemetry_config, "gt3_dry_window_min_psi", 26.8))
            max_w = float(getattr(self.telemetry_config, "gt3_dry_window_max_psi", 27.3))
            mid_w = (min_w + max_w) / 2.0
            worst_idx = max(range(len(psis)), key=lambda i: abs(psis[i] - mid_w))
            worst_psi = psis[worst_idx]
            wheel_en = ("front left", "front right", "rear left", "rear right")[worst_idx]
            wheel_id = ("depan kiri", "depan kanan", "belakang kiri", "belakang kanan")[worst_idx]
            if avg_psi < min_w:
                status_en, status_id = "slightly low", "sedikit rendah"
            elif avg_psi > max_w:
                status_en, status_id = "running high", "agak tinggi"
            else:
                status_en, status_id = "in the window", "masuk window optimal"
            templates = (
                [
                    f"Update ban: rata-rata {avg_psi:.1f} PSI, {status_id}, suhu sekitar {avg_temp:.0f} derajat.",
                    f"Tekanan ban {status_id} di {avg_psi:.1f} PSI; {wheel_id} terukur {worst_psi:.1f} PSI.",
                    f"Cek ban: suhu inti rata-rata {avg_temp:.0f} derajat dengan tekanan {avg_psi:.1f} PSI.",
                    f"Ban {wheel_id} di {worst_psi:.1f} PSI, suhu ban saat ini {avg_temp:.0f} derajat.",
                ]
                if is_id
                else [
                    f"Tyres update: average {avg_psi:.1f} PSI, {status_en}, core temps around {avg_temp:.0f} degrees.",
                    f"Pressures are {status_en} at {avg_psi:.1f} PSI; {wheel_en} reads {worst_psi:.1f} PSI.",
                    f"Rubber check: {avg_temp:.0f} degrees average core temp with {avg_psi:.1f} PSI.",
                    f"{wheel_en.capitalize()} sits at {worst_psi:.1f} PSI, overall tyre temps are {avg_temp:.0f} degrees.",
                ]
            )
            return self._rng.choice(templates)

        if topic == "fuel":
            fuel_l = float(snap.fuel_liters)
            fuel_laps = float(snap.laps_remaining)
            burn = float(snap.fuel_per_lap)
            templates = (
                [
                    f"Cek bensin: tersisa {fuel_l:.1f} liter, cukup untuk sekitar {fuel_laps:.1f} lap.",
                    f"Sisa bahan bakar {fuel_l:.1f} liter, konsumsi stabil {burn:.1f} liter per lap.",
                    f"Stok bensin aman sekitar {fuel_laps:.1f} lap lagi, sisa tangki {fuel_l:.1f} liter.",
                    f"Update bensin: pemakaian {burn:.1f} liter per lap dengan sisa {fuel_l:.1f} liter.",
                ]
                if is_id
                else [
                    f"Fuel check: {fuel_l:.1f} liters left, about {fuel_laps:.1f} laps at {burn:.1f} per lap.",
                    f"We have {fuel_l:.1f} liters in the tank, roughly {fuel_laps:.1f} laps remaining.",
                    f"Burn rate sits at {burn:.1f} liters per lap, good for {fuel_laps:.1f} more laps.",
                    f"Fuel status steady with {fuel_l:.1f} liters left in the cell.",
                ]
            )
            return self._rng.choice(templates)

        if topic == "gaps":
            pos = max(1, int(snap.position or 1))
            ahead = round(float(getattr(snap, "gap_ahead", 0.0) or 0.0), 1)
            behind = round(float(getattr(snap, "gap_behind", 0.0) or 0.0), 1)
            if pos == 1:
                templates = (
                    [
                        f"Kamu memimpin di P1, jarak mobil di belakang {behind:.1f} detik.",
                        f"Posisi terdepan P1 dengan keunggulan {behind:.1f} detik dari P2.",
                        f"Trek bersih di P1, mobil di belakang tertinggal {behind:.1f} detik.",
                        f"Tetap tenang di P1, gap ke belakang terukur {behind:.1f} detik.",
                    ]
                    if is_id
                    else [
                        f"You lead the race in P1, gap behind is {behind:.1f} seconds.",
                        f"Currently P1 on track with a {behind:.1f} second cushion behind.",
                        f"Clean air in P1, car behind trails by {behind:.1f} seconds.",
                        f"Holding P1 nicely, second place is {behind:.1f} seconds back.",
                    ]
                )
            else:
                templates = (
                    [
                        f"Posisi P{pos}, gap ke depan {ahead:.1f} detik dan belakang {behind:.1f} detik.",
                        f"Saat ini di P{pos}: mobil depan {ahead:.1f} detik, belakang {behind:.1f} detik.",
                        f"Kita di P{pos}, selisih {ahead:.1f} detik mengejar mobil di depan.",
                        f"Update jarak P{pos}: {ahead:.1f} detik di depan, {behind:.1f} detik di belakang.",
                    ]
                    if is_id
                    else [
                        f"Running in P{pos}, gap ahead is {ahead:.1f} seconds and {behind:.1f} behind.",
                        f"Position P{pos}: car ahead by {ahead:.1f} seconds, behind is {behind:.1f} back.",
                        f"We are P{pos}; close the {ahead:.1f} second gap ahead cleanly.",
                        f"Gap report in P{pos}: {ahead:.1f} to the car ahead, {behind:.1f} behind.",
                    ]
                )
            return self._rng.choice(templates)

        if topic == "pace":
            last_str = snap.last_lap_time if snap.last_lap_time != "--:--.---" else "--:--.---"
            best_str = snap.best_lap_time if snap.best_lap_time != "--:--.---" else last_str
            last_ms = int(getattr(snap, "last_lap_ms", 0) or 0)
            best_ms = int(getattr(snap, "best_lap_ms", 0) or 0)
            delta_s = (last_ms - best_ms) / 1000.0 if (last_ms > 0 and best_ms > 0) else 0.0
            if abs(delta_s) <= 0.08:
                templates = (
                    [
                        f"Pace bagus, lap terakhir {last_str} menyamai rekor terbaikmu.",
                        f"Kecepatan solid, catatan {last_str} tepat di personal best.",
                        f"Ritme kencang di {last_str}, jaga konsistensi seperti ini.",
                        f"Lap bersih di {last_str}, sama cepat dengan best lapmu.",
                    ]
                    if is_id
                    else [
                        f"Great pace, last lap was {last_str}, matching your personal best.",
                        f"Solid speed, that {last_str} is right on your best lap.",
                        f"Lap pace looks strong at {last_str}, matching PB.",
                        f"Clean lap of {last_str}, keep this exact rhythm going.",
                    ]
                )
            else:
                abs_d = abs(delta_s)
                templates = (
                    [
                        f"Lap terakhir {last_str}, terpaut {abs_d:.2f} detik dari best lapmu.",
                        f"Cek pace: catatan {last_str}, beda {abs_d:.2f} detik dari {best_str}.",
                        f"Ritme stabil di {last_str}, target best lap masih di {best_str}.",
                        f"Waktu lap tadi {last_str}, jaga titik pengereman agar lebih rapat.",
                    ]
                    if is_id
                    else [
                        f"Last lap was {last_str}, {abs_d:.2f} seconds off your personal best.",
                        f"Pace check: {last_str}, within {abs_d:.2f} seconds of {best_str}.",
                        f"Steady rhythm at {last_str}, aiming back toward your {best_str} best.",
                        f"Previous lap was {last_str}, stay smooth through the apexes.",
                    ]
                )
            return self._rng.choice(templates)

        if topic == "track":
            road_c = round(float(getattr(snap, "road_temp", 0.0) or 0.0), 1)
            air_c = round(float(getattr(snap, "air_temp", 0.0) or 0.0), 1)
            grip_code = int(getattr(snap, "track_grip_status", 2) or 2)
            grip_en, grip_id = _GRIP_LABELS.get(grip_code, ("optimum", "optimum"))
            rain = int(getattr(snap, "rain_intensity", 0) or 0)
            weather_en = "dry" if rain == 0 else "wet rain"
            weather_id = "kering" if rain == 0 else "hujan turun"
            templates = (
                [
                    f"Kondisi trek {weather_id}, grip {grip_id} dengan suhu aspal {road_c:.0f} derajat.",
                    f"Suhu lintasan {road_c:.0f} derajat dan udara {air_c:.0f} derajat, grip {grip_id}.",
                    f"Update cuaca: kondisi {weather_id}, permukaan aspal terasa {grip_id}.",
                    f"Cek trek: aspal {road_c:.0f} derajat, udara {air_c:.0f} derajat, status {grip_id}.",
                ]
                if is_id
                else [
                    f"Track update: surface is {grip_en} and {weather_en}, road temp {road_c:.0f} degrees.",
                    f"Asphalt sits at {road_c:.0f} degrees with ambient {air_c:.0f}, grip looks {grip_en}.",
                    f"Conditions check: {weather_en} track with {grip_en} rubber on line.",
                    f"Track temperature is {road_c:.0f} degrees, air at {air_c:.0f}, grip is {grip_en}.",
                ]
            )
            return self._rng.choice(templates)

        if topic == "session":
            t_left = float(getattr(snap, "session_time_left_s", 0.0) or 0.0)
            tot_laps = int(getattr(snap, "total_laps", 0) or 0)
            comp_laps = int(getattr(snap, "completed_laps", 0) or 0)
            if tot_laps > 0:
                rem_laps = max(0, tot_laps - comp_laps)
                templates = (
                    [
                        f"Progres balapan: tersisa {rem_laps} lap menuju garis finis.",
                        f"Sudah menempuh {comp_laps} dari {tot_laps} lap, fokus sampai akhir.",
                        f"Sisa {rem_laps} lap lagi di sesi ini, jaga ritmemu.",
                        f"Kita di lap {comp_laps + 1}, tersisa {rem_laps} lap penuh lagi.",
                    ]
                    if is_id
                    else [
                        f"Session progress: {rem_laps} laps remaining to the checkered flag.",
                        f"Completed {comp_laps} of {tot_laps} laps, keep pushing cleanly.",
                        f"{rem_laps} laps to go in this session, manage your rhythm.",
                        f"Entering lap {comp_laps + 1} with {rem_laps} laps left on the board.",
                    ]
                )
            else:
                mins = max(1, int(round(t_left / 60.0)))
                templates = (
                    [
                        f"Sisa waktu sesi tinggal sekitar {mins} menit lagi, jaga konsistensi.",
                        f"Progres waktu: masih tersisa {mins} menit di jam sesi ini.",
                        f"Fokus ke depan, sekitar {mins} menit tersisa sebelum bendera finis.",
                        f"Update sesi: sisa waktu {mins} menit dengan ritme aman.",
                    ]
                    if is_id
                    else [
                        f"Session update: roughly {mins} minutes remaining on the clock.",
                        f"Time check shows {mins} minutes left, stay smooth and consistent.",
                        f"About {mins} minutes to go before the checkered flag.",
                        f"We have {mins} minutes left in the session, keep hitting your marks.",
                    ]
                )
            return self._rng.choice(templates)

        # topic == "health"
        brakes = [float(b) for b in (getattr(snap, "brake_temps", None) or [450.0] * 4)[:4]]
        avg_brk = sum(brakes) / max(1, len(brakes))
        max_dmg = max([float(d) for d in (getattr(snap, "car_damage", None) or [0.0] * 5)], default=0.0)
        if max_dmg > 5.0:
            templates = (
                [
                    f"Ada kerusakan ringan terdeteksi, suhu rem rata-rata {avg_brk:.0f} derajat.",
                    f"Perhatikan keseimbangan bodi mobil, suhu rem masih di {avg_brk:.0f} derajat.",
                    f"Terdeteksi sedikit benturan bodi, rem terjaga di {avg_brk:.0f} derajat.",
                    f"Cek kesehatan mobil: ada kerusakan minor, temperatur rem {avg_brk:.0f} derajat.",
                ]
                if is_id
                else [
                    f"Minor bodywork damage noted, brake temps look steady around {avg_brk:.0f} degrees.",
                    f"Keep an eye on aero balance after contact; brakes are {avg_brk:.0f} degrees.",
                    f"Car check: light body damage detected, brakes running at {avg_brk:.0f} degrees.",
                    f"Telemetry shows slight damage, braking system steady at {avg_brk:.0f} degrees.",
                ]
            )
        else:
            brk_state_en = "in window" if avg_brk <= 680 else "running hot"
            brk_state_id = "di suhu ideal" if avg_brk <= 680 else "cukup panas"
            templates = (
                [
                    f"Kesehatan mobil prima, rem {brk_state_id} di kisaran {avg_brk:.0f} derajat.",
                    f"Aero dan suspensi bersih tanpa kerusakan, suhu rem {avg_brk:.0f} derajat.",
                    f"Cek mobil: semua sistem normal dan rem {brk_state_id} ({avg_brk:.0f} derajat).",
                    f"Kondisi sasis oke, temperatur rata-rata rem terjaga di {avg_brk:.0f} derajat.",
                ]
                if is_id
                else [
                    f"Car health looks clean, brakes are {brk_state_en} around {avg_brk:.0f} degrees.",
                    f"Zero aero damage reported and brakes sit nicely at {avg_brk:.0f} degrees.",
                    f"Systems check: suspension is clean and brakes are {brk_state_en}.",
                    f"Car feels healthy overall with brake temps around {avg_brk:.0f} degrees.",
                ]
            )
        return self._rng.choice(templates)

    def evaluate_periodic_update(
        self,
        snap: TelemetrySnapshot,
        language: str = "en",
        *,
        is_spotter_active: bool = False,
        is_ptt_active: bool = False,
        now: Optional[float] = None,
    ) -> Optional[ProactiveAlert]:
        """
        Evaluates lap and accumulated active-driving intervals for periodic check-ins.
        Waits for a safe straightaway (`steer < 0.22`, `brake < 0.20`, no Spotter/PTT)
        up to 45s before speaking or cancelling silently.
        """
        enabled = bool(getattr(self.race_updates_config, "enabled", True))
        if not enabled:
            with self._lock:
                self._pending_update = False
                self._pending_since = 0.0
                self._last_tick_ts = None
            return None

        # Only trigger when ACC is live (status == 2 / AC_LIVE), on track (not in pit), speed > 40 km/h
        pit_active = bool(getattr(snap, "is_in_pit", False) or getattr(snap, "is_in_pit_lane", False))
        speed_kmh = float(getattr(snap, "speed_kmh", 0.0) or 0.0)
        if not _is_acc_live_status(snap) or pit_active or speed_kmh <= 40.0:
            with self._lock:
                self._pending_update = False
                self._last_tick_ts = None
            return None

        ts = float(self._time_fn() if now is None else now)
        comp_laps = max(0, int(getattr(snap, "completed_laps", 0) or 0))
        freq = self._normalize_frequency(getattr(self.race_updates_config, "frequency", "normal"))
        lap_threshold, _base_s = RACE_UPDATE_PRESETS[freq]

        with self._lock:
            if freq != self._active_frequency:
                self._active_frequency = freq
                self._next_time_threshold_s = self._compute_jittered_threshold(freq)

            if self._last_reset_ts is None or self._last_reset_lap is None or comp_laps < self._last_reset_lap:
                self._reset_periodic_window_unlocked(ts, comp_laps)
            elif self._last_tick_ts is not None:
                dt = max(0.0, ts - float(self._last_tick_ts))
                self._active_elapsed_s += dt
            self._last_tick_ts = ts

            self._last_seen_lap = comp_laps
            laps_since = max(0, comp_laps - int(self._last_reset_lap or 0))

            if self._last_heartbeat_log_ts is None or (ts - self._last_heartbeat_log_ts) >= 30.0:
                self._last_heartbeat_log_ts = ts
                logger.info(
                    "[PROACTIVE] Tick active | enabled=%s | freq=%s | elapsed=%.1fs/%.1fs | laps=%d/%d (comp=%d)",
                    enabled,
                    freq,
                    self._active_elapsed_s,
                    self._next_time_threshold_s,
                    laps_since,
                    lap_threshold,
                    comp_laps,
                )

            if not self._pending_update:
                due_reason = None
                if laps_since >= lap_threshold:
                    due_reason = "lap"
                elif self._active_elapsed_s >= self._next_time_threshold_s:
                    due_reason = "time"
                if due_reason is not None:
                    self._pending_update = True
                    self._pending_since = ts
                    logger.info(
                        "[PROACTIVE] Update DUE (reason=%s), waiting for straightaway... (elapsed=%.1fs, laps=%d)",
                        due_reason,
                        self._active_elapsed_s,
                        laps_since,
                    )

            if not self._pending_update:
                return None

            # Drop silently if waiting > 45s without finding a safe straightaway
            if (ts - self._pending_since) > self._pending_timeout_s:
                logger.info(
                    "[PROACTIVE] Deferred update expired after %.1fs without straightaway; resetting window",
                    self._pending_timeout_s,
                )
                self._reset_periodic_window_unlocked(ts, comp_laps)
                return None

            if not self.safety_guard.is_safe_for_periodic_update(
                snap,
                is_spotter_active=is_spotter_active,
                is_ptt_active=is_ptt_active,
            ):
                if (ts - self._last_defer_log_ts) >= 5.0:
                    self._last_defer_log_ts = ts
                    steer_norm = self.safety_guard.normalize_steer_angle(getattr(snap, "steer_angle", 0.0))
                    brake_val = float(getattr(snap, "brake_input", 0.0) or 0.0)
                    logger.info(
                        "[PROACTIVE] Deferred by safety guard (steer=%.2f, brake=%.2f, spotter=%s, ptt=%s)",
                        steer_norm,
                        brake_val,
                        is_spotter_active,
                        is_ptt_active,
                    )
                return None

            topic = self._pick_next_topic_unlocked(snap)
            if topic is None:
                return None

            msg = self._format_periodic_message(topic, snap, language=language)
            logger.info("[PROACTIVE] Speaking update [topic=%s]: \"%s\"", topic, msg)
            self._reset_periodic_window_unlocked(ts, comp_laps)
            return ProactiveAlert(
                priority=3,
                event_type=f"periodic_{topic}",
                message_text=msg,
                timestamp=ts,
            )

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


from src.spotter import (  # noqa: E402, F401
    SPOTTER_PHRASES,
    SpotterAudioCache,
    SpotterCallout,
    SpotterEngine,
    get_spotter_phrase_text,
    resolve_spotter_voice,
)
