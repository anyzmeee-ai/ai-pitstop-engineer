"""
RaceEng AI / PitVoice Pro: Automatic Session Recorder & Telemetry Exporter.
Automatically captures real lap times, fuel usage, pit stops, top speed, and
lap telemetry traces, exporting session JSON files to persistent user storage.
"""

from datetime import datetime
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional
import time
import numpy as np

from src.config import atomic_write_text, get_sessions_dir
from src.telemetry import (
    INVALID_LAP_STR,
    MIN_COMPLETED_LAP_MS,
    TelemetrySnapshot,
    format_lap_time_ms,
    format_lap_time_sec,
    parse_lap_time_to_ms,
)


_TRACK_LENGTHS_M: Dict[str, float] = {
    "monza": 5793.0,
    "autodromo nazionale monza": 5793.0,
    "spa": 7004.0,
    "spa_francorchamps": 7004.0,
    "silverstone": 5891.0,
    "nurburgring": 5148.0,
    "nurburgring_24h": 25378.0,
    "brands_hatch": 3916.0,
    "misano": 4226.0,
    "paul_ricard": 5842.0,
    "zolder": 4011.0,
    "zandvoort": 4259.0,
    "barcelona": 4675.0,
    "hungaroring": 4381.0,
    "imola": 4909.0,
    "valencia": 4005.0,
    "red_bull_ring": 4318.0,
    "mount_panorama": 6213.0,
    "kyalami": 4522.0,
    "laguna_seca": 3602.0,
    "suzuka": 5807.0,
    "donington": 4020.0,
    "oulton_park": 4307.0,
    "snetterton": 4779.0,
    "cota": 5513.0,
    "indianapolis": 4192.0,
    "watkins_glen": 5472.0,
}

_SESSION_TYPE_NAMES: Dict[int, str] = {
    0: "PRACTICE",
    1: "QUALIFYING",
    2: "RACE",
    3: "HOTLAP",
    4: "TIME ATTACK",
    5: "DRIFT",
    6: "DRAG",
    7: "HOTSTINT",
    8: "SUPERPOLE",
}


def _lookup_track_length_m(track_name: str, track_id: str = "", explicit_len: float = 0.0) -> float:
    if explicit_len and 100.0 <= float(explicit_len) <= 50_000.0:
        return round(float(explicit_len), 1)
    for key in (track_id.lower().strip(), track_name.lower().strip()):
        if key in _TRACK_LENGTHS_M:
            return _TRACK_LENGTHS_M[key]
        slug = key.replace("-", "_").replace(" ", "_")
        if slug in _TRACK_LENGTHS_M:
            return _TRACK_LENGTHS_M[slug]
    for slug, length in _TRACK_LENGTHS_M.items():
        if slug in track_name.lower():
            return length
    return 0.0


@dataclass
class LapData:
    lap_number: int
    lap_time_str: str
    lap_time_seconds: float
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0
    is_pit_lap: bool = False
    is_valid: bool = True


class SessionRecorder:
    """
    Monitors live ACC telemetry passively and automatically exports completed
    or ended driving sessions to standardized JSON files.
    """

    def __init__(self, output_dir: Optional[Path] = None, record_mock: bool = False):
        self.output_dir = Path(output_dir) if output_dir else get_sessions_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.record_mock: bool = record_mock

        self.session_id: str = ""
        self.session_type: str = "RACE"
        self.track_name: str = ""
        self.track_id: str = ""
        self.car_model: str = ""
        self.start_position: int = 1
        self.current_position: int = 1
        self.pit_stop_count: int = 0
        self.penalty_count: int = 0

        self.laps: List[LapData] = []
        self.is_session_saved: bool = False
        self.last_saved_path: Optional[Path] = None

        self._reset_runtime_trackers()

    def _reset_runtime_trackers(self) -> None:
        self._auto_started: bool = False
        self._active_signature: Optional[tuple] = None
        self._last_snapshot: Optional[TelemetrySnapshot] = None
        self._last_completed_laps: int = 0
        self._last_seen_last_ms: int = 0
        self._pending_lap_commit: Optional[dict] = None
        self._max_speed_kmh: float = 0.0
        self._fuel_consumed_total: float = 0.0
        self._prev_used_fuel: float = 0.0
        self._prev_fuel_liters: float = 0.0
        self._prev_penalty_time: float = 0.0
        self._has_left_pit: bool = False
        self._was_in_pit: bool = False
        self._visited_pit_this_lap: bool = False
        self._current_lap_valid: bool = True
        self._pit_stop_laps: List[int] = []
        self._sector_times_sec: List[float] = [0.0, 0.0, 0.0]
        self._last_sector_idx: int = 0
        self._last_sector_ms: int = 0
        self._current_lap_trace: List[List[float]] = []
        self._best_lap_trace: List[List[float]] = []
        self._latest_lap_trace: List[List[float]] = []
        self._best_trace_ms: int = 0
        self._track_length_m: float = 0.0
        self._start_distance_m: float = 0.0
        self._distance_driven_m: float = 0.0
        self._idle_since: Optional[float] = None
        self._last_trace_dist: float = -999.0
        self._live_file_path: Optional[Path] = None

    def start_session(
        self,
        session_id: str,
        track_name: str,
        car_model: str,
        session_type: str = "RACE",
        start_position: int = 1,
    ):
        self.session_id = session_id
        self.track_name = track_name
        self.track_id = track_name.lower().strip().replace(" ", "_")
        self.car_model = car_model
        self.session_type = session_type
        self.start_position = start_position
        self.current_position = start_position
        self.pit_stop_count = 0
        self.penalty_count = 0
        self.laps = []
        self.is_session_saved = False
        self.last_saved_path = None
        self._reset_runtime_trackers()

    def record_lap(
        self,
        lap_number: int,
        lap_time_str: str,
        lap_time_seconds: float,
        s1: float = 0.0,
        s2: float = 0.0,
        s3: float = 0.0,
        is_pit_lap: bool = False,
        is_valid: bool = True,
    ):
        lap = LapData(
            lap_number=lap_number,
            lap_time_str=lap_time_str,
            lap_time_seconds=lap_time_seconds,
            s1=s1,
            s2=s2,
            s3=s3,
            is_pit_lap=is_pit_lap,
            is_valid=is_valid,
        )
        self.laps.append(lap)

    def _begin_auto_session(self, snapshot: TelemetrySnapshot) -> None:
        track = (snapshot.track or "").strip()
        track_id = (getattr(snapshot, "track_id", "") or track.lower().replace(" ", "_")).strip()
        sess_type_id = int(getattr(snapshot, "session_type_id", -1))
        sess_type = _SESSION_TYPE_NAMES.get(sess_type_id, "SESSION")
        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_slug = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in (track_id or "acc"))

        self.start_session(
            session_id=f"{safe_slug}_{sess_type.lower().replace(' ', '_')}_{ts_slug}",
            track_name=track,
            car_model=(snapshot.car_model or "GT3 Car").strip(),
            session_type=sess_type,
            start_position=max(1, int(snapshot.position or 1)),
        )
        self.track_id = track_id
        self._auto_started = True
        self._active_signature = (track_id, sess_type_id)
        self._last_snapshot = snapshot
        self._last_completed_laps = max(0, int(snapshot.completed_laps or 0))
        self._last_seen_last_ms = int(getattr(snapshot, "last_lap_ms", 0) or 0)
        self._prev_used_fuel = float(getattr(snapshot, "used_fuel", 0.0) or 0.0)
        self._prev_fuel_liters = float(snapshot.fuel_liters or 0.0)
        self._prev_penalty_time = float(getattr(snapshot, "penalty_time", 0.0) or 0.0)
        self._was_in_pit = bool(snapshot.is_in_pit)
        self._has_left_pit = not bool(snapshot.is_in_pit)
        self._visited_pit_this_lap = bool(snapshot.is_in_pit)
        self._track_length_m = _lookup_track_length_m(
            track, track_id, float(getattr(snapshot, "track_length_m", 0.0) or 0.0)
        )
        self._start_distance_m = float(getattr(snapshot, "distance_traveled", 0.0) or 0.0)
        if snapshot.speed_kmh > 0 and snapshot.speed_kmh <= 400.0:
            self._max_speed_kmh = float(snapshot.speed_kmh)

    def _has_meaningful_data(self) -> bool:
        if len(self.laps) >= 1:
            return True
        if self._last_snapshot and int(self._last_snapshot.completed_laps or 0) >= 1:
            best_ms = int(getattr(self._last_snapshot, "best_lap_ms", 0) or 0)
            if best_ms >= MIN_COMPLETED_LAP_MS:
                return True
            if parse_lap_time_to_ms(self._last_snapshot.best_lap_time, min_ms=MIN_COMPLETED_LAP_MS):
                return True
        return False

    def _commit_pending_lap(self, snapshot: TelemetrySnapshot, force: bool = False) -> None:
        pending = self._pending_lap_commit
        if not pending:
            return
        last_ms = int(getattr(snapshot, "last_lap_ms", 0) or 0)
        if last_ms <= 0:
            last_ms = parse_lap_time_to_ms(snapshot.last_lap_time, min_ms=MIN_COMPLETED_LAP_MS) or 0

        now_ts = float(snapshot.timestamp or time.time())
        elapsed_wait = now_ts - float(pending.get("created_ts", now_ts))
        changed = last_ms >= MIN_COMPLETED_LAP_MS and last_ms != int(pending.get("prev_last_ms", 0))
        settled = changed or (force and last_ms >= MIN_COMPLETED_LAP_MS) or (elapsed_wait >= 1.2)
        if not settled:
            return

        self._pending_lap_commit = None
        if last_ms < MIN_COMPLETED_LAP_MS:
            return

        lap_str = format_lap_time_ms(last_ms, min_ms=MIN_COMPLETED_LAP_MS)
        if not lap_str:
            return
        lap_sec = round(last_ms / 1000.0, 3)

        s1, s2, s3 = pending.get("sectors", [0.0, 0.0, 0.0])
        if s1 > 0 and s2 > 0 and s3 <= 0 and lap_sec > (s1 + s2):
            s3 = round(lap_sec - (s1 + s2), 3)

        # Avoid duplicate lap entry if same lap_number already recorded
        if not any(l.lap_number == pending["lap_number"] for l in self.laps):
            self.record_lap(
                lap_number=pending["lap_number"],
                lap_time_str=lap_str,
                lap_time_seconds=lap_sec,
                s1=round(s1, 3),
                s2=round(s2, 3),
                s3=round(s3, 3),
                is_pit_lap=bool(pending.get("is_pit_lap", False)),
                is_valid=bool(pending.get("is_valid", True)),
            )

        trace = pending.get("trace") or []
        if len(trace) >= 3:
            self._latest_lap_trace = trace
            is_clean = bool(pending.get("is_valid", True)) and not bool(pending.get("is_pit_lap", False))
            if is_clean and (self._best_trace_ms == 0 or last_ms < self._best_trace_ms):
                self._best_trace_ms = last_ms
                self._best_lap_trace = trace
            elif not self._best_lap_trace:
                self._best_lap_trace = trace

        self._last_seen_last_ms = last_ms

    def observe_snapshot(self, snapshot: TelemetrySnapshot) -> Optional[Path]:
        """
        Main passive telemetry hook called on each hub poll tick.
        Automatically captures laps, fuel, speed, pit stops, and traces for real
        ACC sessions, auto-saving on Checkered Flag, completed race distance,
        session exit/menu return, or track/session change.
        """
        if getattr(snapshot, "is_mock", False) and not self.record_mock:
            return None

        track = (snapshot.track or "").strip()
        track_id = (getattr(snapshot, "track_id", "") or track.lower().replace(" ", "_")).strip()
        has_real_track = bool(
            track and track not in ("Not Connected", "ACC Menu", "Waiting for ACC...")
        )
        is_active = bool(snapshot.is_live and has_real_track)
        sess_type_id = int(getattr(snapshot, "session_type_id", -1))
        sig = (track_id, sess_type_id)
        now_ts = float(snapshot.timestamp or time.time())

        if not self._auto_started:
            if not is_active:
                return None
            self._begin_auto_session(snapshot)

        # Detect transition out of active session (disconnected / returned to menu)
        if not is_active:
            if self._idle_since is None:
                self._idle_since = now_ts
            disconnect_immediate = track in ("Not Connected", "Waiting for ACC...")
            if disconnect_immediate or (now_ts - self._idle_since >= 3.0):
                saved = self.flush_session()
                self._auto_started = False
                self._active_signature = None
                return saved
            return None

        self._idle_since = None

        # Detect track switch, session type switch, or lap count reset (restart)
        if self._active_signature and sig != self._active_signature:
            saved = self.flush_session()
            self._begin_auto_session(snapshot)
            return saved

        if snapshot.completed_laps < self._last_completed_laps:
            saved = self.flush_session()
            self._begin_auto_session(snapshot)
            return saved

        self._last_snapshot = snapshot

        # If session was already saved on checkered flag, don't duplicate writes
        if self.is_session_saved:
            return None

        # Keep metadata fresh
        if snapshot.position > 0:
            self.current_position = int(snapshot.position)
        if snapshot.car_model and snapshot.car_model not in ("Waiting for ACC...", "ACC Connected"):
            self.car_model = snapshot.car_model
        if not self._track_length_m:
            self._track_length_m = _lookup_track_length_m(
                track, track_id, float(getattr(snapshot, "track_length_m", 0.0) or 0.0)
            )

        # Speed & Distance tracking
        if 0.0 < float(snapshot.speed_kmh) <= 400.0 and float(snapshot.speed_kmh) > self._max_speed_kmh:
            self._max_speed_kmh = float(snapshot.speed_kmh)
        dist_now = float(getattr(snapshot, "distance_traveled", 0.0) or 0.0)
        if dist_now >= self._start_distance_m:
            self._distance_driven_m = max(self._distance_driven_m, dist_now - self._start_distance_m)

        # Fuel consumed tracking
        used_now = float(getattr(snapshot, "used_fuel", 0.0) or 0.0)
        if used_now > 0.0:
            if used_now >= self._prev_used_fuel:
                self._fuel_consumed_total += (used_now - self._prev_used_fuel)
            self._prev_used_fuel = used_now
        else:
            fuel_now = float(snapshot.fuel_liters or 0.0)
            if 0.0 < (self._prev_fuel_liters - fuel_now) < 5.0:
                self._fuel_consumed_total += (self._prev_fuel_liters - fuel_now)
            self._prev_fuel_liters = fuel_now

        # Pit stop edge detection (only after car left pit/spawn once)
        in_pit = bool(snapshot.is_in_pit)
        if not in_pit and snapshot.speed_kmh > 30.0:
            self._has_left_pit = True
        if self._has_left_pit and in_pit and not self._was_in_pit:
            self.pit_stop_count += 1
            self._visited_pit_this_lap = True
            self._pit_stop_laps.append(int(snapshot.completed_laps or 0) + 1)
        self._was_in_pit = in_pit

        # Penalty edge detection
        pen_now = float(getattr(snapshot, "penalty_time", 0.0) or 0.0)
        if pen_now > 0.0 and self._prev_penalty_time <= 0.0:
            self.penalty_count += 1
        self._prev_penalty_time = pen_now

        # Current lap validity & sector splits
        if not getattr(snapshot, "is_valid_lap", True) and not in_pit:
            self._current_lap_valid = False

        sec_idx = int(getattr(snapshot, "current_sector_index", 0) or 0)
        last_sec_ms = int(getattr(snapshot, "last_sector_time_ms", 0) or 0)
        if last_sec_ms > 0 and last_sec_ms != self._last_sector_ms:
            if self._last_sector_idx == 0 and sec_idx == 1:
                self._sector_times_sec[0] = round(last_sec_ms / 1000.0, 3)
            elif self._last_sector_idx == 1 and sec_idx == 2:
                self._sector_times_sec[1] = round(last_sec_ms / 1000.0, 3)
            self._last_sector_ms = last_sec_ms
        self._last_sector_idx = sec_idx

        # Telemetry trace sampling across normalized track spline
        track_len = self._track_length_m or 5000.0
        dist_m = round(max(0.0, min(1.0, float(snapshot.normalized_car_position or 0.0))) * track_len, 1)
        if (
            not self._current_lap_trace
            or abs(dist_m - self._last_trace_dist) >= 25.0
            or (dist_m > self._last_trace_dist and len(self._current_lap_trace) < 5)
        ):
            if dist_m >= self._last_trace_dist or not self._current_lap_trace:
                thr_pct = round(max(0.0, min(1.0, float(getattr(snapshot, "throttle_input", 0.0) or 0.0))) * 100.0, 1)
                brk_pct = round(max(0.0, min(1.0, float(snapshot.brake_input or 0.0))) * 100.0, 1)
                self._current_lap_trace.append([
                    dist_m,
                    round(float(snapshot.speed_kmh or 0.0), 1),
                    thr_pct,
                    brk_pct,
                ])
                self._last_trace_dist = dist_m

        # Detect lap completion
        if snapshot.completed_laps > self._last_completed_laps:
            finished_trace = list(self._current_lap_trace)
            finished_sectors = list(self._sector_times_sec)
            self._current_lap_trace = []
            self._last_trace_dist = -999.0
            self._sector_times_sec = [0.0, 0.0, 0.0]

            # Flush any prior pending lap if ACC jumped
            if self._pending_lap_commit:
                self._commit_pending_lap(snapshot, force=True)

            self._pending_lap_commit = {
                "lap_number": int(snapshot.completed_laps),
                "prev_last_ms": self._last_seen_last_ms,
                "created_ts": now_ts,
                "is_pit_lap": self._visited_pit_this_lap,
                "is_valid": self._current_lap_valid,
                "sectors": finished_sectors,
                "trace": finished_trace,
            }
            self._last_completed_laps = int(snapshot.completed_laps)
            self._visited_pit_this_lap = in_pit
            self._current_lap_valid = True

        prev_lap_count = len(self.laps)
        self._commit_pending_lap(snapshot, force=False)

        # Finalize on race completion signals first
        final_path = self.check_and_auto_save(snapshot)
        if final_path is not None:
            return final_path

        # Persist/update single rolling JSON whenever a new lap finishes in any mode
        if len(self.laps) > prev_lap_count and self.laps:
            return self._write_session_file(snapshot, mark_saved=False)

        return None

    def flush_session(self) -> Optional[Path]:
        """Saves an active unsaved session if at least 1 real lap was recorded."""
        if self.is_session_saved or not self._auto_started:
            return None
        snap = self._last_snapshot or TelemetrySnapshot(
            track=self.track_name or "Unknown Track",
            car_model=self.car_model or "GT3 Car",
            position=self.current_position,
        )
        self._commit_pending_lap(snap, force=True)
        if not self._has_meaningful_data():
            return None
        return self._write_session_file(snap, mark_saved=True)

    def check_and_auto_save(self, snapshot: TelemetrySnapshot) -> Optional[Path]:
        """
        Evaluates the current snapshot for session completion signals:
        1. flag == 5 (ACC Checkered Flag)
        2. completed_laps >= total_laps (with total_laps > 0)

        Saves automatically to a JSON file without manual user confirmation.
        """
        if self.is_session_saved:
            return None

        is_checkered_flag = (snapshot.flag == 5)
        is_laps_completed = (snapshot.total_laps > 0 and snapshot.completed_laps >= snapshot.total_laps)

        if not (is_checkered_flag or is_laps_completed):
            return None

        self._commit_pending_lap(snapshot, force=True)
        return self._write_session_file(snapshot, mark_saved=True)

    def _write_session_file(self, snapshot: TelemetrySnapshot, mark_saved: bool = True) -> Path:
        if snapshot.position > 0:
            self.current_position = int(snapshot.position)
        if not self.track_name:
            self.track_name = snapshot.track or "Unknown Track"
        if not self.car_model:
            self.car_model = snapshot.car_model or "GT3 Car"

        export_data = self._generate_session_payload(snapshot)

        if self._live_file_path is not None:
            filepath = self._live_file_path
            filename = filepath.name
        else:
            raw_slug = self.track_name.lower().strip().replace(" ", "_").replace("-", "_")
            track_slug = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw_slug).strip("_") or "session"
            type_slug = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in self.session_type.lower()).strip("_") or "race"
            time_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{track_slug}_{type_slug}_{time_slug}.json"
            filepath = self.output_dir / filename
            self._live_file_path = filepath

        export_data["session"]["filename"] = filename
        atomic_write_text(filepath, json.dumps(export_data, indent=2, ensure_ascii=False))

        if mark_saved:
            self.is_session_saved = True
        self.last_saved_path = filepath
        return filepath

    def _generate_session_payload(self, snapshot: TelemetrySnapshot) -> dict:
        total_laps = max(len(self.laps), int(snapshot.completed_laps or 0))
        track_len_m = self._track_length_m or _lookup_track_length_m(
            self.track_name,
            getattr(snapshot, "track_id", "") or self.track_id,
            float(getattr(snapshot, "track_length_m", 0.0) or 0.0),
        )
        if track_len_m > 0 and total_laps > 0:
            total_distance_km = round((total_laps * track_len_m) / 1000.0, 1)
        elif self._distance_driven_m > 0:
            total_distance_km = round(self._distance_driven_m / 1000.0, 1)
        else:
            total_distance_km = round(float(getattr(snapshot, "distance_traveled", 0.0) or 0.0) / 1000.0, 1)

        # Clean valid non-pit laps; in RACE sessions exclude standing/rolling start Lap 1 when flying laps exist
        all_clean = [l for l in self.laps if not l.is_pit_lap and l.is_valid and l.lap_time_seconds >= 5.0]
        if "RACE" in self.session_type.upper():
            flying_laps = [l for l in all_clean if l.lap_number > 1]
            clean_laps = flying_laps if flying_laps else all_clean
        else:
            clean_laps = all_clean
        valid_any_laps = clean_laps if clean_laps else [l for l in self.laps if l.lap_time_seconds >= 5.0]

        snap_best_ms = parse_lap_time_to_ms(snapshot.best_lap_time, min_ms=MIN_COMPLETED_LAP_MS) or 0
        best_lap_str = format_lap_time_ms(snap_best_ms, min_ms=MIN_COMPLETED_LAP_MS) if snap_best_ms else INVALID_LAP_STR
        best_lap_num = 0
        avg_pace_str = INVALID_LAP_STR
        slowest_lap_num = 0
        slowest_lap_str = INVALID_LAP_STR
        slowest_delta_str = "--"
        slowest_gain_str = "--"
        consistency_pct_str = "--.-%"
        consistency_grade = "STANDBY"
        consistency_sub = "Belum cukup lap valid"

        if valid_any_laps:
            best_lap_obj = min(valid_any_laps, key=lambda l: l.lap_time_seconds)
            best_lap_str = best_lap_obj.lap_time_str
            best_lap_num = best_lap_obj.lap_number

            times = [l.lap_time_seconds for l in valid_any_laps]
            avg_sec = float(np.mean(times))
            avg_pace_str = format_lap_time_sec(avg_sec)

            slowest_lap_obj = max(valid_any_laps, key=lambda l: l.lap_time_seconds)
            slowest_lap_num = slowest_lap_obj.lap_number
            slowest_lap_str = slowest_lap_obj.lap_time_str
            delta_sec = max(0.0, slowest_lap_obj.lap_time_seconds - best_lap_obj.lap_time_seconds)
            slowest_delta_str = f"+{delta_sec:.3f}s"
            slowest_gain_str = f"-{delta_sec:.3f} detik (Ke PB {best_lap_str})" if delta_sec > 0 else f"Match PB {best_lap_str}"

            if len(times) > 1:
                std_dev = float(np.std(times))
                consistency_pct = max(50.0, min(99.9, 100.0 - (std_dev * 8.0)))
                consistency_grade = "GRADE A+" if consistency_pct >= 95.0 else ("GRADE A" if consistency_pct >= 90.0 else "GRADE B")
                consistency_pct_str = f"{consistency_pct:.1f}%"
                consistency_sub = f"Deviasi: ±{std_dev:.2f}s / Lap"
            else:
                consistency_pct_str = "100.0%"
                consistency_grade = "SINGLE LAP"
                consistency_sub = "Deviasi: ±0.00s (1 Lap)"
        elif best_lap_str != INVALID_LAP_STR:
            avg_pace_str = best_lap_str

        pos_gain = self.start_position - self.current_position
        gain_str = f"+{pos_gain} GAIN" if pos_gain > 0 else (f"{pos_gain} LOSS" if pos_gain < 0 else "EVEN")

        top_speed_int = int(round(max(self._max_speed_kmh, float(snapshot.speed_kmh or 0.0))))
        total_fuel_used = round(max(0.0, self._fuel_consumed_total), 1)
        if total_fuel_used <= 0.0 and total_laps > 0 and float(snapshot.fuel_per_lap or 0.0) > 0:
            total_fuel_used = round(total_laps * float(snapshot.fuel_per_lap), 1)

        pit_sub = (
            f"Pit Lap {', '.join(str(p) for p in self._pit_stop_laps)}"
            if self._pit_stop_laps
            else (f"{self.pit_stop_count} Stop tercatat" if self.pit_stop_count > 0 else "No Pit Stop")
        )

        # Build factual sector insights for slowest lap when sector timings exist
        slowest_insights: List[dict] = []
        if valid_any_laps and len(valid_any_laps) >= 2:
            best_obj = min(valid_any_laps, key=lambda l: l.lap_time_seconds)
            slow_obj = max(valid_any_laps, key=lambda l: l.lap_time_seconds)
            if slow_obj.lap_number != best_obj.lap_number:
                for sec_idx, attr in ((1, "s1"), (2, "s2"), (3, "s3")):
                    bv = float(getattr(best_obj, attr, 0.0) or 0.0)
                    sv = float(getattr(slow_obj, attr, 0.0) or 0.0)
                    if bv > 0 and sv > 0:
                        diff = round(sv - bv, 3)
                        sign = "+" if diff >= 0 else ""
                        slowest_insights.append({
                            "title": f"SECTOR {sec_idx}",
                            "subtitle": f"Lap {slow_obj.lap_number} vs PB",
                            "delta": f"{sign}{diff:.3f}s",
                            "summary": f"Waktu Sector {sec_idx}: {sv:.3f}s (Best Lap {best_obj.lap_number}: {bv:.3f}s).",
                            "advice": (
                                "Fokus pada titik pengereman dan exit speed di sektor ini untuk memangkas selisih waktu ke Best Lap."
                                if diff > 0.05
                                else "Sektor ini sudah sangat dekat dengan pace terbaik Anda."
                            ),
                        })

        trace_out = self._best_lap_trace if len(self._best_lap_trace) >= 3 else self._latest_lap_trace
        now_dt = datetime.now()

        return {
            "session": {
                "id": self.session_id or f"session_{int(now_ts := now_dt.timestamp())}",
                "type": self.session_type,
                "track": self.track_name.upper(),
                "trackId": self.track_id or self.track_name.lower().replace(" ", "_"),
                "dateTime": now_dt.strftime("%d %b %Y • %H:%M WIB"),
                "savedAtIso": now_dt.isoformat(timespec="seconds"),
                "timestamp": int(now_dt.timestamp()),
                "car": self.car_model,
                "game": "Assetto Corsa Competizione",
                "filename": "",
            },
            "kpis": {
                "bestLap": best_lap_str,
                "bestLapNumber": f"LAP {best_lap_num}" if best_lap_num > 0 else "Lap --",
                "bestLapSub": "PB (Purple Lap)" if best_lap_num > 0 else "",
                "avgLapPace": avg_pace_str,
                "totalLaps": f"{total_laps} Laps",
                "totalDistance": f"{total_distance_km:.1f} km",
                "totalFuel": f"{total_fuel_used:.1f} L",
                "totalFuelLiters": total_fuel_used,
                "pitStopLabel": f"{self.pit_stop_count} Stop",
                "topSpeed": f"{top_speed_int} km/h",
                "topSpeedKmh": top_speed_int,
                "consistency": consistency_pct_str,
                "consistencyGrade": consistency_grade,
                "consistencySub": consistency_sub,
                "startFinish": f"P{self.start_position} → P{self.current_position}",
                "positionGain": gain_str,
                "positionSub": f"Finis P{self.current_position}",
                "stopPenalty": f"{self.pit_stop_count} Stop / {self.penalty_count} Pen",
                "penaltyBadge": "BERSIH" if self.penalty_count == 0 else "PENALTY",
                "penaltySub": pit_sub,
            },
            "trackLengthM": round(track_len_m, 1) if track_len_m > 0 else 0.0,
            "pitLaps": list(self._pit_stop_laps),
            "laps": [
                {
                    "lapNumber": l.lap_number,
                    "lapTimeStr": l.lap_time_str,
                    "lapTimeSeconds": round(l.lap_time_seconds, 3),
                    "s1": round(l.s1, 3),
                    "s2": round(l.s2, 3),
                    "s3": round(l.s3, 3),
                    "isPitLap": l.is_pit_lap,
                    "isValid": l.is_valid,
                }
                for l in self.laps
            ],
            "telemetryTrace": trace_out,
            "slowestLap": {
                "lapNumber": slowest_lap_num,
                "lapTime": slowest_lap_str,
                "delta": slowest_delta_str,
                "potentialGain": slowest_gain_str,
                "insights": slowest_insights,
            },
        }
