"""
ACC Shared Memory Telemetry Reader & Simulation Engine.
Direct Windows Memory-Mapped File (MMF) reader using ctypes & mmap.
"""

from abc import ABC, abstractmethod
import ctypes
from dataclasses import dataclass, field
import json
import math
import mmap
from pathlib import Path
import re
import socket
import struct
import time
from typing import Dict, List, Optional, Tuple
from src.config import AppConfig


INVALID_LAP_STR = "--:--.---"
MAX_VALID_LAP_MS = 3_599_000   # < 59:59.000 (excludes ACC 59:59.999 & 2147483647 sentinels)
MIN_COMPLETED_LAP_MS = 5_000   # Completed lap must be >= 5.000s
_LAP_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})[.:](\d{1,3})$")


def format_lap_time_ms(
    ms: int,
    min_ms: int = 1,
    max_ms: int = MAX_VALID_LAP_MS,
) -> Optional[str]:
    """Converts positive ACC lap milliseconds into canonical 'M:SS.mmm' format."""
    try:
        ms_int = int(ms)
    except (TypeError, ValueError):
        return None
    if ms_int < min_ms or ms_int >= max_ms:
        return None
    mins = ms_int // 60_000
    rem = ms_int % 60_000
    secs = rem // 1_000
    millis = rem % 1_000
    return f"{mins}:{secs:02d}.{millis:03d}"


def format_lap_time_sec(seconds: float, min_ms: int = MIN_COMPLETED_LAP_MS) -> str:
    """Formats lap duration in seconds into canonical 'M:SS.mmm' or '--:--.---'."""
    try:
        ms_int = int(round(float(seconds) * 1000.0))
    except (TypeError, ValueError):
        return INVALID_LAP_STR
    return format_lap_time_ms(ms_int, min_ms=min_ms) or INVALID_LAP_STR


def parse_lap_time_to_ms(
    raw: object,
    min_ms: int = 1,
    max_ms: int = MAX_VALID_LAP_MS,
) -> Optional[int]:
    """Parses clean ACC/ISO lap strings ('1:48.245', '1:48:245', '1:48.24') to milliseconds."""
    if raw is None:
        return None
    clean = str(raw).split("\x00", 1)[0].strip()
    if not clean or "-" in clean:
        return None
    m = _LAP_TIME_RE.match(clean)
    if not m:
        return None
    mins = int(m.group(1))
    secs = int(m.group(2))
    ms_raw = m.group(3)
    if mins >= 59 or secs >= 60:
        return None
    millis = int(ms_raw.ljust(3, "0"))
    total_ms = (mins * 60_000) + (secs * 1_000) + millis
    if total_ms < min_ms or total_ms >= max_ms:
        return None
    return total_ms


def format_acc_lap_time(
    ms_val: int,
    raw_str: object = "",
    *,
    is_completed_lap: bool = True,
    is_live: bool = True,
) -> str:
    """
    Validates & formats ACC lap timing from integer ms (authoritative) or string buffer.
    Rejects ACC sentinel placeholders (0, <0, 2147483647, 59:59:999, -:---.---, 0:00.000).
    """
    if not is_live:
        return INVALID_LAP_STR
    min_ms = MIN_COMPLETED_LAP_MS if is_completed_lap else 1
    by_ms = format_lap_time_ms(ms_val, min_ms=min_ms)
    if by_ms is not None:
        return by_ms
    parsed_ms = parse_lap_time_to_ms(raw_str, min_ms=min_ms)
    if parsed_ms is not None:
        return format_lap_time_ms(parsed_ms, min_ms=min_ms) or INVALID_LAP_STR
    if not is_completed_lap and int(ms_val or 0) == 0:
        return "0:00.000"
    return INVALID_LAP_STR


def _read_struct_safe(struct_cls, buf):
    """Copies ctypes structure from shared memory or bytearray, zero-padding if shorter."""
    need = ctypes.sizeof(struct_cls)
    raw = bytes(buf[:need])
    if len(raw) < need:
        raw = raw.ljust(need, b"\x00")
    return struct_cls.from_buffer_copy(raw)


# ==============================================================================
# CTYPES STRUCTURE DEFINITIONS (ASSETTO CORSA COMPETIZIONE SDK)
# ==============================================================================

class SPageFilePhysics(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("packetId", ctypes.c_int),
        ("gas", ctypes.c_float),
        ("brake", ctypes.c_float),
        ("fuel", ctypes.c_float),
        ("gear", ctypes.c_int),
        ("rpm", ctypes.c_int),
        ("steerAngle", ctypes.c_float),
        ("speedKmh", ctypes.c_float),
        ("velocity", ctypes.c_float * 3),
        ("accG", ctypes.c_float * 3),          # [0]=Lateral, [1]=Longitudinal, [2]=Vertical
        ("wheelSlip", ctypes.c_float * 4),      # [FL, FR, RL, RR]
        ("wheelLoad", ctypes.c_float * 4),
        ("wheelsPressure", ctypes.c_float * 4), # Raw pressure in PSI (ACC GT3)
        ("wheelAngularSpeed", ctypes.c_float * 4),
        ("tyreWear", ctypes.c_float * 4),
        ("tyreDirtyLevel", ctypes.c_float * 4),
        ("tyreCoreTemperature", ctypes.c_float * 4), # Core temps in Celsius
        ("camberRAD", ctypes.c_float * 4),
        ("suspensionTravel", ctypes.c_float * 4),
        ("drs", ctypes.c_float),
        ("tc", ctypes.c_float),
        ("heading", ctypes.c_float),
        ("pitch", ctypes.c_float),
        ("roll", ctypes.c_float),
        ("cgHeight", ctypes.c_float),
        ("carDamage", ctypes.c_float * 5),
        ("numberOfTyresOut", ctypes.c_int),
        ("pitLimiterOn", ctypes.c_int),
        ("abs", ctypes.c_float),
        ("kersCharge", ctypes.c_float),
        ("kersInput", ctypes.c_float),
        ("autoshifterOn", ctypes.c_int),
        ("rideHeight", ctypes.c_float * 2),
        ("turboBoost", ctypes.c_float),
        ("ballast", ctypes.c_float),
        ("airDensity", ctypes.c_float),
        ("airTemp", ctypes.c_float),
        ("roadTemp", ctypes.c_float),
        ("localAngularVel", ctypes.c_float * 3),
        ("finalFF", ctypes.c_float),
        ("performanceMeter", ctypes.c_float),
        ("engineBrake", ctypes.c_int),
        ("ersRecoveryLevel", ctypes.c_int),
        ("ersPowerLevel", ctypes.c_int),
        ("ersHeatCharging", ctypes.c_int),
        ("ersIsCharging", ctypes.c_int),
        ("kersCurrentKJ", ctypes.c_float),
        ("drsAvailable", ctypes.c_int),
        ("drsEnabled", ctypes.c_int),
        ("brakeTemp", ctypes.c_float * 4),     # Brake disc temperatures in Celsius
        ("clutch", ctypes.c_float),
        ("tyreTempI", ctypes.c_float * 4),
        ("tyreTempM", ctypes.c_float * 4),
        ("tyreTempO", ctypes.c_float * 4),
        ("isAIControlled", ctypes.c_int),
        ("tyreContactPoint", (ctypes.c_float * 3) * 4),
        ("tyreContactNormal", (ctypes.c_float * 3) * 4),
        ("tyreContactHeading", (ctypes.c_float * 3) * 4),
        ("brakeBias", ctypes.c_float),
        ("localVelocity", ctypes.c_float * 3),
        ("P2PActivations", ctypes.c_int),
        ("P2PStatus", ctypes.c_int),
        ("currentMaxRpm", ctypes.c_float),
        ("mz", ctypes.c_float * 4),
        ("fx", ctypes.c_float * 4),
        ("fy", ctypes.c_float * 4),
        ("slipRatio", ctypes.c_float * 4),
        ("slipAngle", ctypes.c_float * 4),
        ("tcinAction", ctypes.c_int),
        ("absInAction", ctypes.c_int),
        ("suspensionDamage", ctypes.c_float * 4),
        ("tyreTemp", ctypes.c_float * 4),
        ("waterTemp", ctypes.c_float),
        ("brakePressure", ctypes.c_float * 4),
        ("frontBrakeCompound", ctypes.c_int),
        ("rearBrakeCompound", ctypes.c_int),
        ("padLife", ctypes.c_float * 4),
        ("discLife", ctypes.c_float * 4),
        ("ignitionOn", ctypes.c_int),
        ("starterEngineOn", ctypes.c_int),
        ("isEngineRunning", ctypes.c_int),
        ("kerbVibration", ctypes.c_float),
        ("slipVibrations", ctypes.c_float),
        ("gVibrations", ctypes.c_float),
        ("absVibrations", ctypes.c_float),
    ]


class SPageFileGraphic(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("packetId", ctypes.c_int),
        ("status", ctypes.c_int),               # 0=Off, 1=Replay, 2=Live, 3=Pause
        ("session", ctypes.c_int),
        ("currentTime", ctypes.c_wchar * 15),
        ("lastTime", ctypes.c_wchar * 15),
        ("bestTime", ctypes.c_wchar * 15),
        ("split", ctypes.c_wchar * 15),
        ("completedLaps", ctypes.c_int),
        ("position", ctypes.c_int),
        ("iCurrentTime", ctypes.c_int),
        ("iLastTime", ctypes.c_int),
        ("iBestTime", ctypes.c_int),
        ("sessionTimeLeft", ctypes.c_float),
        ("distanceTraveled", ctypes.c_float),
        ("isInPit", ctypes.c_int),
        ("currentSectorIndex", ctypes.c_int),
        ("lastSectorTime", ctypes.c_int),
        ("numberOfLaps", ctypes.c_int),
        ("tyreCompound", ctypes.c_wchar * 33),
        ("replayTimeMultiplier", ctypes.c_float),
        ("normalizedCarPosition", ctypes.c_float),
        ("activeCars", ctypes.c_int),
        ("carCoordinates", (ctypes.c_float * 3) * 60),
        ("carID", ctypes.c_int * 60),
        ("playerCarID", ctypes.c_int),
        ("penaltyTime", ctypes.c_float),
        ("flag", ctypes.c_int),                 # 0=None, 1=Blue, 2=Yellow, 3=Black, 4=White, 5=Checkered, 6=Penalty, 7=Green
        ("penalty", ctypes.c_int),
        ("idealLineOn", ctypes.c_int),
        ("isInPitLane", ctypes.c_int),
        ("surfaceGrip", ctypes.c_float),
        ("mandatoryPitDone", ctypes.c_int),
        ("windSpeed", ctypes.c_float),
        ("windDirection", ctypes.c_float),
        ("isSetupMenuVisible", ctypes.c_int),
        ("mainDisplayIndex", ctypes.c_int),
        ("secondaryDisplayIndex", ctypes.c_int),
        ("TC", ctypes.c_int),
        ("TCCut", ctypes.c_int),
        ("EngineMap", ctypes.c_int),
        ("ABS", ctypes.c_int),
        ("fuelXLap", ctypes.c_float),
        ("rainLights", ctypes.c_int),
        ("flashingLights", ctypes.c_int),
        ("lightsStage", ctypes.c_int),
        ("exhaustTemperature", ctypes.c_float),
        ("wiperLV", ctypes.c_int),
        ("driverStintTotalTimeLeft", ctypes.c_int),
        ("driverStintTimeLeft", ctypes.c_int),
        ("rainTyres", ctypes.c_int),
        ("sessionIndex", ctypes.c_int),
        ("usedFuel", ctypes.c_float),
        ("deltaLapTime", ctypes.c_wchar * 15),
        ("iDeltaLapTime", ctypes.c_int),
        ("estimatedLapTime", ctypes.c_wchar * 15),
        ("iEstimatedLapTime", ctypes.c_int),
        ("isDeltaPositive", ctypes.c_int),
        ("iSplit", ctypes.c_int),
        ("isValidLap", ctypes.c_int),
        ("fuelEstimatedLaps", ctypes.c_float),
        ("trackStatus", ctypes.c_wchar * 33),
        ("missingMandatoryPits", ctypes.c_int),
        ("Clock", ctypes.c_float),
        ("directionLightsLeft", ctypes.c_int),
        ("directionLightsRight", ctypes.c_int),
        ("GlobalYellow", ctypes.c_int),
        ("GlobalYellow1", ctypes.c_int),
        ("GlobalYellow2", ctypes.c_int),
        ("GlobalYellow3", ctypes.c_int),
        ("GlobalWhite", ctypes.c_int),
        ("GlobalGreen", ctypes.c_int),
        ("GlobalChequered", ctypes.c_int),
        ("GlobalRed", ctypes.c_int),
        ("mfdTyreSet", ctypes.c_int),
        ("mfdFuelToAdd", ctypes.c_float),
        ("mfdTyrePressureLF", ctypes.c_float),
        ("mfdTyrePressureRF", ctypes.c_float),
        ("mfdTyrePressureLR", ctypes.c_float),
        ("mfdTyrePressureRR", ctypes.c_float),
        ("trackGripStatus", ctypes.c_int),
        ("rainIntensity", ctypes.c_int),
        ("rainIntensityIn10min", ctypes.c_int),
        ("rainIntensityIn30min", ctypes.c_int),
        ("currentTyreSet", ctypes.c_int),
        ("strategyTyreSet", ctypes.c_int),
        ("gapAhead", ctypes.c_int),
        ("gapBehind", ctypes.c_int),
    ]


class SPageFileStatic(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("smVersion", ctypes.c_wchar * 15),
        ("acVersion", ctypes.c_wchar * 15),
        ("numberOfSessions", ctypes.c_int),
        ("numCars", ctypes.c_int),
        ("carModel", ctypes.c_wchar * 33),
        ("track", ctypes.c_wchar * 33),
        ("playerName", ctypes.c_wchar * 33),
        ("playerSurname", ctypes.c_wchar * 33),
        ("playerNick", ctypes.c_wchar * 33),
        ("sectorCount", ctypes.c_int),
        ("maxTorque", ctypes.c_float),
        ("maxRpm", ctypes.c_float),
        ("maxFuel", ctypes.c_float),
        ("suspensionMaxTravel", ctypes.c_float * 4),
        ("tyreRadius", ctypes.c_float * 4),
        ("maxTurboBoost", ctypes.c_float),
        ("deprecated_1", ctypes.c_float),
        ("deprecated_2", ctypes.c_float),
        ("penaltiesEnabled", ctypes.c_int),
        ("aidFuelRate", ctypes.c_float),
        ("aidTireRate", ctypes.c_float),
        ("aidMechanicalDamage", ctypes.c_float),
        ("aidAllowTyreBlankets", ctypes.c_int),
        ("aidStability", ctypes.c_float),
        ("aidAutoClutch", ctypes.c_int),
        ("aidAutoBlip", ctypes.c_int),
        ("hasDRS", ctypes.c_int),
        ("hasERS", ctypes.c_int),
        ("hasKERS", ctypes.c_int),
        ("maxKersCharge", ctypes.c_float),
        ("engineBrakeSettingsCount", ctypes.c_int),
        ("ersPowerControllerCount", ctypes.c_int),
        ("trackSPlineLength", ctypes.c_float),
        ("trackConfiguration", ctypes.c_wchar * 33),
        ("ersMaxJ", ctypes.c_float),
        ("isTimedRace", ctypes.c_int),
        ("hasExtraLap", ctypes.c_int),
        ("carSkin", ctypes.c_wchar * 33),
        ("reversedGridPositions", ctypes.c_int),
        ("pitWindowStart", ctypes.c_int),
        ("pitWindowEnd", ctypes.c_int),
        ("isOnline", ctypes.c_int),
        ("dryTyresName", ctypes.c_wchar * 33),
        ("wetTyresName", ctypes.c_wchar * 33),
    ]


# ==============================================================================
# TELEMETRY SNAPSHOT DATA CLASS
# ==============================================================================

@dataclass
class TelemetrySnapshot:
    speed_kmh: float = 0.0
    gear: int = 0
    rpm: int = 0
    fuel_liters: float = 0.0
    fuel_per_lap: float = 0.0
    laps_remaining: float = 0.0
    tyres_psi: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    tyres_temp: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    brake_temps: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    brake_input: float = 0.0
    throttle_input: float = 0.0
    lateral_g: float = 0.0
    longitudinal_g: float = 0.0
    flag: int = 0
    completed_laps: int = 0
    total_laps: int = 0
    position: int = 0
    current_lap_time: str = "--:--.---"
    last_lap_time: str = "--:--.---"
    best_lap_time: str = "--:--.---"
    car_model: str = "Waiting for ACC..."
    track: str = "Not Connected"
    track_id: str = ""
    is_live: bool = False
    is_in_pit: bool = False
    pit_window_status: str = "STANDBY"
    gap_ahead: float = 0.0
    gap_behind: float = 0.0
    road_temp: float = 0.0
    air_temp: float = 0.0
    normalized_car_position: float = 0.0
    session_time_left_s: float = 0.0
    tc_level: int = 0
    abs_level: int = 0
    pit_limiter: bool = False
    is_mock: bool = False
    current_lap_ms: int = 0
    last_lap_ms: int = 0
    best_lap_ms: int = 0
    last_sector_time_ms: int = 0
    current_sector_index: int = 0
    is_valid_lap: bool = True
    used_fuel: float = 0.0
    session_type_id: int = -1
    penalty_time: float = 0.0
    distance_traveled: float = 0.0
    track_length_m: float = 0.0
    heading_rad: Optional[float] = None
    world_vel_x: float = 0.0
    world_vel_z: float = 0.0
    acc_status: int = 2
    steer_angle: float = 0.0
    active_cars: int = 1
    car_damage: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    track_grip_status: int = 2
    rain_intensity: int = 0
    cars: List[dict] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    @property
    def gear_str(self) -> str:
        """User-friendly representation of gear: 'R' for reverse, 'N' for neutral, or gear number."""
        if self.gear <= -1:
            return "R"
        elif self.gear == 0:
            return "N"
        return str(self.gear)

    @property
    def is_high_load(self) -> bool:
        """Vehicle is in heavy braking or high lateral G apex load."""
        return (self.brake_input > 0.40) or (abs(self.lateral_g) > 1.20)

    @property
    def is_safe(self) -> bool:
        """Vehicle is stable in a straight line."""
        return (self.brake_input < 0.10) and (abs(self.lateral_g) < 0.80)

    def in_pressure_window(self, min_psi: float = 26.8, max_psi: float = 27.3) -> bool:
        """Check if all 4 tyre pressures are inside the optimal dry GT3 window."""
        return all(min_psi <= p <= max_psi for p in self.tyres_psi)


# ==============================================================================
# ABSTRACT BASE PROVIDER & IMPLEMENTATIONS
# ==============================================================================

class BaseTelemetryProvider(ABC):
    @abstractmethod
    def is_connected(self) -> bool:
        pass

    @abstractmethod
    def get_snapshot(self) -> TelemetrySnapshot:
        pass

    def close(self):
        pass


class MockTelemetryProvider(BaseTelemetryProvider):
    """
    Simulates changing telemetry for unit tests, desk development, and offline demos.
    """
    def __init__(self):
        self._start_time = time.time()
        self._fuel = 45.0
        self._fuel_per_lap = 3.2
        self._laps = 12
        self._total_laps = 30
        self._position = 4

    def is_connected(self) -> bool:
        return True

    def _mock_track_coords(self, norm_pos: float) -> tuple[float, float]:
        """Generates smooth closed-loop (X, Z) world coordinates in meters for mock circuit demos."""
        t = (norm_pos % 1.0) * 2.0 * math.pi
        x = 620.0 * math.cos(t) + 140.0 * math.cos(2.0 * t) - 60.0 * math.sin(3.0 * t)
        z = 380.0 * math.sin(t) - 90.0 * math.sin(2.0 * t)
        return round(x, 2), round(z, 2)

    def get_snapshot(self) -> TelemetrySnapshot:
        elapsed = time.time() - self._start_time
        # Simulate slight lap variations
        cur_fuel = max(5.0, self._fuel - (elapsed * 0.05))
        laps_left = cur_fuel / self._fuel_per_lap
        
        # Simulate gentle tyre warm up and pressure fluctuations
        psi = [27.1 + (0.05 * (i % 2)) for i in range(4)]
        temps = [86.0 + (1.2 * i) for i in range(4)]
        brakes = [460.0 + (10.0 * i) for i in range(4)]

        player_norm = round((elapsed % 108.0) / 108.0, 4)
        px, pz = self._mock_track_coords(player_norm)
        tx, tz = self._mock_track_coords(player_norm + 0.001)
        mock_heading = round(math.atan2(tx - px, tz - pz), 5)
        a1x, a1z = self._mock_track_coords(player_norm + 0.014)
        a2x, a2z = self._mock_track_coords(player_norm + 0.065)
        b1x, b1z = self._mock_track_coords(player_norm - 0.025)

        mock_cars = [
            {"car_id": 51, "race_number": 51, "is_player": False, "is_in_pit": False, "x": a2x, "z": a2z, "normalized_pos": round((player_norm + 0.065) % 1.0, 4), "position": 1, "gap_s": 5.8},
            {"car_id": 88, "race_number": 88, "is_player": False, "is_in_pit": False, "x": a1x, "z": a1z, "normalized_pos": round((player_norm + 0.014) % 1.0, 4), "position": 3, "gap_s": 1.2},
            {"car_id": 27, "race_number": 27, "is_player": True, "is_in_pit": False, "x": px, "z": pz, "normalized_pos": player_norm, "position": self._position},
            {"car_id": 14, "race_number": 14, "is_player": False, "is_in_pit": False, "x": b1x, "z": b1z, "normalized_pos": round((player_norm - 0.025) % 1.0, 4), "position": 5, "gap_s": 2.4},
        ]

        cur_ms = int((elapsed % 108.0) * 1000.0)
        cur_lap_str = format_lap_time_ms(cur_ms, min_ms=1) or "0:00.000"

        return TelemetrySnapshot(
            speed_kmh=225.0,
            gear=5,
            rpm=6800,
            fuel_liters=round(cur_fuel, 2),
            fuel_per_lap=self._fuel_per_lap,
            laps_remaining=round(laps_left, 1),
            tyres_psi=psi,
            tyres_temp=temps,
            brake_temps=brakes,
            brake_input=0.0,
            throttle_input=0.92,
            lateral_g=0.2,
            longitudinal_g=0.4,
            flag=0,
            completed_laps=self._laps + int(elapsed // 108.0),
            total_laps=self._total_laps,
            position=self._position,
            current_lap_time=cur_lap_str,
            last_lap_time="1:48.240",
            best_lap_time="1:47.900",
            car_model="Ferrari 296 GT3",
            track="monza",
            track_id="monza",
            is_live=True,
            is_in_pit=False,
            pit_window_status="OPEN",
            gap_ahead=1.2,
            gap_behind=2.4,
            road_temp=34.2,
            air_temp=24.8,
            normalized_car_position=player_norm,
            session_time_left_s=max(0.0, 2700.0 - elapsed),
            tc_level=3,
            abs_level=2,
            pit_limiter=False,
            is_mock=True,
            current_lap_ms=cur_ms,
            last_lap_ms=108240,
            best_lap_ms=107900,
            is_valid_lap=True,
            used_fuel=round(elapsed * 0.05, 2),
            session_type_id=2,
            distance_traveled=round(elapsed * 53.6, 1),
            track_length_m=5793.0,
            heading_rad=mock_heading,
            world_vel_x=round(62.5 * math.sin(mock_heading), 3),
            world_vel_z=round(62.5 * math.cos(mock_heading), 3),
            acc_status=2,
            steer_angle=round(0.08 * math.sin(elapsed * 0.5), 3),
            active_cars=len(mock_cars),
            car_damage=[0.0, 0.0, 0.0, 0.0, 0.0],
            track_grip_status=2,
            rain_intensity=0,
            cars=mock_cars,
            timestamp=time.time(),
        )


def load_acc_broadcast_config(config_path: Optional[Path] = None) -> Tuple[int, str, str]:
    """
    Reads ACC's `broadcasting.json` if present to discover UDP listener port & passwords.
    Falls back cleanly to port 9000 and default password `"asd"`.
    """
    default_port = 9000
    default_pw = "asd"
    default_cmd_pw = ""
    candidate = config_path or (
        Path.home() / "Documents" / "Assetto Corsa Competizione" / "Config" / "broadcasting.json"
    )
    if candidate.exists():
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8-sig"))
            port = int(raw.get("updListenerPort") or raw.get("udpListenerPort") or default_port)
            pw = str(raw.get("connectionPassword") if raw.get("connectionPassword") is not None else default_pw)
            cmd_pw = str(raw.get("commandPassword") or "")
            return port, pw, cmd_pw
        except Exception:
            pass
    return default_port, default_pw, default_cmd_pw


class ACCUdpBroadcastClient:
    """
    Non-blocking optional ACC Broadcasting UDP v4 listener (`127.0.0.1:9000`).
    Enriches `car_id` entries with official `race_number` (e.g., 46) and official `position`
    when ACC broadcasting is enabled, failing silently when UDP is disabled.
    """
    PROTOCOL_VERSION = 4
    OUTBOUND_REGISTER = 1
    OUTBOUND_REQUEST_ENTRY_LIST = 10
    INBOUND_REGISTRATION_RESULT = 1
    INBOUND_REALTIME_CAR_UPDATE = 3
    INBOUND_ENTRY_LIST_CAR = 6

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        password: Optional[str] = None,
        command_password: Optional[str] = None,
        auto_bind: bool = True,
    ):
        cfg_port, cfg_pw, cfg_cmd_pw = load_acc_broadcast_config()
        self.host: str = host
        self.port: int = int(port or cfg_port)
        self.password: str = cfg_pw if password is None else password
        self.command_password: str = cfg_cmd_pw if command_password is None else command_password
        self._sock: Optional[socket.socket] = None
        self._connection_id: Optional[int] = None
        self._last_register_ts: float = 0.0
        self._last_entry_req_ts: float = 0.0
        self.race_numbers: Dict[int, int] = {}
        self.positions: Dict[int, int] = {}
        self.laps: Dict[int, int] = {}
        self.car_locations: Dict[int, int] = {}
        self.spline_positions: Dict[int, float] = {}
        if auto_bind:
            self.ensure_socket()

    @staticmethod
    def _encode_str(val: str) -> bytes:
        b = (val or "").encode("utf-8")
        return struct.pack("<H", len(b)) + b

    def ensure_socket(self) -> bool:
        if self._sock is not None:
            return True
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
            self._sock = sock
            return True
        except Exception:
            self._sock = None
            return False

    def _send_register(self) -> None:
        if self._sock is None:
            return
        pkt = (
            struct.pack("<BB", self.OUTBOUND_REGISTER, self.PROTOCOL_VERSION)
            + self._encode_str("RaceEngAI")
            + self._encode_str(self.password)
            + struct.pack("<i", 250)
            + self._encode_str(self.command_password)
        )
        try:
            self._sock.sendto(pkt, (self.host, self.port))
        except Exception:
            pass

    def _send_entry_list_request(self) -> None:
        if self._sock is None or self._connection_id is None:
            return
        pkt = struct.pack("<Bi", self.OUTBOUND_REQUEST_ENTRY_LIST, int(self._connection_id))
        try:
            self._sock.sendto(pkt, (self.host, self.port))
        except Exception:
            pass

    def parse_packet(self, data: bytes) -> None:
        """Parses inbound ACC Broadcasting v4 binary packets safely."""
        if not data:
            return
        msg_type = data[0]
        if msg_type == self.INBOUND_REGISTRATION_RESULT:
            if len(data) >= 7:
                conn_id, success, _readonly = struct.unpack_from("<iBB", data, 1)
                if success:
                    self._connection_id = int(conn_id)
                    self._send_entry_list_request()
        elif msg_type == self.INBOUND_REALTIME_CAR_UPDATE:
            # Header + fields up to carLocation (19), position (22), splinePosition (28), laps (32)
            if len(data) >= 34:
                (car_idx,) = struct.unpack_from("<H", data, 1)
                (car_loc,) = struct.unpack_from("<B", data, 19)
                (pos,) = struct.unpack_from("<H", data, 22)
                (spline_pos,) = struct.unpack_from("<f", data, 28)
                (laps,) = struct.unpack_from("<H", data, 32)
                self.car_locations[int(car_idx)] = int(car_loc)
                if pos > 0:
                    self.positions[int(car_idx)] = int(pos)
                if math.isfinite(spline_pos) and 0.0 <= spline_pos <= 1.0:
                    self.spline_positions[int(car_idx)] = round(float(spline_pos), 4)
                self.laps[int(car_idx)] = int(laps)
        elif msg_type == self.INBOUND_ENTRY_LIST_CAR:
            if len(data) >= 6:
                car_idx, _model_type = struct.unpack_from("<HB", data, 1)
                offset = 4
                if offset + 2 > len(data):
                    return
                (team_len,) = struct.unpack_from("<H", data, offset)
                offset += 2 + team_len
                if offset + 4 > len(data):
                    return
                (race_num,) = struct.unpack_from("<i", data, offset)
                if race_num > 0:
                    self.race_numbers[int(car_idx)] = int(race_num)

    def poll(self) -> None:
        """Non-blocking UDP drain and periodic registration heartbeat."""
        if not self.ensure_socket() or self._sock is None:
            return
        now = time.time()
        if self._connection_id is None and (now - self._last_register_ts) > 5.0:
            self._last_register_ts = now
            self._send_register()
        elif self._connection_id is not None and (now - self._last_entry_req_ts) > 10.0:
            self._last_entry_req_ts = now
            self._send_entry_list_request()

        for _ in range(64):
            try:
                pkt, _addr = self._sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                break
            except Exception:
                break
            try:
                self.parse_packet(pkt)
            except Exception:
                continue

    def get_car_enrichment(self, car_id: int) -> dict:
        return {
            "race_number": self.race_numbers.get(car_id),
            "position": self.positions.get(car_id),
            "laps": self.laps.get(car_id),
            "car_location": self.car_locations.get(car_id),
            "spline_pos": self.spline_positions.get(car_id),
        }

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._connection_id = None


class LiveSharedMemoryProvider(BaseTelemetryProvider):
    """
    Reads native Assetto Corsa Competizione Shared Memory from Windows MMF.
    """
    PHYSICS_TAG = "Local\\acpmf_physics"
    GRAPHICS_TAG = "Local\\acpmf_graphics"
    STATIC_TAG = "Local\\acpmf_static"

    def __init__(self):
        self._mm_physics: Optional[mmap.mmap] = None
        self._mm_graphics: Optional[mmap.mmap] = None
        self._mm_static: Optional[mmap.mmap] = None
        self._active_prefix: str = "Local\\"
        self._udp_client: ACCUdpBroadcastClient = ACCUdpBroadcastClient(auto_bind=False)
        self._try_connect()

    def _try_connect(self) -> bool:
        if self._mm_physics and self._mm_graphics and self._mm_static:
            return True
        try:
            # Check if Windows shared memory was actually created by ACC using OpenFileMappingW (FILE_MAP_READ = 0x0004)
            FILE_MAP_READ = 0x0004
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenFileMappingW.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_wchar_p]
            kernel32.OpenFileMappingW.restype = ctypes.c_void_p
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_bool

            matched_prefix = None
            prefixes = ("Local\\", "", "Global\\")
            if self.PHYSICS_TAG != "Local\\acpmf_physics":
                # Respect monkeypatched PHYSICS_TAG in unit tests even when live ACC is running
                h_phys = kernel32.OpenFileMappingW(FILE_MAP_READ, False, self.PHYSICS_TAG)
                if not h_phys:
                    return False
                kernel32.CloseHandle(h_phys)
                prefixes = ("Local\\",)

            for prefix in prefixes:
                h_phys = kernel32.OpenFileMappingW(FILE_MAP_READ, False, f"{prefix}acpmf_physics")
                if not h_phys:
                    continue
                kernel32.CloseHandle(h_phys)

                h_graph = kernel32.OpenFileMappingW(FILE_MAP_READ, False, f"{prefix}acpmf_graphics")
                if not h_graph:
                    continue
                kernel32.CloseHandle(h_graph)

                h_static = kernel32.OpenFileMappingW(FILE_MAP_READ, False, f"{prefix}acpmf_static")
                if not h_static:
                    continue
                kernel32.CloseHandle(h_static)
                matched_prefix = prefix
                break

            if matched_prefix is None:
                return False

            self._active_prefix = matched_prefix
            self._mm_physics = mmap.mmap(-1, ctypes.sizeof(SPageFilePhysics), f"{matched_prefix}acpmf_physics", access=mmap.ACCESS_READ)
            try:
                self._mm_graphics = mmap.mmap(-1, ctypes.sizeof(SPageFileGraphic), f"{matched_prefix}acpmf_graphics", access=mmap.ACCESS_READ)
            except OSError:
                self._mm_graphics = mmap.mmap(-1, 1328, f"{matched_prefix}acpmf_graphics", access=mmap.ACCESS_READ)
            try:
                self._mm_static = mmap.mmap(-1, ctypes.sizeof(SPageFileStatic), f"{matched_prefix}acpmf_static", access=mmap.ACCESS_READ)
            except OSError:
                self._mm_static = mmap.mmap(-1, 512, f"{matched_prefix}acpmf_static", access=mmap.ACCESS_READ)
            return True
        except (FileNotFoundError, OSError, PermissionError, AttributeError):
            self.close()
            return False

    def is_connected(self) -> bool:
        return self._try_connect()

    def get_snapshot(self) -> TelemetrySnapshot:
        if not self._try_connect():
            # Return disconnected standby snapshot
            return TelemetrySnapshot(
                is_live=False,
                car_model="Waiting for ACC...",
                track="Not Connected",
                last_lap_time="--:--.---",
                best_lap_time="--:--.---"
            )

        try:
            physics = _read_struct_safe(SPageFilePhysics, self._mm_physics)
            graphics = _read_struct_safe(SPageFileGraphic, self._mm_graphics)
            static = _read_struct_safe(SPageFileStatic, self._mm_static)

            fuel_liters = float(physics.fuel)
            fuel_per_lap = float(graphics.fuelXLap) if 0.0 < float(graphics.fuelXLap) < 50.0 else 3.0
            laps_left = fuel_liters / max(0.1, fuel_per_lap)

            # Extract 4 tyre pressures and temps
            psi = [round(float(physics.wheelsPressure[i]), 2) for i in range(4)]
            core_temps = [round(float(physics.tyreCoreTemperature[i]), 1) for i in range(4)]
            brake_temps = [round(float(physics.brakeTemp[i]), 1) for i in range(4)]

            track_raw = str(static.track).split("\x00", 1)[0].strip()
            track_id = track_raw.lower()
            car_raw = str(static.carModel).split("\x00", 1)[0].strip()
            player_norm = max(0.0, min(1.0, round(float(graphics.normalizedCarPosition), 4)))
            active_count = max(0, min(60, int(graphics.activeCars)))
            player_id = int(graphics.playerCarID)

            udp_client = getattr(self, "_udp_client", None)
            if udp_client is not None:
                udp_client.poll()

            cars: List[dict] = []
            for idx in range(active_count):
                cid = int(graphics.carID[idx])
                coords = graphics.carCoordinates[idx]
                is_player = (cid == player_id)
                cx, cy, cz = float(coords[0]), float(coords[1]), float(coords[2])
                if not is_player and abs(cx) < 1e-4 and abs(cy) < 1e-4 and abs(cz) < 1e-4:
                    continue
                udp_info = udp_client.get_car_enrichment(cid) if udp_client is not None else {}
                udp_pos = udp_info.get("position")
                udp_loc = udp_info.get("car_location")
                if is_player:
                    is_in_pit = bool(graphics.isInPit or graphics.isInPitLane)
                    pit_source = "shared_memory"
                elif udp_loc is not None:
                    # ACC UDP CarLocation: 2=Pitlane, 3=PitEntry, 4=PitExit
                    is_in_pit = udp_loc in (2, 3, 4)
                    pit_source = "udp"
                else:
                    is_in_pit = False
                    pit_source = None
                car_entry: dict = {
                    "car_id": cid,
                    "race_number": udp_info.get("race_number"),
                    "is_player": is_player,
                    "is_in_pit": is_in_pit,
                    "pit_source": pit_source,
                    "x": round(cx, 2),
                    "z": round(cz, 2),
                    "normalized_pos": player_norm if is_player else udp_info.get("spline_pos"),
                    "position": udp_pos if udp_pos else (int(graphics.position) if is_player and int(graphics.position) > 0 else None),
                    "position_source": "udp" if udp_pos else ("shared_memory" if is_player else None),
                }
                cars.append(car_entry)

            is_live = bool(graphics.status in (1, 2, 3) or float(physics.speedKmh) > 0.5 or int(physics.rpm) > 100)
            cur_lap_str = format_acc_lap_time(
                graphics.iCurrentTime, graphics.currentTime, is_completed_lap=False, is_live=is_live
            )
            last_lap_str = format_acc_lap_time(
                graphics.iLastTime, graphics.lastTime, is_completed_lap=True, is_live=is_live
            )
            best_lap_str = format_acc_lap_time(
                graphics.iBestTime, graphics.bestTime, is_completed_lap=True, is_live=is_live
            )
            cur_ms = parse_lap_time_to_ms(cur_lap_str, min_ms=1) or 0
            last_ms = parse_lap_time_to_ms(last_lap_str, min_ms=MIN_COMPLETED_LAP_MS) or 0
            best_ms = parse_lap_time_to_ms(best_lap_str, min_ms=MIN_COMPLETED_LAP_MS) or 0

            gap_ahead_ms = abs(int(graphics.gapAhead))
            gap_behind_ms = abs(int(graphics.gapBehind))
            gap_ahead_s = round(gap_ahead_ms / 1000.0, 3) if 0 < gap_ahead_ms < 600_000 else 0.0
            gap_behind_s = round(gap_behind_ms / 1000.0, 3) if 0 < gap_behind_ms < 600_000 else 0.0

            last_sector_ms = int(graphics.lastSectorTime)
            if last_sector_ms <= 0 or last_sector_ms >= 1_800_000:
                last_sector_ms = 0

            spline_len = float(static.trackSPlineLength)
            if not (100.0 <= spline_len <= 50_000.0):
                spline_len = 0.0

            used_fuel_val = float(graphics.usedFuel)
            if not (0.0 <= used_fuel_val <= 500.0):
                used_fuel_val = 0.0

            penalty_t = float(graphics.penaltyTime)
            if not (0.0 <= penalty_t <= 600.0):
                penalty_t = 0.0

            dist_traveled = float(graphics.distanceTraveled)
            if not (0.0 <= dist_traveled <= 10_000_000.0):
                dist_traveled = 0.0

            raw_heading = float(physics.heading)
            heading_rad = round(raw_heading, 5) if math.isfinite(raw_heading) else None
            vel_x = round(float(physics.velocity[0]), 3) if math.isfinite(float(physics.velocity[0])) else 0.0
            vel_z = round(float(physics.velocity[2]), 3) if math.isfinite(float(physics.velocity[2])) else 0.0
            steer_val = round(float(physics.steerAngle), 4) if math.isfinite(float(physics.steerAngle)) else 0.0
            car_dmg = [
                round(float(physics.carDamage[i]), 1) if math.isfinite(float(physics.carDamage[i])) else 0.0
                for i in range(5)
            ]

            return TelemetrySnapshot(
                speed_kmh=round(float(physics.speedKmh), 1),
                gear=int(physics.gear) - 1,  # 0=R, 1=N, 2=1st
                rpm=int(physics.rpm),
                fuel_liters=round(fuel_liters, 2),
                fuel_per_lap=round(fuel_per_lap, 2),
                laps_remaining=round(laps_left, 1),
                tyres_psi=psi,
                tyres_temp=core_temps,
                brake_temps=brake_temps,
                brake_input=max(0.0, min(1.0, float(physics.brake))),
                throttle_input=max(0.0, min(1.0, round(float(physics.gas), 2))),
                lateral_g=float(physics.accG[0]),
                longitudinal_g=float(physics.accG[1]),
                flag=int(graphics.flag),
                completed_laps=max(0, int(graphics.completedLaps)),
                total_laps=max(0, int(graphics.numberOfLaps)),
                position=max(0, int(graphics.position)),
                current_lap_time=cur_lap_str,
                last_lap_time=last_lap_str,
                best_lap_time=best_lap_str,
                car_model=car_raw or "ACC Connected",
                track=track_raw or "ACC Menu",
                track_id=track_id,
                is_live=is_live,
                is_in_pit=bool(graphics.isInPit or graphics.isInPitLane),
                gap_ahead=gap_ahead_s,
                gap_behind=gap_behind_s,
                road_temp=round(float(physics.roadTemp), 1),
                air_temp=round(float(physics.airTemp), 1),
                normalized_car_position=player_norm,
                session_time_left_s=max(0.0, float(graphics.sessionTimeLeft)),
                tc_level=int(graphics.TC),
                abs_level=int(graphics.ABS),
                pit_limiter=bool(physics.pitLimiterOn),
                current_lap_ms=cur_ms,
                last_lap_ms=last_ms,
                best_lap_ms=best_ms,
                last_sector_time_ms=last_sector_ms,
                current_sector_index=max(0, int(graphics.currentSectorIndex)),
                is_valid_lap=bool(graphics.isValidLap) if graphics.status in (1, 2) else True,
                used_fuel=round(used_fuel_val, 3),
                session_type_id=int(graphics.session),
                penalty_time=round(penalty_t, 2),
                distance_traveled=round(dist_traveled, 1),
                track_length_m=round(spline_len, 1),
                heading_rad=heading_rad,
                world_vel_x=vel_x,
                world_vel_z=vel_z,
                acc_status=int(graphics.status),
                steer_angle=steer_val,
                active_cars=active_count,
                car_damage=car_dmg,
                track_grip_status=int(graphics.trackGripStatus),
                rain_intensity=int(graphics.rainIntensity),
                cars=cars,
                timestamp=time.time(),
            )
        except Exception:
            self.close()
            return TelemetrySnapshot(
                is_live=False,
                car_model="Waiting for ACC...",
                track="Not Connected",
                last_lap_time="--:--.---",
                best_lap_time="--:--.---",
            )

    def close(self):
        for mm in (self._mm_physics, self._mm_graphics, self._mm_static):
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._mm_physics = None
        self._mm_graphics = None
        self._mm_static = None
        udp_client = getattr(self, "_udp_client", None)
        if udp_client is not None:
            udp_client.close()


def create_telemetry_provider(config: AppConfig) -> BaseTelemetryProvider:
    """
    Factory function to instantiate either mock simulator or live shared memory provider.
    """
    if config.telemetry.mock_telemetry_enabled:
        return MockTelemetryProvider()
    return LiveSharedMemoryProvider()
