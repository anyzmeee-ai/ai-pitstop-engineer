"""
ACC Shared Memory Telemetry Reader & Simulation Engine.
Direct Windows Memory-Mapped File (MMF) reader using ctypes & mmap.
"""

from abc import ABC, abstractmethod
import ctypes
from dataclasses import dataclass, field
import mmap
import time
from typing import List, Optional
from src.config import AppConfig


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
        ("splitTimes", ctypes.c_wchar * 15),
        ("isValidLap", ctypes.c_int),
        ("gapAhead", ctypes.c_float),
        ("gapBehind", ctypes.c_float),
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
    last_lap_time: str = "--:--.---"
    best_lap_time: str = "--:--.---"
    car_model: str = "Waiting for ACC..."
    track: str = "Not Connected"
    is_live: bool = False
    is_in_pit: bool = False
    pit_window_status: str = "STANDBY"
    gap_ahead: float = 0.0
    gap_behind: float = 0.0
    road_temp: float = 0.0
    air_temp: float = 0.0
    normalized_car_position: float = 0.0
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

    def get_snapshot(self) -> TelemetrySnapshot:
        elapsed = time.time() - self._start_time
        # Simulate slight lap variations
        cur_fuel = max(5.0, self._fuel - (elapsed * 0.05))
        laps_left = cur_fuel / self._fuel_per_lap
        
        # Simulate gentle tyre warm up and pressure fluctuations
        psi = [27.1 + (0.05 * (i % 2)) for i in range(4)]
        temps = [86.0 + (1.2 * i) for i in range(4)]
        brakes = [460.0 + (10.0 * i) for i in range(4)]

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
            lateral_g=0.2,
            longitudinal_g=0.4,
            flag=0,
            completed_laps=self._laps,
            total_laps=self._total_laps,
            position=self._position,
            last_lap_time="1:48.24",
            best_lap_time="1:47.90",
            car_model="Ferrari 296 GT3",
            track="monza",
            is_live=True,
            is_in_pit=False,
            pit_window_status="OPEN",
            gap_ahead=1.8,
            gap_behind=3.4,
            road_temp=34.2,
            air_temp=24.8,
            normalized_car_position=round((elapsed % 108.0) / 108.0, 4),
            timestamp=time.time(),
        )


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
            for prefix in ("Local\\", "", "Global\\"):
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
            self._mm_graphics = mmap.mmap(-1, ctypes.sizeof(SPageFileGraphic), f"{matched_prefix}acpmf_graphics", access=mmap.ACCESS_READ)
            self._mm_static = mmap.mmap(-1, ctypes.sizeof(SPageFileStatic), f"{matched_prefix}acpmf_static", access=mmap.ACCESS_READ)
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
            physics = SPageFilePhysics.from_buffer_copy(self._mm_physics)
            graphics = SPageFileGraphic.from_buffer_copy(self._mm_graphics)
            static = SPageFileStatic.from_buffer_copy(self._mm_static)

            fuel_liters = float(physics.fuel)
            fuel_per_lap = float(graphics.fuelXLap) if graphics.fuelXLap > 0.0 else 3.0
            laps_left = fuel_liters / max(0.1, fuel_per_lap)

            # Extract 4 tyre pressures and temps
            psi = [round(float(physics.wheelsPressure[i]), 2) for i in range(4)]
            core_temps = [round(float(physics.tyreCoreTemperature[i]), 1) for i in range(4)]
            brake_temps = [round(float(physics.brakeTemp[i]), 1) for i in range(4)]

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
                brake_input=float(physics.brake),
                throttle_input=round(float(physics.gas), 2),
                lateral_g=float(physics.accG[0]),
                longitudinal_g=float(physics.accG[1]),
                flag=int(graphics.flag),
                completed_laps=int(graphics.completedLaps),
                total_laps=int(graphics.numberOfLaps),
                position=int(graphics.position),
                last_lap_time=str(graphics.lastTime) or "--:--.---",
                best_lap_time=str(graphics.bestTime) or "--:--.---",
                car_model=str(static.carModel).strip("\x00 ").strip() or "ACC Connected",
                track=str(static.track).strip("\x00 ").strip() or "ACC Menu",
                is_live=bool(graphics.status in (1, 2, 3) or float(physics.speedKmh) > 0.5 or int(physics.rpm) > 100),
                is_in_pit=bool(graphics.isInPit or graphics.isInPitLane),
                gap_ahead=float(graphics.gapAhead),
                gap_behind=float(graphics.gapBehind),
                road_temp=round(float(physics.roadTemp), 1),
                air_temp=round(float(physics.airTemp), 1),
                normalized_car_position=max(0.0, min(1.0, round(float(graphics.normalizedCarPosition), 4))),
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


def create_telemetry_provider(config: AppConfig) -> BaseTelemetryProvider:
    """
    Factory function to instantiate either mock simulator or live shared memory provider.
    """
    if config.telemetry.mock_telemetry_enabled:
        return MockTelemetryProvider()
    return LiveSharedMemoryProvider()
