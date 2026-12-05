"""
ACC Live Proximity Spotter & Zero-Latency Pre-Cached Phrase Bank.
Transforms ACC world coordinates into player-local forward/right vectors
so "Car left" / "Car right" / "Three wide" / "Clear" are compass-invariant.
"""

import asyncio
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
import wave
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from src.audio_io import (
    RadioDSPFilter,
    SAFETY_LIMITER_PEAK,
    decode_mp3_bytes_to_pcm,
)
from src.config import (
    AppConfig,
    VALID_LOCAL_KOKORO_VOICES,
    get_active_voice_profile,
    get_spotter_cache_dir,
)
from src.telemetry import TelemetrySnapshot

logger = logging.getLogger("raceeng.spotter")


# Longitudinal & lateral proximity thresholds with Crew Chief-style hysteresis (meters)
ENTER_LONGITUDINAL_M = 4.4         # Enter overlap when longitudinally within +/-4.4m
LATERAL_MIN_M = 0.6                # Avoid self/duplicate center hits (<0.6m)
ENTER_LATERAL_MAX_M = 3.8          # Enter overlap when laterally within 0.6m..3.8m
EXIT_LONGITUDINAL_M = 5.4          # Keep active until longitudinally >5.4m away
EXIT_LATERAL_MAX_M = 4.8           # Keep active until laterally >4.8m away

# Backwards-compatible aliases
LONGITUDINAL_OVERLAP_MAX_M = ENTER_LONGITUDINAL_M
LATERAL_MIN_SEP_M = LATERAL_MIN_M
LATERAL_MAX_SEP_M = ENTER_LATERAL_MAX_M

# Dwell, cooldown, speed gate, and launch grace constants
ENTER_DEBOUNCE_MS = 180.0          # Require 180ms sustained overlap before calling side
CLEAR_DEBOUNCE_MS = 500.0          # Require 500ms clear before calling "Clear."
SIDE_RETRIGGER_COOLDOWN_S = 2.5    # Prevent rapid back-to-back calls on the same side
SPOTTER_MIN_SPEED_KMH = 40.0       # Suppress all spotter callouts below 40 km/h
LAUNCH_STANDSTILL_KMH = 5.0        # Threshold considered standing still on grid/pits
LAUNCH_GRACE_PERIOD_S = 4.0        # Suppress callouts for 4.0s after leaving standstill

# Warm Crew Chief spotter audio mix & cache bust version
SPOTTER_CACHE_VERSION = "v2"
SPOTTER_TTS_RATE = "+8%"
SPOTTER_VOLUME_SCALE = 0.85


def create_spotter_dsp_filter() -> RadioDSPFilter:
    """
    Returns a warmer, smoother Crew Chief-style vocal filter (~3.8 kHz low-pass,
    gentle presence boost, zero harsh static) so frequent spotter calls aren't fatiguing.
    """
    return RadioDSPFilter(
        bandpass_low=240,
        bandpass_high=3800,
        saturation_gain=1.10,
        static_gain=0.0,
        presence_boost_db=1.5,
        target_rms_dbfs=-15.5,
    )

SPOTTER_PHRASES: Dict[str, Dict[str, str]] = {
    "classic": {
        "car_left": "Car left.",
        "car_right": "Car right.",
        "three_wide": "Three wide.",
        "clear": "Clear.",
        "still_there": "Still there.",
        "hold_line": "Hold your line.",
    },
    "ultra_short": {
        "car_left": "Left!",
        "car_right": "Right!",
        "three_wide": "Middle!",
        "clear": "Clear!",
        "still_there": "Still there!",
        "hold_line": "Hold line!",
    },
}


def normalize_spotter_calls(val: Optional[str]) -> str:
    raw = str(val or "normal").strip().lower()
    if raw in ("calm", "normal", "chatty"):
        return raw
    return "normal"


def normalize_spotter_style(val: Optional[str]) -> str:
    raw = str(val or "classic").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in ("ultra_short", "ultrashort", "short"):
        return "ultra_short"
    return "classic"


def resolve_spotter_voice(config: AppConfig, *, local_tts=None) -> str:
    """Resolves UI spotter_voice setting cleanly against active engineer voice profile."""
    ui_cfg = getattr(config, "ui", None)
    raw = str(getattr(ui_cfg, "spotter_voice", "same") or "same").strip()
    if not raw or raw.lower() in ("same", "same as the engineer", "default", "engineer"):
        return get_active_voice_profile(config, local_tts=local_tts).voice_id
    return raw


def get_spotter_phrase_text(style: str, phrase_key: str) -> str:
    norm_style = normalize_spotter_style(style)
    bank = SPOTTER_PHRASES.get(norm_style, SPOTTER_PHRASES["classic"])
    return bank.get(phrase_key, SPOTTER_PHRASES["classic"].get(phrase_key, ""))


@dataclass
class SpotterCallout:
    state: str                 # "LEFT" | "RIGHT" | "THREE_WIDE" | "CLEAR"
    phrase_key: str            # "car_left" | "car_right" | "three_wide" | "clear" | "still_there" | "hold_line"
    text: str
    voice: str
    style: str
    calls_mode: str
    timestamp: float
    priority: int = 0


class SpotterEngine:
    """
    Compass-invariant ACC spotter state machine using live velocity / heading,
    ACC right-handed Y-up (X, Y, Z) local axes, hysteresis boxes, asymmetric dwell
    (180ms enter / 500ms clear), 2.5s per-side cooldown, 40 km/h speed gate, and
    4.0s race-start launch grace period.
    """

    def __init__(
        self,
        *,
        longitudinal_max_m: float = ENTER_LONGITUDINAL_M,
        exit_longitudinal_max_m: Optional[float] = None,
        lateral_min_m: float = LATERAL_MIN_M,
        lateral_max_m: float = ENTER_LATERAL_MAX_M,
        exit_lateral_max_m: Optional[float] = None,
        enter_debounce_ms: float = ENTER_DEBOUNCE_MS,
        clear_debounce_ms: float = CLEAR_DEBOUNCE_MS,
        debounce_ms: Optional[float] = None,
        side_cooldown_s: float = SIDE_RETRIGGER_COOLDOWN_S,
        min_speed_kmh: float = SPOTTER_MIN_SPEED_KMH,
        launch_standstill_kmh: float = LAUNCH_STANDSTILL_KMH,
        launch_grace_s: float = LAUNCH_GRACE_PERIOD_S,
        normal_still_there_s: float = 2.8,
        chatty_still_there_s: float = 1.8,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.longitudinal_max_m = float(longitudinal_max_m)
        self.exit_longitudinal_max_m = float(
            exit_longitudinal_max_m
            if exit_longitudinal_max_m is not None
            else max(EXIT_LONGITUDINAL_M, self.longitudinal_max_m + 1.0)
        )
        self.lateral_min_m = float(lateral_min_m)
        self.lateral_max_m = float(lateral_max_m)
        self.exit_lateral_max_m = float(
            exit_lateral_max_m
            if exit_lateral_max_m is not None
            else max(EXIT_LATERAL_MAX_M, self.lateral_max_m + 1.0)
        )
        if debounce_ms is not None:
            deb = max(0.0, float(debounce_ms))
            self.enter_debounce_ms = deb
            self.clear_debounce_ms = deb
        else:
            self.enter_debounce_ms = max(0.0, float(enter_debounce_ms))
            self.clear_debounce_ms = max(0.0, float(clear_debounce_ms))
        self.debounce_ms = self.enter_debounce_ms
        self.side_cooldown_s = max(0.0, float(side_cooldown_s))
        self.min_speed_kmh = max(0.0, float(min_speed_kmh))
        self.launch_standstill_kmh = max(0.0, float(launch_standstill_kmh))
        self.launch_grace_s = max(0.0, float(launch_grace_s))
        self.normal_still_there_s = float(normal_still_there_s)
        self.chatty_still_there_s = float(chatty_still_there_s)
        self._time_fn = time_fn

        self._lock = threading.Lock()
        self._confirmed_state: str = "CLEAR"
        self._pending_state: Optional[str] = None
        self._pending_since: float = 0.0
        self._state_entered_at: float = 0.0
        self._last_reminder_at: float = 0.0
        self._reminder_toggle: int = 0
        self._last_side_callout_at: Dict[str, float] = {}
        self._announced_overlap: bool = False
        self._saw_standstill: bool = False
        self._launch_time: Optional[float] = None
        self._prev_player_pos: Optional[Tuple[float, float]] = None
        self._last_fwd: Tuple[float, float] = (0.0, 1.0)

    @property
    def confirmed_state(self) -> str:
        with self._lock:
            return self._confirmed_state

    def _clear_tracking_unlocked(self) -> None:
        self._confirmed_state = "CLEAR"
        self._pending_state = None
        self._pending_since = 0.0
        self._state_entered_at = 0.0
        self._last_reminder_at = 0.0
        self._reminder_toggle = 0
        self._announced_overlap = False

    def reset(self) -> None:
        with self._lock:
            self._clear_tracking_unlocked()
            self._last_side_callout_at.clear()
            self._saw_standstill = False
            self._launch_time = None

    def _compute_local_axes_unlocked(
        self,
        snap: TelemetrySnapshot,
        px: float,
        pz: float,
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Computes player car's world-plane unit `(fwd_x, fwd_z)` and `(right_x, right_z)`
        vectors in ACC's right-handed Y-up `(X, Y, Z)` coordinate space (`X x Y = Z`).
        Prefers live velocity `(world_vel_x, world_vel_z)` when moving > 2 m/s, falling back
        to `heading_rad`, then position delta.
        """
        heading = getattr(snap, "heading_rad", None)
        vx = float(getattr(snap, "world_vel_x", 0.0) or 0.0)
        vz = float(getattr(snap, "world_vel_z", 0.0) or 0.0)
        v_norm = math.hypot(vx, vz)

        fwd_x: Optional[float] = None
        fwd_z: Optional[float] = None

        if v_norm > 2.0:
            fwd_x = vx / v_norm
            fwd_z = vz / v_norm
        elif heading is not None and math.isfinite(float(heading)):
            h = float(heading)
            fwd_x = math.sin(h)
            fwd_z = math.cos(h)
        elif self._prev_player_pos is not None:
            dpx = px - self._prev_player_pos[0]
            dpz = pz - self._prev_player_pos[1]
            dp_norm = math.hypot(dpx, dpz)
            if dp_norm >= 0.25:
                fwd_x = dpx / dp_norm
                fwd_z = dpz / dp_norm

        if fwd_x is None or fwd_z is None or math.hypot(fwd_x, fwd_z) < 1e-6:
            fwd_x, fwd_z = self._last_fwd
        else:
            norm = math.hypot(fwd_x, fwd_z)
            fwd_x, fwd_z = fwd_x / norm, fwd_z / norm
            self._last_fwd = (fwd_x, fwd_z)

        self._prev_player_pos = (px, pz)
        # In ACC right-handed (X, Y, Z) with +Y up: right = fwd x up = (-fwd_z, fwd_x).
        # Opponent physically on driver's LEFT -> rel_right < 0; RIGHT -> rel_right > 0.
        right_x = -fwd_z
        right_z = fwd_x
        return (fwd_x, fwd_z), (right_x, right_z)

    def detect_relative_cars(self, snap: TelemetrySnapshot) -> Tuple[str, List[dict]]:
        """
        Projects all active on-track opponent cars onto the player's local Forward and Right
        unit axes with enter/exit hysteresis. Returns `(raw_state, nearby_debug_list)`.
        """
        cars = list(getattr(snap, "cars", []) or [])
        if not cars:
            return "CLEAR", []

        player_car = None
        for car in cars:
            if isinstance(car, dict) and car.get("is_player"):
                player_car = car
                break
        if player_car is None:
            return "CLEAR", []

        try:
            px = float(player_car.get("x", 0.0))
            pz = float(player_car.get("z", 0.0))
        except (TypeError, ValueError):
            return "CLEAR", []
        if not (math.isfinite(px) and math.isfinite(pz)):
            return "CLEAR", []

        player_id = player_car.get("car_id")
        with self._lock:
            (fwd_x, fwd_z), (right_x, right_z) = self._compute_local_axes_unlocked(snap, px, pz)
            confirmed = self._confirmed_state

        left_active_now = confirmed in ("LEFT", "THREE_WIDE")
        right_active_now = confirmed in ("RIGHT", "THREE_WIDE")

        left_car = False
        right_car = False
        nearby: List[dict] = []

        for car in cars:
            if not isinstance(car, dict):
                continue
            if car.get("is_player"):
                continue
            if player_id is not None and car.get("car_id") == player_id:
                continue
            if car.get("is_in_pit"):
                continue

            try:
                ox = float(car.get("x", 0.0))
                oz = float(car.get("z", 0.0))
                oy_raw = car.get("y")
                oy = float(oy_raw) if oy_raw is not None else None
            except (TypeError, ValueError):
                continue

            if not (math.isfinite(ox) and math.isfinite(oz)):
                continue

            # Exclude invalid/uninitialized ACC car slot at exact world (0, 0, 0)
            if oy is not None:
                if abs(ox) < 1e-4 and abs(oy) < 1e-4 and abs(oz) < 1e-4:
                    continue
            elif abs(ox) < 1e-4 and abs(oz) < 1e-4 and math.hypot(px, pz) > 10.0:
                continue

            dx = ox - px
            dz = oz - pz
            rel_forward = dx * fwd_x + dz * fwd_z
            rel_right = dx * right_x + dz * right_z

            is_left_side = rel_right < 0.0
            lon_limit = (
                self.exit_longitudinal_max_m
                if (left_active_now if is_left_side else right_active_now)
                else self.longitudinal_max_m
            )
            lat_limit = (
                self.exit_lateral_max_m
                if (left_active_now if is_left_side else right_active_now)
                else self.lateral_max_m
            )

            if abs(rel_forward) <= lon_limit and (
                self.lateral_min_m < abs(rel_right) <= lat_limit
            ):
                side = "LEFT" if is_left_side else "RIGHT"
                if is_left_side:
                    left_car = True
                else:
                    right_car = True
                nearby.append({
                    "car_id": car.get("car_id"),
                    "side": side,
                    "rel_forward": round(rel_forward, 2),
                    "rel_right": round(rel_right, 2),
                })

        if left_car and right_car:
            raw_state = "THREE_WIDE"
        elif left_car:
            raw_state = "LEFT"
        elif right_car:
            raw_state = "RIGHT"
        else:
            raw_state = "CLEAR"

        return raw_state, nearby

    def evaluate(
        self,
        snap: TelemetrySnapshot,
        config: AppConfig,
        now: Optional[float] = None,
    ) -> Optional[SpotterCallout]:
        """
        Evaluates live telemetry and returns a SpotterCallout respecting speed gate (>=40 km/h),
        4.0s race-start grace period, asymmetric dwell (180ms enter / 500ms clear),
        and 2.5s per-side anti-spam cooldown.
        """
        ui_cfg = getattr(config, "ui", None)
        if ui_cfg is not None and not bool(getattr(ui_cfg, "spotter_enabled", True)):
            self.reset()
            return None

        pit_active = bool(getattr(snap, "is_in_pit", False) or getattr(snap, "is_in_pit_lane", False))
        if not getattr(snap, "is_live", False) or pit_active:
            self.reset()
            return None

        ts = float(self._time_fn() if now is None else now)
        speed = float(getattr(snap, "speed_kmh", 0.0) or 0.0)

        with self._lock:
            if speed < self.launch_standstill_kmh:
                self._saw_standstill = True
                self._launch_time = None
                self._clear_tracking_unlocked()
                return None

            if self._saw_standstill and self._launch_time is None:
                self._launch_time = ts

            if speed < self.min_speed_kmh:
                self._clear_tracking_unlocked()
                return None

            if self._launch_time is not None:
                if (ts - self._launch_time) < self.launch_grace_s:
                    self._clear_tracking_unlocked()
                    return None
                self._saw_standstill = False
                self._launch_time = None

        raw_state, _nearby = self.detect_relative_cars(snap)

        calls_mode = normalize_spotter_calls(getattr(ui_cfg, "spotter_calls", "normal") if ui_cfg else "normal")
        style_mode = normalize_spotter_style(getattr(ui_cfg, "spotter_style", "classic") if ui_cfg else "classic")
        voice = resolve_spotter_voice(config)

        phrase_key: Optional[str] = None
        emit_state: Optional[str] = None

        with self._lock:
            if raw_state != self._confirmed_state:
                if self._pending_state != raw_state:
                    self._pending_state = raw_state
                    self._pending_since = ts

                required_ms = self.clear_debounce_ms if raw_state == "CLEAR" else self.enter_debounce_ms
                elapsed_ms = (ts - self._pending_since) * 1000.0
                if elapsed_ms >= required_ms:
                    prev_state = self._confirmed_state
                    self._confirmed_state = raw_state
                    self._pending_state = None
                    self._state_entered_at = ts
                    self._last_reminder_at = ts
                    self._reminder_toggle = 0

                    if raw_state == "LEFT":
                        last_t = self._last_side_callout_at.get("LEFT", -1e9)
                        if (ts - last_t) >= self.side_cooldown_s:
                            phrase_key = "car_left"
                            emit_state = "LEFT"
                            self._last_side_callout_at["LEFT"] = ts
                            self._announced_overlap = True
                        else:
                            self._announced_overlap = False
                    elif raw_state == "RIGHT":
                        last_t = self._last_side_callout_at.get("RIGHT", -1e9)
                        if (ts - last_t) >= self.side_cooldown_s:
                            phrase_key = "car_right"
                            emit_state = "RIGHT"
                            self._last_side_callout_at["RIGHT"] = ts
                            self._announced_overlap = True
                        else:
                            self._announced_overlap = False
                    elif raw_state == "THREE_WIDE":
                        last_tw = self._last_side_callout_at.get("THREE_WIDE", -1e9)
                        if prev_state in ("LEFT", "RIGHT") or (ts - last_tw) >= self.side_cooldown_s:
                            phrase_key = "three_wide"
                            emit_state = "THREE_WIDE"
                            self._last_side_callout_at["THREE_WIDE"] = ts
                            self._last_side_callout_at["LEFT"] = ts
                            self._last_side_callout_at["RIGHT"] = ts
                            self._announced_overlap = True
                        else:
                            self._announced_overlap = False
                    elif raw_state == "CLEAR" and prev_state in ("LEFT", "RIGHT", "THREE_WIDE"):
                        was_announced = self._announced_overlap
                        self._announced_overlap = False
                        if was_announced and calls_mode in ("normal", "chatty"):
                            phrase_key = "clear"
                            emit_state = "CLEAR"
            else:
                self._pending_state = None
                if self._confirmed_state in ("LEFT", "RIGHT", "THREE_WIDE") and self._announced_overlap:
                    since_last = ts - self._last_reminder_at
                    if calls_mode == "normal" and since_last >= self.normal_still_there_s:
                        self._last_reminder_at = ts
                        phrase_key = "still_there"
                        emit_state = self._confirmed_state
                    elif calls_mode == "chatty" and since_last >= self.chatty_still_there_s:
                        self._last_reminder_at = ts
                        phrase_key = "still_there" if (self._reminder_toggle % 2 == 0) else "hold_line"
                        self._reminder_toggle += 1
                        emit_state = self._confirmed_state

        if not phrase_key or not emit_state:
            return None

        phrase_text = get_spotter_phrase_text(style_mode, phrase_key)
        return SpotterCallout(
            state=emit_state,
            phrase_key=phrase_key,
            text=phrase_text,
            voice=voice,
            style=style_mode,
            calls_mode=calls_mode,
            timestamp=ts,
            priority=0,
        )


class SpotterAudioCache:
    """
    Zero-latency pre-synthesized disk + RAM PCM cache for Spotter phrases
    stored in `<user_data_dir>/spotter_cache`.
    Versioned so updated speech rate / EQ cleanly busts stale cached clips.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        sample_rate: int = 24000,
        cache_version: str = SPOTTER_CACHE_VERSION,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else get_spotter_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate or 24000)
        self.cache_version = self._sanitize(cache_version or SPOTTER_CACHE_VERSION)
        self._lock = threading.Lock()
        self._ram_cache: Dict[Tuple[str, str, str, str], Tuple[np.ndarray, int]] = {}
        self._warming_keys: set[Tuple[str, str]] = set()

    @staticmethod
    def _sanitize(token: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(token or "default")).strip("_") or "default"

    @staticmethod
    def _trim_silence(pcm: np.ndarray, sample_rate: int, threshold: float = 0.008) -> np.ndarray:
        """Trims dead Edge-TTS leading/trailing padding so spotter speech onset is <30ms."""
        if pcm is None or len(pcm) == 0:
            return pcm
        nz = np.where(np.abs(pcm) > threshold)[0]
        if len(nz) == 0:
            return np.ascontiguousarray(pcm, dtype=np.float32)
        sr = max(8000, int(sample_rate or 24000))
        pre_pad = int(sr * 0.025)
        post_pad = int(sr * 0.050)
        start = max(0, int(nz[0]) - pre_pad)
        end = min(len(pcm), int(nz[-1]) + post_pad + 1)
        if start == 0 and end == len(pcm):
            return np.ascontiguousarray(pcm, dtype=np.float32)
        return np.ascontiguousarray(pcm[start:end], dtype=np.float32)

    def phrase_path(self, voice: str, style: str, phrase_key: str) -> Path:
        v = self._sanitize(voice)
        s = self._sanitize(normalize_spotter_style(style))
        k = self._sanitize(phrase_key)
        return self.cache_dir / f"{self.cache_version}__{v}__{s}__{k}.wav"

    def _read_wav_pcm(self, path: Path) -> Optional[Tuple[np.ndarray, int]]:
        if not path.exists():
            return None
        try:
            with wave.open(str(path), "rb") as wf:
                sr = int(wf.getframerate())
                n_ch = int(wf.getnchannels())
                sampwidth = int(wf.getsampwidth())
                frames = wf.readframes(wf.getnframes())
            if not frames:
                return None
            if sampwidth == 2:
                arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
            else:
                return None
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch)[:, 0]
            return self._trim_silence(np.ascontiguousarray(arr, dtype=np.float32), sr), sr
        except Exception:
            return None

    def save_wav_pcm(self, voice: str, style: str, phrase_key: str, pcm: np.ndarray, sample_rate: int) -> Path:
        target = self.phrase_path(voice, style, phrase_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        pcm_f = self._trim_silence(np.ascontiguousarray(pcm, dtype=np.float32), sample_rate)
        pcm16 = (np.clip(pcm_f, -1.0, 1.0) * 32767.0).astype(np.int16)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with wave.open(str(tmp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16.tobytes())
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

        cache_key = (self.cache_version, self._sanitize(voice), normalize_spotter_style(style), phrase_key)
        with self._lock:
            self._ram_cache[cache_key] = (pcm_f, int(sample_rate))
        return target

    def get_raw_pcm(self, voice: str, style: str, phrase_key: str) -> Optional[Tuple[np.ndarray, int]]:
        norm_style = normalize_spotter_style(style)
        cache_key = (self.cache_version, self._sanitize(voice), norm_style, phrase_key)
        with self._lock:
            hit = self._ram_cache.get(cache_key)
        if hit is not None:
            return hit

        disk_hit = self._read_wav_pcm(self.phrase_path(voice, norm_style, phrase_key))
        if disk_hit is not None:
            with self._lock:
                self._ram_cache[cache_key] = disk_hit
            return disk_hit
        return None

    def get_processed_pcm(
        self,
        phrase_key: str,
        voice: str,
        style: str,
        *,
        dsp: Optional[RadioDSPFilter] = None,
        radio_volume: float = 1.35,
        dsp_enabled: bool = True,
        volume_scale: float = SPOTTER_VOLUME_SCALE,
    ) -> Optional[Tuple[np.ndarray, int]]:
        raw = self.get_raw_pcm(voice, style, phrase_key)
        if raw is None:
            return None
        pcm, sr = raw
        if len(pcm) == 0:
            return None
        effective_vol = max(0.0, float(radio_volume) * float(volume_scale))
        active_dsp = dsp if dsp is not None else create_spotter_dsp_filter()
        if dsp_enabled and active_dsp is not None:
            processed = active_dsp.apply(pcm, sr, radio_volume=effective_vol)
        else:
            processed = np.clip(pcm * effective_vol, -SAFETY_LIMITER_PEAK, SAFETY_LIMITER_PEAK).astype(np.float32)
        return np.ascontiguousarray(processed, dtype=np.float32), sr

    async def warm_voice_style(
        self,
        tts,
        voice: str,
        style: str = "classic",
        rate: str = SPOTTER_TTS_RATE,
        phrase_keys: Optional[Iterable[str]] = None,
    ) -> int:
        """
        Pre-synthesizes any uncached spotter phrases into `spotter_cache/`
        at calm +8% pace so race-time callouts fire cleanly with zero radio static/beeps.
        """
        if tts is None:
            return 0
        norm_style = normalize_spotter_style(style)
        warm_pair = (self._sanitize(voice), norm_style)
        with self._lock:
            if warm_pair in self._warming_keys:
                return 0
            self._warming_keys.add(warm_pair)

        bank = SPOTTER_PHRASES.get(norm_style, SPOTTER_PHRASES["classic"])
        keys = list(phrase_keys) if phrase_keys is not None else list(bank.keys())
        warmed = 0
        try:
            for key in keys:
                if self.get_raw_pcm(voice, norm_style, key) is not None:
                    continue
                phrase = bank.get(key)
                if not phrase:
                    continue
                try:
                    if voice in VALID_LOCAL_KOKORO_VOICES and hasattr(tts, "local"):
                        speed_val = 1.08
                        try:
                            s = str(rate or "").strip()
                            if s.endswith("%"):
                                speed_val = max(0.8, min(1.5, 1.0 + float(s[:-1]) / 100.0))
                        except Exception:
                            speed_val = 1.08
                        pcm, src_sr = await tts.local.synthesize_to_pcm(
                            phrase,
                            voice=voice,
                            speaking_speed=speed_val,
                        )
                        if pcm is not None and len(pcm) > 0:
                            if src_sr != self.sample_rate and src_sr > 0:
                                new_len = max(1, int(round(len(pcm) * float(self.sample_rate) / float(src_sr))))
                                x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
                                x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
                                pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
                            await asyncio.to_thread(self.save_wav_pcm, voice, norm_style, key, pcm, self.sample_rate)
                            warmed += 1
                    else:
                        mp3_bytes = await tts._stream_edge_tts_mp3(phrase, voice, rate=rate)
                        if mp3_bytes:
                            pcm = await asyncio.to_thread(decode_mp3_bytes_to_pcm, mp3_bytes, self.sample_rate)
                            if pcm is not None and len(pcm) > 0:
                                await asyncio.to_thread(self.save_wav_pcm, voice, norm_style, key, pcm, self.sample_rate)
                                warmed += 1
                    await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    continue
            if warmed > 0:
                logger.info("[SPOTTER] Pre-cached %d phrases for voice=%s style=%s", warmed, voice, norm_style)
            return warmed
        finally:
            with self._lock:
                self._warming_keys.discard(warm_pair)
