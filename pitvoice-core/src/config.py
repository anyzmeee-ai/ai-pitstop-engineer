"""
RaceEng AI: Configuration Loader, Persistent Path Resolver & Atomic Storage Helpers.
"""

from dataclasses import dataclass, field, fields
import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Dict, List, Optional, Tuple
import yaml
from dotenv import load_dotenv


def atomic_write_text(target: Path, content: str, encoding: str = "utf-8") -> None:
    """Writes text atomically via a same-directory temp file + flush/fsync + os.replace."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp_path, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def get_bundle_dir() -> Path:
    """Returns read-only bundle root (sys._MEIPASS when frozen, else repository root)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent.parent


def get_core_bundle_dir() -> Path:
    """Returns read-only pitvoice-core directory inside bundle or repo."""
    bundle_core = get_bundle_dir() / "pitvoice-core"
    if bundle_core.exists():
        return bundle_core
    return Path(__file__).resolve().parent.parent


def is_persistent_user_data_mode() -> bool:
    """Returns True when frozen (.exe) or explicitly redirected via PITVOICE_DATA_DIR."""
    return bool(getattr(sys, "frozen", False) or os.environ.get("PITVOICE_DATA_DIR"))


def get_user_data_dir() -> Path:
    """
    Returns writable persistent directory:
      - PITVOICE_DATA_DIR override if set
      - %APPDATA%\\PitVoice on Windows when frozen
      - Local repo root in dev mode
    """
    env_override = (os.environ.get("PITVOICE_DATA_DIR") or "").strip()
    if env_override:
        p = Path(env_override).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    if getattr(sys, "frozen", False):
        if os.name == "nt":
            base = Path(os.environ.get("APPDATA") or Path.home())
        else:
            base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
        user_dir = base / "PitVoice"
        user_dir.mkdir(parents=True, exist_ok=True)
        return user_dir

    return get_bundle_dir()


def _get_bundled_default_config_path() -> Path:
    core_cfg = get_core_bundle_dir() / "config.yaml"
    if core_cfg.exists():
        return core_cfg
    root_cfg = get_bundle_dir() / "config.yaml"
    if root_cfg.exists():
        return root_cfg
    return core_cfg


def get_config_path() -> Path:
    """
    Resolves persistent config.yaml path.
    In frozen mode (or PITVOICE_DATA_DIR), seeds %APPDATA%\\PitVoice\\config.yaml from
    the bundled default config.yaml if it does not exist yet.
    """
    bundled_cfg = _get_bundled_default_config_path()
    if is_persistent_user_data_mode():
        user_cfg = get_user_data_dir() / "config.yaml"
        if not user_cfg.exists():
            user_cfg.parent.mkdir(parents=True, exist_ok=True)
            if bundled_cfg.exists():
                try:
                    atomic_write_text(user_cfg, bundled_cfg.read_text(encoding="utf-8"))
                except Exception:
                    shutil.copy2(bundled_cfg, user_cfg)
            else:
                save_config(AppConfig(), str(user_cfg))
        return user_cfg
    return bundled_cfg


def get_overlay_layout_path() -> Path:
    """Returns persistent path for overlay_layout.json."""
    if is_persistent_user_data_mode():
        p = get_user_data_dir() / "overlay_layout.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return get_bundle_dir() / "overlay_layout.json"


def get_tracks_dir() -> Path:
    """
    Returns persistent tracks/ directory, seeding any pre-bundled tracks/*.json
    when missing in frozen mode or PITVOICE_DATA_DIR without overwriting user files.
    """
    tracks_dir = get_user_data_dir() / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    if is_persistent_user_data_mode():
        seed_sources = [get_bundle_dir() / "tracks"]
        if getattr(sys, "frozen", False):
            seed_sources.append(Path(sys.executable).resolve().parent / "tracks")
        for src_dir in seed_sources:
            if src_dir.exists() and src_dir.resolve() != tracks_dir.resolve():
                for track_file in src_dir.glob("*.json"):
                    dst = tracks_dir / track_file.name
                    if not dst.exists():
                        try:
                            atomic_write_text(dst, track_file.read_text(encoding="utf-8"))
                        except Exception:
                            pass
    return tracks_dir


def get_sessions_dir() -> Path:
    """Returns persistent sessions/ export directory."""
    sessions_dir = get_user_data_dir() / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    return sessions_dir


def get_crash_log_path() -> Path:
    """Returns persistent pitvoice_crash.log path inside user data directory."""
    return get_user_data_dir() / "pitvoice_crash.log"


def load_app_env_files() -> None:
    """
    Loads .env files in priority order without overriding OS process env vars:
      1. Executable directory .env (when frozen)
      2. Persistent user data dir .env (%APPDATA%\\PitVoice\\.env)
      3. Bundled core / bundle root .env
      4. CWD default dotenv lookup
    """
    candidates: List[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / ".env")
    candidates.append(get_user_data_dir() / ".env")
    candidates.append(get_core_bundle_dir() / ".env")
    candidates.append(get_bundle_dir() / ".env")

    seen = set()
    for env_path in candidates:
        try:
            resolved = env_path.resolve()
        except Exception:
            resolved = env_path
        if resolved in seen:
            continue
        seen.add(resolved)
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
    load_dotenv(override=False)


def save_env_key(env_key: str, value: str, target_dir: Optional[Path] = None) -> Optional[Path]:
    """Persists an env var cleanly to .env using atomic writes."""
    if not env_key:
        return None
    val_str = str(value or "").strip()
    os.environ[env_key] = val_str

    dest_dir = Path(target_dir) if target_dir is not None else get_user_data_dir()
    env_path = dest_dir / ".env"
    lines: List[str] = []
    if env_path.exists():
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except Exception:
            lines = []

    updated = False
    new_lines: List[str] = []
    prefix = f"{env_key}="
    for line in lines:
        if line.strip().startswith(prefix):
            new_lines.append(f"{env_key}={val_str}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{env_key}={val_str}")

    atomic_write_text(env_path, "\n".join(new_lines) + "\n")
    return env_path


@dataclass
class AppSettings:
    name: str = "RaceEng AI"
    language: str = "en"  # "en" or "id"
    log_level: str = "INFO"
    intro_enabled: bool = True
    intro_sound_enabled: bool = True


@dataclass
class TelemetryConfig:
    poll_rate_hz: int = 30
    acc_shared_memory_dir: str = ""
    mock_telemetry_enabled: bool = False
    gt3_dry_window_min_psi: float = 26.8
    gt3_dry_window_max_psi: float = 27.3


@dataclass
class SafetyGuardConfig:
    enabled: bool = True
    brake_threshold: float = 0.40
    lateral_g_threshold: float = 1.20
    stability_duration_ms: int = 500


@dataclass
class ProactiveWatcherConfig:
    enabled: bool = True
    eval_interval_ms: int = 500
    low_fuel_warning_laps: float = 3.0
    critical_fuel_laps: float = 1.5
    routine_alert_cooldown_s: int = 90
    pit_window_alerts_enabled: bool = True
    yellow_flag_alerts_enabled: bool = True


@dataclass
class InputConfig:
    backend: str = "auto"  # "auto", "pygame", or "xinput"
    device_index: int = 0
    device_name_pattern: str = ""
    mode: str = "single"  # "single", "chord", or "long_press"
    ptt_button_index: int = 0
    ptt_chord_buttons: List[int] = field(default_factory=lambda: [0, 1])
    long_press_duration_ms: int = 250
    keyboard_fallback_enabled: bool = True
    keyboard_ptt_key: str = "space"
    keyboard_fallback_vk: int = 0x20
    binding_code: str = "Space"
    binding_label: str = "Space (Default)"

    def __post_init__(self) -> None:
        self.backend = (self.backend or "auto").strip().lower()
        if self.backend not in ("auto", "pygame", "xinput"):
            self.backend = "auto"
        if isinstance(self.keyboard_fallback_vk, str):
            try:
                self.keyboard_fallback_vk = int(self.keyboard_fallback_vk, 0)
            except ValueError:
                self.keyboard_fallback_vk = 0x20
        elif self.keyboard_fallback_vk is None:
            self.keyboard_fallback_vk = 0x20
        else:
            self.keyboard_fallback_vk = int(self.keyboard_fallback_vk)


DEFAULT_DUCKING_PROCESSES: Tuple[str, ...] = (
    "AC2-Win64-Shipping.exe",
    "acc.exe",
    "AssettoCorsaCompetizione.exe",
)


def _normalize_process_list(raw) -> List[str]:
    if raw is None:
        return list(DEFAULT_DUCKING_PROCESSES)
    if isinstance(raw, str):
        items = [p.strip() for p in raw.split(",")]
    elif isinstance(raw, (list, tuple, set)):
        items = [str(p).strip() for p in raw]
    else:
        return list(DEFAULT_DUCKING_PROCESSES)
    cleaned: List[str] = []
    seen = set()
    for p in items:
        if p and p.lower() not in seen:
            seen.add(p.lower())
            cleaned.append(p)
    return cleaned or list(DEFAULT_DUCKING_PROCESSES)


@dataclass
class AudioConfig:
    input_device_index: Optional[int] = None
    output_device_index: Optional[int] = None
    input_device_name: str = "System default"
    output_device_name: str = "System default"
    recording_sample_rate: int = 16000
    playback_sample_rate: int = 24000
    min_speech_duration_s: float = 0.4
    radio_volume: float = 1.35
    beep_volume: float = 1.00
    ducking_enabled: bool = True
    ducking_level: float = 0.25
    ducking_processes: List[str] = field(default_factory=lambda: list(DEFAULT_DUCKING_PROCESSES))

    def __post_init__(self):
        try:
            self.radio_volume = max(0.0, min(2.0, float(self.radio_volume)))
        except (TypeError, ValueError):
            self.radio_volume = 1.35
        try:
            self.beep_volume = max(0.0, min(1.5, float(self.beep_volume)))
        except (TypeError, ValueError):
            self.beep_volume = 1.00
        self.ducking_enabled = _as_bool(self.ducking_enabled, True)
        try:
            self.ducking_level = max(0.10, min(0.80, float(self.ducking_level)))
        except (TypeError, ValueError):
            self.ducking_level = 0.25
        self.ducking_processes = _normalize_process_list(self.ducking_processes)


@dataclass
class DuckingConfig:
    enabled: bool = True
    target_process: str = "AC2-Win64-Shipping.exe"
    target_processes: Optional[List[str]] = None
    duck_volume: float = 0.25
    ramp_down_ms: int = 50
    ramp_up_ms: int = 350
    release_hold_ms: int = 150
    watchdog_timeout_s: float = 25.0


@dataclass
class DSPConfig:
    enabled: bool = True
    bandpass_low_hz: int = 300
    bandpass_high_hz: int = 4200
    saturation_gain: float = 1.35
    mic_clicks_enabled: bool = True
    radio_static_gain: float = 0.003


@dataclass
class AIConfig:
    groq_stt_model: str = "whisper-large-v3-turbo"
    groq_llm_model: str = "llama-3.3-70b-versatile"
    tts_voice_en: str = "en-GB-RyanNeural"
    tts_voice_id: str = "id-ID-ArdiNeural"
    max_tokens: int = 80
    temperature: float = 0.3
    history_max_turns: int = 4
    history_timeout_s: int = 120
    groq_api_key: Optional[str] = None


@dataclass
class OverlayConfig:
    enabled: bool = False
    profile: str = "Race"


@dataclass
class PhoneCompanionConfig:
    enabled: bool = False
    port: int = 8765


@dataclass
class UIConfig:
    driver_name: str = "Zidane"
    engineer_name: str = "Alex"
    speaking_speed: float = 1.05
    radio_volume: int = 120
    opponent_naming: str = "car_position"
    startup_greeting: bool = False
    ai_provider: str = "groq"
    use_ai: bool = True
    stt_profile: str = "fast"
    spotter_enabled: bool = True
    spotter_calls: str = "normal"
    spotter_style: str = "classic"
    spotter_voice: str = "same"


@dataclass
class AppConfig:
    app: AppSettings = field(default_factory=AppSettings)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    safety_guard: SafetyGuardConfig = field(default_factory=SafetyGuardConfig)
    proactive_watcher: ProactiveWatcherConfig = field(default_factory=ProactiveWatcherConfig)
    input: InputConfig = field(default_factory=InputConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    ducking: DuckingConfig = field(default_factory=DuckingConfig)
    dsp: DSPConfig = field(default_factory=DSPConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    phone_companion: PhoneCompanionConfig = field(default_factory=PhoneCompanionConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    _config_path: Optional[str] = field(default=None, repr=False, compare=False)


def _as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return bool(value)


def _deep_merge_dicts(defaults: Dict, user_data: Dict) -> Dict:
    """Deep-merges defaults with user_data without overwriting saved user values."""
    merged = dict(defaults) if isinstance(defaults, dict) else {}
    if not isinstance(user_data, dict):
        return merged
    for key, val in user_data.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], val)
        else:
            merged[key] = val
    return merged


def _safe_dataclass_init(cls, data: Dict):
    valid_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in (data or {}).items() if k in valid_names}
    return cls(**filtered)


def _load_bundled_defaults_dict() -> Dict:
    bundled = _get_bundled_default_config_path()
    if bundled.exists():
        try:
            loaded = yaml.safe_load(bundled.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
    return {}


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Loads application configuration from persistent config.yaml and prioritized .env files.
    Missing schema keys from bundled defaults are deep-merged safely without overwriting saved user values.
    """
    load_app_env_files()
    api_key = os.getenv("GROQ_API_KEY")

    if config_path:
        path = Path(config_path)
        if not path.is_absolute() and not path.exists():
            candidate = get_core_bundle_dir() / config_path
            if candidate.exists():
                path = candidate
    else:
        path = get_config_path()

    user_dict: Dict = {}
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                user_dict = loaded
        except Exception:
            user_dict = {}

    defaults_dict = _load_bundled_defaults_dict()
    cfg_dict = _deep_merge_dicts(defaults_dict, user_dict) if defaults_dict else user_dict

    app_data = cfg_dict.get("app", {}) or {}
    telemetry_data = cfg_dict.get("telemetry", {}) or {}
    safety_data = cfg_dict.get("safety_guard", {}) or {}
    watcher_data = cfg_dict.get("proactive_watcher", {}) or {}
    input_data = cfg_dict.get("input", {}) or {}
    audio_data = cfg_dict.get("audio", {}) or {}
    ducking_data = cfg_dict.get("ducking", {}) or {}
    dsp_data = cfg_dict.get("dsp", {}) or {}
    ai_data = cfg_dict.get("ai", {}) or {}
    overlay_data = cfg_dict.get("overlay", {}) or {}
    phone_data = cfg_dict.get("phone_companion", {}) or {}
    ui_data = cfg_dict.get("ui", {}) or {}

    app_settings = AppSettings(
        name=str(app_data.get("name", "RaceEng AI") or "RaceEng AI"),
        language=str(app_data.get("language", "en") or "en"),
        log_level=str(app_data.get("log_level", "INFO") or "INFO"),
        intro_enabled=_as_bool(app_data.get("intro_enabled"), True),
        intro_sound_enabled=_as_bool(app_data.get("intro_sound_enabled"), True),
    )

    ai_config = AIConfig(
        groq_stt_model=ai_data.get("groq_stt_model", "whisper-large-v3-turbo"),
        groq_llm_model=ai_data.get("groq_llm_model", "llama-3.3-70b-versatile"),
        tts_voice_en=ai_data.get("tts_voice_en", "en-GB-RyanNeural"),
        tts_voice_id=ai_data.get("tts_voice_id", "id-ID-ArdiNeural"),
        max_tokens=int(ai_data.get("max_tokens", 80) or 80),
        temperature=float(ai_data.get("temperature", 0.3) if ai_data.get("temperature") is not None else 0.3),
        history_max_turns=int(ai_data.get("history_max_turns", 4) or 4),
        history_timeout_s=int(ai_data.get("history_timeout_s", 120) or 120),
        groq_api_key=api_key or ai_data.get("groq_api_key"),
    )

    resolved_cfg_path = str(path.resolve()) if (path.exists() or config_path is None or config_path != "config.yaml") else None

    audio_cfg = _safe_dataclass_init(AudioConfig, audio_data)
    ducking_cfg = _safe_dataclass_init(DuckingConfig, ducking_data)

    user_audio = (user_dict.get("audio") or {}) if isinstance(user_dict, dict) else {}
    user_duck = (user_dict.get("ducking") or {}) if isinstance(user_dict, dict) else {}
    user_ui = (user_dict.get("ui") or {}) if isinstance(user_dict, dict) else {}

    # Reconcile legacy `ducking.*` with unified `audio.ducking_*` cleanly
    if "ducking_enabled" in user_audio:
        ducking_cfg.enabled = audio_cfg.ducking_enabled
    elif "enabled" in user_duck:
        audio_cfg.ducking_enabled = _as_bool(ducking_cfg.enabled, True)
    else:
        ducking_cfg.enabled = audio_cfg.ducking_enabled

    if "ducking_level" in user_audio:
        ducking_cfg.duck_volume = audio_cfg.ducking_level
    elif "duck_volume" in user_duck:
        audio_cfg.ducking_level = max(0.0, min(1.0, float(ducking_cfg.duck_volume)))
    else:
        ducking_cfg.duck_volume = audio_cfg.ducking_level

    if "ducking_processes" in user_audio:
        ducking_cfg.target_processes = list(audio_cfg.ducking_processes)
        if ducking_cfg.target_processes:
            ducking_cfg.target_process = ducking_cfg.target_processes[0]
    elif "target_process" in user_duck and ducking_cfg.target_process:
        if ducking_cfg.target_process.lower() in {p.lower() for p in DEFAULT_DUCKING_PROCESSES}:
            merged_procs = list(DEFAULT_DUCKING_PROCESSES)
        else:
            merged_procs = [ducking_cfg.target_process]
        ducking_cfg.target_processes = merged_procs
        audio_cfg.ducking_processes = list(merged_procs)
    else:
        ducking_cfg.target_processes = list(audio_cfg.ducking_processes)

    # Reconcile `audio.radio_volume` (0.5..2.0 float) and `ui.radio_volume` (int %)
    if "radio_volume" in user_ui and "radio_volume" not in user_audio:
        raw_ui_vol = int(user_ui["radio_volume"])
        audio_cfg.radio_volume = round(max(0.0, min(2.0, raw_ui_vol / 100.0)), 2)
        ui_radio_vol = raw_ui_vol
    elif "radio_volume" in user_audio and "radio_volume" not in user_ui:
        ui_radio_vol = int(round(audio_cfg.radio_volume * 100))
    else:
        ui_radio_vol = int(ui_data.get("radio_volume", round(audio_cfg.radio_volume * 100)) if ui_data.get("radio_volume") is not None else round(audio_cfg.radio_volume * 100))
        audio_cfg.radio_volume = round(max(0.0, min(2.0, ui_radio_vol / 100.0)), 2)

    return AppConfig(
        app=app_settings,
        telemetry=_safe_dataclass_init(TelemetryConfig, telemetry_data),
        safety_guard=_safe_dataclass_init(SafetyGuardConfig, safety_data),
        proactive_watcher=_safe_dataclass_init(ProactiveWatcherConfig, watcher_data),
        input=_safe_dataclass_init(InputConfig, input_data),
        audio=audio_cfg,
        ducking=ducking_cfg,
        dsp=_safe_dataclass_init(DSPConfig, dsp_data),
        ai=ai_config,
        overlay=OverlayConfig(
            enabled=_as_bool(overlay_data.get("enabled"), False),
            profile=str(overlay_data.get("profile", "Race") or "Race"),
        ),
        phone_companion=PhoneCompanionConfig(
            enabled=_as_bool(phone_data.get("enabled"), False),
            port=int(phone_data.get("port", 8765) or 8765),
        ),
        ui=UIConfig(
            driver_name=str(ui_data.get("driver_name", "Zidane") or "Zidane"),
            engineer_name=str(ui_data.get("engineer_name", "Alex") or "Alex"),
            speaking_speed=float(ui_data.get("speaking_speed", 1.05) or 1.05),
            radio_volume=ui_radio_vol,
            opponent_naming=str(ui_data.get("opponent_naming", "car_position") or "car_position"),
            startup_greeting=_as_bool(ui_data.get("startup_greeting"), False),
            ai_provider=str(ui_data.get("ai_provider", "groq") or "groq"),
            use_ai=_as_bool(ui_data.get("use_ai"), True),
            stt_profile=str(ui_data.get("stt_profile", "fast") or "fast"),
            spotter_enabled=_as_bool(ui_data.get("spotter_enabled"), True),
            spotter_calls=str(ui_data.get("spotter_calls", "normal") or "normal"),
            spotter_style=str(ui_data.get("spotter_style", "classic") or "classic"),
            spotter_voice=str(ui_data.get("spotter_voice", "same") or "same"),
        ),
        _config_path=resolved_cfg_path,
    )


def save_config(config: AppConfig, config_path: Optional[str] = None):
    """
    Saves application configuration atomically back to YAML file, preserving existing
    sections and keys on disk without resetting input, overlay, or phone_companion fields.
    """
    raw_target = config_path or getattr(config, "_config_path", None)
    if raw_target:
        path = Path(raw_target)
        if not path.is_absolute() and not path.exists():
            path = get_core_bundle_dir() / raw_target
    else:
        path = get_config_path()

    existing: dict = {}
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    def _merge(section: str, updates: dict) -> dict:
        base = existing.get(section)
        merged = dict(base) if isinstance(base, dict) else {}
        merged.update(updates)
        return merged

    data = {
        **{k: v for k, v in existing.items() if k not in (
            "app", "telemetry", "safety_guard", "proactive_watcher",
            "input", "audio", "ducking", "dsp", "ai", "overlay", "phone_companion", "ui"
        )},
        "app": _merge("app", {
            "name": config.app.name,
            "language": config.app.language,
            "log_level": config.app.log_level,
            "intro_enabled": bool(config.app.intro_enabled),
            "intro_sound_enabled": bool(config.app.intro_sound_enabled),
        }),
        "telemetry": _merge("telemetry", {
            "poll_rate_hz": int(config.telemetry.poll_rate_hz),
            "acc_shared_memory_dir": config.telemetry.acc_shared_memory_dir,
            "mock_telemetry_enabled": bool(config.telemetry.mock_telemetry_enabled),
            "gt3_dry_window_min_psi": float(config.telemetry.gt3_dry_window_min_psi),
            "gt3_dry_window_max_psi": float(config.telemetry.gt3_dry_window_max_psi),
        }),
        "safety_guard": _merge("safety_guard", {
            "enabled": bool(config.safety_guard.enabled),
            "brake_threshold": float(config.safety_guard.brake_threshold),
            "lateral_g_threshold": float(config.safety_guard.lateral_g_threshold),
            "stability_duration_ms": int(config.safety_guard.stability_duration_ms),
        }),
        "proactive_watcher": _merge("proactive_watcher", {
            "enabled": bool(config.proactive_watcher.enabled),
            "eval_interval_ms": int(config.proactive_watcher.eval_interval_ms),
            "low_fuel_warning_laps": float(config.proactive_watcher.low_fuel_warning_laps),
            "critical_fuel_laps": float(config.proactive_watcher.critical_fuel_laps),
            "routine_alert_cooldown_s": int(config.proactive_watcher.routine_alert_cooldown_s),
            "pit_window_alerts_enabled": bool(config.proactive_watcher.pit_window_alerts_enabled),
            "yellow_flag_alerts_enabled": bool(config.proactive_watcher.yellow_flag_alerts_enabled),
        }),
        "input": _merge("input", {
            "backend": config.input.backend,
            "device_index": int(config.input.device_index),
            "device_name_pattern": config.input.device_name_pattern,
            "mode": config.input.mode,
            "ptt_button_index": int(config.input.ptt_button_index),
            "ptt_chord_buttons": list(config.input.ptt_chord_buttons),
            "long_press_duration_ms": int(config.input.long_press_duration_ms),
            "keyboard_fallback_enabled": bool(config.input.keyboard_fallback_enabled),
            "keyboard_ptt_key": config.input.keyboard_ptt_key,
            "keyboard_fallback_vk": int(config.input.keyboard_fallback_vk),
            "binding_code": config.input.binding_code,
            "binding_label": config.input.binding_label,
        }),
        "audio": _merge("audio", {
            "input_device_index": config.audio.input_device_index,
            "output_device_index": config.audio.output_device_index,
            "input_device_name": config.audio.input_device_name,
            "output_device_name": config.audio.output_device_name,
            "recording_sample_rate": int(config.audio.recording_sample_rate),
            "playback_sample_rate": int(config.audio.playback_sample_rate),
            "min_speech_duration_s": float(config.audio.min_speech_duration_s),
            "radio_volume": round(float(getattr(config.audio, "radio_volume", 1.35)), 2),
            "beep_volume": round(float(getattr(config.audio, "beep_volume", 1.00)), 2),
            "ducking_enabled": bool(getattr(config.audio, "ducking_enabled", config.ducking.enabled)),
            "ducking_level": round(float(getattr(config.audio, "ducking_level", config.ducking.duck_volume)), 2),
            "ducking_processes": list(getattr(config.audio, "ducking_processes", DEFAULT_DUCKING_PROCESSES)),
        }),
        "ducking": _merge("ducking", {
            "enabled": bool(config.ducking.enabled),
            "target_process": config.ducking.target_process,
            "duck_volume": float(config.ducking.duck_volume),
            "ramp_down_ms": int(config.ducking.ramp_down_ms),
            "ramp_up_ms": int(config.ducking.ramp_up_ms),
            "release_hold_ms": int(config.ducking.release_hold_ms),
        }),
        "dsp": _merge("dsp", {
            "enabled": bool(config.dsp.enabled),
            "bandpass_low_hz": int(config.dsp.bandpass_low_hz),
            "bandpass_high_hz": int(config.dsp.bandpass_high_hz),
            "saturation_gain": float(config.dsp.saturation_gain),
            "mic_clicks_enabled": bool(config.dsp.mic_clicks_enabled),
            "radio_static_gain": float(config.dsp.radio_static_gain),
        }),
        "ai": _merge("ai", {
            "groq_stt_model": config.ai.groq_stt_model,
            "groq_llm_model": config.ai.groq_llm_model,
            "tts_voice_en": config.ai.tts_voice_en,
            "tts_voice_id": config.ai.tts_voice_id,
            "max_tokens": int(config.ai.max_tokens),
            "temperature": float(config.ai.temperature),
            "history_max_turns": int(config.ai.history_max_turns),
            "history_timeout_s": int(config.ai.history_timeout_s),
        }),
        "overlay": _merge("overlay", {
            "enabled": bool(config.overlay.enabled),
            "profile": config.overlay.profile,
        }),
        "phone_companion": _merge("phone_companion", {
            "enabled": bool(config.phone_companion.enabled),
            "port": int(config.phone_companion.port),
        }),
        "ui": _merge("ui", {
            "driver_name": config.ui.driver_name,
            "engineer_name": config.ui.engineer_name,
            "speaking_speed": float(config.ui.speaking_speed),
            "radio_volume": int(config.ui.radio_volume),
            "opponent_naming": config.ui.opponent_naming,
            "startup_greeting": bool(config.ui.startup_greeting),
            "ai_provider": config.ui.ai_provider,
            "use_ai": bool(config.ui.use_ai),
            "stt_profile": config.ui.stt_profile,
            "spotter_enabled": bool(config.ui.spotter_enabled),
            "spotter_calls": config.ui.spotter_calls,
            "spotter_style": config.ui.spotter_style,
            "spotter_voice": config.ui.spotter_voice,
        }),
    }

    yaml_text = yaml.safe_dump(data, default_flow_style=False, sort_keys=False, allow_unicode=True)
    atomic_write_text(path, yaml_text, encoding="utf-8")
