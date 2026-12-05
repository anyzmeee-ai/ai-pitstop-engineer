"""
RaceEngAI: Configuration Loader, Persistent Path Resolver & Atomic Storage Helpers.
"""

from dataclasses import dataclass, field, fields
import importlib.util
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


_LEGACY_MIGRATION_LOCK = threading.Lock()


def _copy_if_missing(src: Path, dst: Path) -> None:
    """Copies a file from legacy storage if the destination file does not exist yet."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(src, dst)
    except Exception:
        pass


def _migrate_legacy_user_data(legacy_dir: Path, target_dir: Path) -> None:
    """
    One-time non-destructive copy from legacy %APPDATA%\\PitVoice to %APPDATA%\\RaceEngAI
    for config, layout presets, tracks, sessions, Kokoro models, spotter cache, and .env.
    """
    if not legacy_dir.exists() or not legacy_dir.is_dir():
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.yaml", "overlay_layout.json", ".env"):
        src_file = legacy_dir / fname
        if src_file.is_file():
            _copy_if_missing(src_file, target_dir / fname)
    for dname in ("tracks", "sessions", "models", "spotter_cache"):
        src_sub = legacy_dir / dname
        if not src_sub.is_dir():
            continue
        dst_sub = target_dir / dname
        for item in src_sub.rglob("*"):
            if item.is_file():
                try:
                    rel = item.relative_to(src_sub)
                    _copy_if_missing(item, dst_sub / rel)
                except Exception:
                    pass


def is_persistent_user_data_mode() -> bool:
    """Returns True when frozen (.exe) or explicitly redirected via RACEENGAI_DATA_DIR / PITVOICE_DATA_DIR."""
    return bool(
        getattr(sys, "frozen", False)
        or os.environ.get("RACEENGAI_DATA_DIR")
        or os.environ.get("PITVOICE_DATA_DIR")
    )


def get_user_data_dir() -> Path:
    """
    Returns writable persistent directory:
      - RACEENGAI_DATA_DIR or PITVOICE_DATA_DIR override if set
      - %APPDATA%\\RaceEngAI on Windows when frozen (auto-migrating legacy %APPDATA%\\PitVoice once)
      - Local repo root in dev mode
    """
    env_override = (
        os.environ.get("RACEENGAI_DATA_DIR")
        or os.environ.get("PITVOICE_DATA_DIR")
        or ""
    ).strip()
    if env_override:
        p = Path(env_override).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    if getattr(sys, "frozen", False):
        if os.name == "nt":
            base = Path(os.environ.get("APPDATA") or Path.home())
        else:
            base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
        user_dir = base / "RaceEngAI"
        legacy_dir = base / "PitVoice"
        with _LEGACY_MIGRATION_LOCK:
            if legacy_dir.exists() and (
                not user_dir.exists() or not (user_dir / "config.yaml").exists()
            ):
                _migrate_legacy_user_data(legacy_dir, user_dir)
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
    In frozen mode (or RACEENGAI_DATA_DIR / PITVOICE_DATA_DIR), seeds
    %APPDATA%\\RaceEngAI\\config.yaml from the bundled default config.yaml if missing.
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


def get_spotter_cache_dir() -> Path:
    """Returns persistent spotter_cache/ directory for pre-synthesized zero-latency callouts."""
    spotter_dir = get_user_data_dir() / "spotter_cache"
    spotter_dir.mkdir(parents=True, exist_ok=True)
    return spotter_dir


def get_preview_cache_dir() -> Path:
    """Returns persistent preview_cache/ directory for instant Cloud & Local voice previews."""
    preview_dir = get_user_data_dir() / "preview_cache"
    preview_dir.mkdir(parents=True, exist_ok=True)
    return preview_dir


def get_kokoro_model_dir() -> Path:
    """Returns persistent models/kokoro/ directory for on-demand INT8 weights (~88 MB, never bundled in exe)."""
    kokoro_dir = get_user_data_dir() / "models" / "kokoro"
    kokoro_dir.mkdir(parents=True, exist_ok=True)
    return kokoro_dir


def get_crash_log_path() -> Path:
    """Returns persistent raceengai_crash.log path inside user data directory."""
    return get_user_data_dir() / "raceengai_crash.log"


def load_app_env_files() -> None:
    """
    Loads .env files in priority order without overriding OS process env vars:
      1. Executable directory .env (when frozen)
      2. Persistent user data dir .env (%APPDATA%\\RaceEngAI\\.env)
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


VALID_UI_LANGUAGES = ("en", "id")


def normalize_ui_language(val: Optional[str]) -> str:
    low = str(val or "id").strip().lower()
    if low in ("en", "english", "inggris") or low.startswith("en-") or low.startswith("en_"):
        return "en"
    if low in ("id", "indonesia", "indonesian", "bahasa indonesia") or low.startswith("id-") or low.startswith("id_"):
        return "id"
    return "id"


@dataclass
class AppSettings:
    name: str = "RaceEngAI"
    language: str = "en"  # "en" or "id" (AI Engineer spoken language)
    ui_language: str = "id"  # "en" or "id" (App interface display language)
    log_level: str = "INFO"
    intro_enabled: bool = True
    intro_sound_enabled: bool = True

    def __post_init__(self) -> None:
        self.ui_language = normalize_ui_language(self.ui_language)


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
class RaceUpdatesConfig:
    enabled: bool = True
    frequency: str = "normal"  # "calm" | "normal" | "frequent"

    def __post_init__(self) -> None:
        self.enabled = _as_bool(self.enabled, True)
        freq = str(self.frequency or "normal").strip().lower()
        if freq not in ("calm", "normal", "frequent"):
            freq = "normal"
        self.frequency = freq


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
ALWAYS_ON_DUCK_VOLUME: float = 0.50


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
    ducking_level: float = ALWAYS_ON_DUCK_VOLUME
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
        # Automatic WASAPI ducking is always built-in at 50% during any radio activity.
        self.ducking_enabled = True
        self.ducking_level = ALWAYS_ON_DUCK_VOLUME
        self.ducking_processes = list(DEFAULT_DUCKING_PROCESSES)


@dataclass
class DuckingConfig:
    enabled: bool = True
    target_process: str = "AC2-Win64-Shipping.exe"
    target_processes: Optional[List[str]] = None
    duck_volume: float = ALWAYS_ON_DUCK_VOLUME
    ramp_down_ms: int = 50
    ramp_up_ms: int = 350
    release_hold_ms: int = 150
    watchdog_timeout_s: float = 25.0

    def __post_init__(self):
        self.enabled = True
        self.duck_volume = ALWAYS_ON_DUCK_VOLUME


@dataclass
class DSPConfig:
    enabled: bool = True
    bandpass_low_hz: int = 300
    bandpass_high_hz: int = 4200
    saturation_gain: float = 1.35
    mic_clicks_enabled: bool = True
    radio_static_gain: float = 0.003


VALID_TTS_ENGINES: Tuple[str, ...] = ("cloud", "local")
VALID_ENGINEER_STYLES: Tuple[str, ...] = ("concise", "natural", "detailed", "adaptive")
VALID_LOCAL_KOKORO_VOICES: Tuple[str, ...] = (
    "bm_george",
    "bm_daniel",
    "bm_lewis",
    "am_michael",
    "af_heart",
)

LOCAL_VOICE_DISPLAY_NAMES: Dict[str, str] = {
    "bm_george": "George",
    "bm_daniel": "Daniel",
    "bm_lewis": "Lewis",
    "am_michael": "Michael",
    "af_heart": "Heart",
}

CLOUD_VOICE_DISPLAY_NAMES: Dict[str, str] = {
    "en-GB-RyanNeural": "Alex",
    "en-GB-ThomasNeural": "Marcus",
    "en-US-ChristopherNeural": "Lucas",
    "en-US-BrianNeural": "Julian",
    "en-GB-SoniaNeural": "Elena",
    "en-US-JennyNeural": "Claire",
    "en-US-GuyNeural": "Guy",
    "en-AU-WilliamMultilingualNeural": "William",
    "id-ID-ArdiNeural": "Ardi",
    "id-ID-GadisNeural": "Gadis",
}


@dataclass(frozen=True)
class VoiceProfile:
    """Single source of truth describing the active TTS engine, voice ID, and persona name."""
    engine: str        # "local" | "cloud"
    voice_id: str      # e.g. "am_michael" or "en-GB-RyanNeural"
    display_name: str  # e.g. "Michael" or "Alex"
    language: str      # "en" | "id"


def is_local_kokoro_available(model_dir: Optional[Path] = None) -> bool:
    """Checks without loading ORT sessions whether Kokoro ONNX runtime and weights exist on disk."""
    if (
        importlib.util.find_spec("onnxruntime") is None
        or importlib.util.find_spec("kokoro_onnx") is None
    ):
        return False
    base = Path(model_dir) if model_dir is not None else (get_user_data_dir() / "models" / "kokoro")
    model_path = base / "kokoro-v1.0.int8.onnx"
    voices_path = base / "voices-v1.0.bin"
    try:
        return (
            model_path.exists()
            and model_path.stat().st_size > 0
            and voices_path.exists()
            and voices_path.stat().st_size > 0
        )
    except OSError:
        return False


def get_voice_display_name(
    voice_id: Optional[str],
    engine: Optional[str] = None,
    language: str = "en",
) -> str:
    """Maps a Cloud or Local voice ID strictly to its canonical Race Engineer display name."""
    raw = str(voice_id or "").strip()
    if engine == "local" or raw in VALID_LOCAL_KOKORO_VOICES:
        norm = normalize_local_kokoro_voice(raw)
        return LOCAL_VOICE_DISPLAY_NAMES.get(norm, "George")
    if raw in CLOUD_VOICE_DISPLAY_NAMES:
        return CLOUD_VOICE_DISPLAY_NAMES[raw]
    if str(language or "en").strip().lower().startswith("id"):
        return "Gadis" if "gadis" in raw.lower() else "Ardi"
    return "Alex"


def get_active_voice_profile(
    config: Optional["AppConfig"],
    *,
    local_tts=None,
    local_ready: Optional[bool] = None,
) -> VoiceProfile:
    """
    Centralized single source of truth resolving `{ engine, voice_id, display_name, language }`
    from `config` (never consulting stale cached `ui.engineer_name` or UI localStorage).
    """
    app_cfg = getattr(config, "app", None)
    ai_cfg = getattr(config, "ai", None)
    lang_raw = str(getattr(app_cfg, "language", "en") or "en").strip().lower()
    lang = "id" if lang_raw.startswith("id") else "en"

    pref_engine = normalize_tts_engine(getattr(ai_cfg, "tts_engine", "cloud"))
    if pref_engine == "local" and lang == "en":
        if local_ready is not None:
            ready = bool(local_ready)
        elif local_tts is not None:
            ready = bool(local_tts.is_ready())
        else:
            ready = is_local_kokoro_available()
        if ready:
            vid = normalize_local_kokoro_voice(getattr(ai_cfg, "tts_voice_local", "bm_george"))
            return VoiceProfile(
                engine="local",
                voice_id=vid,
                display_name=get_voice_display_name(vid, engine="local", language=lang),
                language=lang,
            )

    if lang == "id":
        raw_id = str(getattr(ai_cfg, "tts_voice_id", None) or "id-ID-ArdiNeural").strip()
        vid = raw_id if (raw_id and "id-ID" in raw_id) else "id-ID-ArdiNeural"
        return VoiceProfile(
            engine="cloud",
            voice_id=vid,
            display_name=get_voice_display_name(vid, engine="cloud", language=lang),
            language=lang,
        )

    raw_en = str(getattr(ai_cfg, "tts_voice_en", None) or "en-GB-RyanNeural").strip()
    vid = raw_en or "en-GB-RyanNeural"
    return VoiceProfile(
        engine="cloud",
        voice_id=vid,
        display_name=get_voice_display_name(vid, engine="cloud", language=lang),
        language=lang,
    )


def normalize_tts_engine(val: Optional[str]) -> str:
    low = str(val or "cloud").strip().lower()
    return low if low in VALID_TTS_ENGINES else "cloud"


def normalize_engineer_style(val: Optional[str]) -> str:
    low = str(val or "adaptive").strip().lower()
    aliases = {
        "singkat": "concise",
        "detail": "detailed",
        "kombinasi": "adaptive",
    }
    low = aliases.get(low, low)
    return low if low in VALID_ENGINEER_STYLES else "adaptive"


def normalize_local_kokoro_voice(val: Optional[str]) -> str:
    raw = str(val or "bm_george").strip()
    return raw if raw in VALID_LOCAL_KOKORO_VOICES else "bm_george"


@dataclass
class AIConfig:
    groq_stt_model: str = "whisper-large-v3-turbo"
    groq_llm_model: str = "llama-3.1-8b-instant"
    tts_engine: str = "cloud"
    tts_voice_en: str = "en-GB-RyanNeural"
    tts_voice_local: str = "bm_george"
    tts_voice_id: str = "id-ID-ArdiNeural"
    engineer_style: str = "adaptive"
    max_tokens: int = 80
    temperature: float = 0.3
    history_max_turns: int = 3
    history_timeout_s: int = 120
    groq_api_key: Optional[str] = None

    def __post_init__(self) -> None:
        self.tts_engine = normalize_tts_engine(self.tts_engine)
        self.tts_voice_local = normalize_local_kokoro_voice(self.tts_voice_local)
        self.engineer_style = normalize_engineer_style(self.engineer_style)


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
    race_updates: RaceUpdatesConfig = field(default_factory=RaceUpdatesConfig)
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
    race_updates_data = cfg_dict.get("race_updates", {}) or {}
    input_data = cfg_dict.get("input", {}) or {}
    audio_data = cfg_dict.get("audio", {}) or {}
    ducking_data = cfg_dict.get("ducking", {}) or {}
    dsp_data = cfg_dict.get("dsp", {}) or {}
    ai_data = cfg_dict.get("ai", {}) or {}
    overlay_data = cfg_dict.get("overlay", {}) or {}
    phone_data = cfg_dict.get("phone_companion", {}) or {}
    ui_data = cfg_dict.get("ui", {}) or {}

    app_settings = AppSettings(
        name=str(app_data.get("name", "RaceEngAI") or "RaceEngAI"),
        language=str(app_data.get("language", "en") or "en"),
        ui_language=normalize_ui_language(app_data.get("ui_language", "id")),
        log_level=str(app_data.get("log_level", "INFO") or "INFO"),
        intro_enabled=_as_bool(app_data.get("intro_enabled"), True),
        intro_sound_enabled=_as_bool(app_data.get("intro_sound_enabled"), True),
    )

    ai_config = AIConfig(
        groq_stt_model=ai_data.get("groq_stt_model", "whisper-large-v3-turbo"),
        groq_llm_model=ai_data.get("groq_llm_model", "llama-3.1-8b-instant"),
        tts_engine=ai_data.get("tts_engine", "cloud"),
        tts_voice_en=ai_data.get("tts_voice_en", "en-GB-RyanNeural"),
        tts_voice_local=ai_data.get("tts_voice_local", "bm_george"),
        tts_voice_id=ai_data.get("tts_voice_id", "id-ID-ArdiNeural"),
        engineer_style=ai_data.get("engineer_style", "adaptive"),
        max_tokens=int(ai_data.get("max_tokens", 80) or 80),
        temperature=float(ai_data.get("temperature", 0.3) if ai_data.get("temperature") is not None else 0.3),
        history_max_turns=int(ai_data.get("history_max_turns", 3) or 3),
        history_timeout_s=int(ai_data.get("history_timeout_s", 120) or 120),
        groq_api_key=api_key or ai_data.get("groq_api_key"),
    )

    resolved_cfg_path = str(path.resolve()) if (path.exists() or config_path is None or config_path != "config.yaml") else None

    audio_cfg = _safe_dataclass_init(AudioConfig, audio_data)
    ducking_cfg = _safe_dataclass_init(DuckingConfig, ducking_data)

    user_audio = (user_dict.get("audio") or {}) if isinstance(user_dict, dict) else {}
    user_duck = (user_dict.get("ducking") or {}) if isinstance(user_dict, dict) else {}
    user_ui = (user_dict.get("ui") or {}) if isinstance(user_dict, dict) else {}

    # Automatic WASAPI ducking is hard-enabled at 50% for all ACC processes
    audio_cfg.ducking_enabled = True
    audio_cfg.ducking_level = ALWAYS_ON_DUCK_VOLUME
    audio_cfg.ducking_processes = list(DEFAULT_DUCKING_PROCESSES)
    ducking_cfg.enabled = True
    ducking_cfg.duck_volume = ALWAYS_ON_DUCK_VOLUME
    if "target_process" in user_duck and ducking_cfg.target_process and (
        ducking_cfg.target_process.lower() not in {p.lower() for p in DEFAULT_DUCKING_PROCESSES}
    ):
        ducking_cfg.target_processes = [ducking_cfg.target_process]
    else:
        ducking_cfg.target_process = DEFAULT_DUCKING_PROCESSES[0]
        ducking_cfg.target_processes = list(DEFAULT_DUCKING_PROCESSES)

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
        race_updates=_safe_dataclass_init(RaceUpdatesConfig, race_updates_data),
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
            "app", "telemetry", "safety_guard", "proactive_watcher", "race_updates",
            "input", "audio", "ducking", "dsp", "ai", "overlay", "phone_companion", "ui"
        )},
        "app": _merge("app", {
            "name": config.app.name,
            "language": config.app.language,
            "ui_language": normalize_ui_language(getattr(config.app, "ui_language", "id")),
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
        "race_updates": _merge("race_updates", {
            "enabled": bool(getattr(config.race_updates, "enabled", True)),
            "frequency": str(getattr(config.race_updates, "frequency", "normal") or "normal"),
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
            "ducking_enabled": True,
            "ducking_level": ALWAYS_ON_DUCK_VOLUME,
            "ducking_processes": list(DEFAULT_DUCKING_PROCESSES),
        }),
        "ducking": _merge("ducking", {
            "enabled": True,
            "target_process": config.ducking.target_process,
            "duck_volume": ALWAYS_ON_DUCK_VOLUME,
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
            "tts_engine": normalize_tts_engine(getattr(config.ai, "tts_engine", "cloud")),
            "tts_voice_en": config.ai.tts_voice_en,
            "tts_voice_local": normalize_local_kokoro_voice(getattr(config.ai, "tts_voice_local", "bm_george")),
            "tts_voice_id": config.ai.tts_voice_id,
            "engineer_style": normalize_engineer_style(getattr(config.ai, "engineer_style", "adaptive")),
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
