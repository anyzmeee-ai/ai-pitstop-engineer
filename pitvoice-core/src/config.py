"""
Configuration Loader & Data Classes for PitVoice Pro.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import List, Optional
import yaml
from dotenv import load_dotenv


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


@dataclass
class AudioConfig:
    input_device_index: Optional[int] = None
    output_device_index: Optional[int] = None
    recording_sample_rate: int = 16000
    playback_sample_rate: int = 24000
    min_speech_duration_s: float = 0.4


@dataclass
class DuckingConfig:
    enabled: bool = True
    target_process: str = "acc.exe"
    duck_volume: float = 0.35
    ramp_down_ms: int = 80
    ramp_up_ms: int = 150
    release_hold_ms: int = 250


@dataclass
class DSPConfig:
    enabled: bool = True
    bandpass_low_hz: int = 300
    bandpass_high_hz: int = 3400
    saturation_gain: float = 1.8
    mic_clicks_enabled: bool = True
    radio_static_gain: float = 0.02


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


def load_config(config_path: str = "config.yaml") -> AppConfig:
    """
    Loads application configuration from YAML file and .env variables.
    """
    package_root = Path(__file__).resolve().parent.parent

    # Try loading .env from package root, then cwd
    env_in_root = package_root / ".env"
    if env_in_root.exists():
        load_dotenv(dotenv_path=env_in_root)
    else:
        load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")

    cfg_dict = {}
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        # Fall back to package root
        candidate = package_root / config_path
        if candidate.exists():
            path = candidate

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}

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
        max_tokens=ai_data.get("max_tokens", 80),
        temperature=ai_data.get("temperature", 0.3),
        history_max_turns=ai_data.get("history_max_turns", 4),
        history_timeout_s=ai_data.get("history_timeout_s", 120),
        groq_api_key=api_key or ai_data.get("groq_api_key"),
    )

    resolved_cfg_path = str(path.resolve()) if path.exists() else (
        str(path.resolve()) if config_path != "config.yaml" else None
    )

    return AppConfig(
        app=app_settings,
        telemetry=TelemetryConfig(**telemetry_data),
        safety_guard=SafetyGuardConfig(**safety_data),
        proactive_watcher=ProactiveWatcherConfig(**watcher_data),
        input=InputConfig(**input_data),
        audio=AudioConfig(**audio_data),
        ducking=DuckingConfig(**ducking_data),
        dsp=DSPConfig(**dsp_data),
        ai=ai_config,
        overlay=OverlayConfig(
            enabled=_as_bool(overlay_data.get("enabled"), False),
            profile=str(overlay_data.get("profile", "Race") or "Race"),
        ),
        phone_companion=PhoneCompanionConfig(
            enabled=_as_bool(phone_data.get("enabled"), False),
            port=int(phone_data.get("port", 8765) or 8765),
        ),
        _config_path=resolved_cfg_path,
    )


def save_config(config: AppConfig, config_path: Optional[str] = None):
    """
    Saves application configuration back to YAML file, preserving existing sections
    and keys on disk without resetting input, overlay, or phone_companion fields.
    """
    package_root = Path(__file__).resolve().parent.parent
    raw_target = config_path or getattr(config, "_config_path", None)
    path = Path(raw_target) if raw_target else (package_root / "config.yaml")
    if not path.is_absolute() and not path.exists():
        path = package_root / (raw_target or "config.yaml")

    existing: dict = {}
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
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
            "input", "audio", "ducking", "dsp", "ai", "overlay", "phone_companion"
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
        }),
        "audio": _merge("audio", {
            "input_device_index": config.audio.input_device_index,
            "output_device_index": config.audio.output_device_index,
            "recording_sample_rate": int(config.audio.recording_sample_rate),
            "playback_sample_rate": int(config.audio.playback_sample_rate),
            "min_speech_duration_s": float(config.audio.min_speech_duration_s),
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
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
