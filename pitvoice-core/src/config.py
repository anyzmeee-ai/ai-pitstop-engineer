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
    name: str = "PitVoice Pro"
    language: str = "en"  # "en" or "id"
    log_level: str = "INFO"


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
    device_index: int = 0
    device_name_pattern: str = ""
    mode: str = "single"  # "single", "chord", or "long_press"
    ptt_button_index: int = 0
    ptt_chord_buttons: List[int] = field(default_factory=lambda: [0, 1])
    long_press_duration_ms: int = 250
    keyboard_fallback_enabled: bool = True
    keyboard_ptt_key: str = "space"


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

    app_data = cfg_dict.get("app", {})
    telemetry_data = cfg_dict.get("telemetry", {})
    safety_data = cfg_dict.get("safety_guard", {})
    watcher_data = cfg_dict.get("proactive_watcher", {})
    input_data = cfg_dict.get("input", {})
    audio_data = cfg_dict.get("audio", {})
    ducking_data = cfg_dict.get("ducking", {})
    dsp_data = cfg_dict.get("dsp", {})
    ai_data = cfg_dict.get("ai", {})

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

    return AppConfig(
        app=AppSettings(**app_data),
        telemetry=TelemetryConfig(**telemetry_data),
        safety_guard=SafetyGuardConfig(**safety_data),
        proactive_watcher=ProactiveWatcherConfig(**watcher_data),
        input=InputConfig(**input_data),
        audio=AudioConfig(**audio_data),
        ducking=DuckingConfig(**ducking_data),
        dsp=DSPConfig(**dsp_data),
        ai=ai_config,
    )
