import pytest
import os
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    load_config,
    save_config,
    AppConfig,
    TelemetryConfig,
    AudioConfig,
    DuckingConfig,
    DSPConfig,
    SafetyGuardConfig,
    ProactiveWatcherConfig,
    InputConfig,
    AIConfig
)

def test_load_config_defaults(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
app:
  name: "PitVoice Pro"
  language: "en"
  log_level: "INFO"
telemetry:
  poll_rate_hz: 30
  mock_telemetry_enabled: true
input:
  ptt_button_index: 0
  keyboard_ptt_key: "space"
audio:
  recording_sample_rate: 16000
  playback_sample_rate: 24000
ducking:
  enabled: true
  target_process: "acc.exe"
  duck_volume: 0.35
dsp:
  enabled: true
  bandpass_low_hz: 300
  bandpass_high_hz: 3400
ai:
  groq_stt_model: "whisper-large-v3-turbo"
  groq_llm_model: "llama-3.3-70b-versatile"
  tts_voice_en: "en-GB-RyanNeural"
  tts_voice_id: "id-ID-ArdiNeural"
""")
    cfg = load_config(str(config_file))
    assert isinstance(cfg, AppConfig)
    assert cfg.app.language == "en"
    assert cfg.telemetry.poll_rate_hz == 30
    assert cfg.telemetry.mock_telemetry_enabled is True
    assert cfg.ducking.duck_volume == 0.35
    assert cfg.ai.groq_stt_model == "whisper-large-v3-turbo"
    assert cfg.dsp.bandpass_low_hz == 300

def test_config_env_groq_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_12345")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("app:\n  name: 'Test'\n")
    cfg = load_config(str(config_file))
    assert cfg.ai.groq_api_key == "gsk_test_key_12345"


def test_input_config_backend_and_vk_parsing(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
input:
  backend: "xinput"
  keyboard_fallback_vk: "0x56"
""")
    cfg = load_config(str(config_file))
    assert cfg.input.backend == "xinput"
    assert cfg.input.keyboard_fallback_vk == 0x56

    invalid_cfg = InputConfig(backend="unknown_driver", keyboard_fallback_vk=None)
    assert invalid_cfg.backend == "auto"
    assert invalid_cfg.keyboard_fallback_vk == 0x20


def test_project_config_yaml_input_fields():
    repo_yaml = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg = load_config(str(repo_yaml))
    assert cfg.input.backend in ("auto", "pygame", "xinput")
    assert isinstance(cfg.input.keyboard_fallback_vk, int)
    assert cfg.input.keyboard_fallback_vk == 0x20
    assert cfg.overlay.enabled is False
    assert cfg.phone_companion.enabled is False
    assert cfg.phone_companion.port == 8765
    assert cfg.app.intro_enabled is True
    assert cfg.app.intro_sound_enabled is True


def test_save_config_preserves_all_sections_and_intro_flags(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("""
app:
  name: "PitVoice Pro"
  language: "en"
  log_level: "INFO"
  intro_enabled: true
  intro_sound_enabled: true
input:
  backend: "xinput"
  device_index: 2
  ptt_button_index: 7
  keyboard_ptt_key: "v"
  keyboard_fallback_vk: 0x56
overlay:
  enabled: true
  profile: "GT3 Pro"
phone_companion:
  enabled: true
  port: 9012
""", encoding="utf-8")

    cfg = load_config(str(cfg_file))
    cfg.app.intro_enabled = False
    cfg.app.intro_sound_enabled = False
    save_config(cfg)

    reloaded = load_config(str(cfg_file))
    assert reloaded.app.intro_enabled is False
    assert reloaded.app.intro_sound_enabled is False
    assert reloaded.input.backend == "xinput"
    assert reloaded.input.device_index == 2
    assert reloaded.input.ptt_button_index == 7
    assert reloaded.input.keyboard_ptt_key == "v"
    assert reloaded.input.keyboard_fallback_vk == 0x56
    assert reloaded.overlay.enabled is True
    assert reloaded.overlay.profile == "GT3 Pro"
    assert reloaded.phone_companion.enabled is True
    assert reloaded.phone_companion.port == 9012
