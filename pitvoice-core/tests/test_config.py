import pytest
import os
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    load_config,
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
