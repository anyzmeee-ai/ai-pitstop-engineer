import pytest
import os
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    load_config,
    save_config,
    ALWAYS_ON_DUCK_VOLUME,
    get_bundle_dir,
    get_user_data_dir,
    get_config_path,
    get_tracks_dir,
    get_sessions_dir,
    get_spotter_cache_dir,
    get_overlay_layout_path,
    get_crash_log_path,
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
    assert cfg.ducking.enabled is True
    assert cfg.ducking.duck_volume == ALWAYS_ON_DUCK_VOLUME
    assert cfg.audio.ducking_enabled is True
    assert cfg.audio.ducking_level == ALWAYS_ON_DUCK_VOLUME
    assert cfg.ai.groq_stt_model == "whisper-large-v3-turbo"
    assert cfg.dsp.bandpass_low_hz == 300
    assert get_spotter_cache_dir().name == "spotter_cache"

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


def test_frozen_user_data_dir_seeds_and_persists_outside_meipass(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "meipass_bundle"
    (bundle_dir / "pitvoice-core").mkdir(parents=True)
    (bundle_dir / "tracks").mkdir(parents=True)
    bundled_cfg = bundle_dir / "pitvoice-core" / "config.yaml"
    bundled_cfg.write_text("""
app:
  name: "RaceEngAI"
  language: "en"
  intro_enabled: true
  intro_sound_enabled: true
input:
  ptt_button_index: 0
  keyboard_ptt_key: "space"
ai:
  tts_voice_en: "en-GB-RyanNeural"
""", encoding="utf-8")
    (bundle_dir / "tracks" / "monza.json").write_text('{"track_id":"monza","points":[[0,0]]}', encoding="utf-8")
    (bundle_dir / "pitvoice-core" / ".env").write_text("GROQ_API_KEY=gsk_bundled_low\n", encoding="utf-8")

    appdata_dir = tmp_path / "appdata"
    exe_dir = tmp_path / "exe_folder"
    exe_dir.mkdir(parents=True)
    (exe_dir / "RaceEngAI.exe").write_text("", encoding="utf-8")

    monkeypatch.delenv("RACEENGAI_DATA_DIR", raising=False)
    monkeypatch.delenv("PITVOICE_DATA_DIR", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("APPDATA", str(appdata_dir))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "RaceEngAI.exe"))

    assert get_bundle_dir() == bundle_dir
    expected_user_dir = appdata_dir / "RaceEngAI"
    assert get_user_data_dir() == expected_user_dir

    # First run seeds APPDATA/RaceEngAI/config.yaml & tracks/*.json
    cfg_path = get_config_path()
    assert cfg_path == expected_user_dir / "config.yaml"
    assert cfg_path.exists()
    assert get_overlay_layout_path() == expected_user_dir / "overlay_layout.json"
    assert get_sessions_dir() == expected_user_dir / "sessions"
    assert get_crash_log_path() == expected_user_dir / "raceengai_crash.log"
    tracks_dir = get_tracks_dir()
    assert tracks_dir == expected_user_dir / "tracks"
    assert (tracks_dir / "monza.json").exists()

    # Load, mutate PTT button + voice + intro toggle, save back -> persists in APPDATA, not MEIPASS
    cfg = load_config()
    assert cfg.ai.groq_api_key == "gsk_bundled_low"
    cfg.input.ptt_button_index = 9
    cfg.ai.tts_voice_en = "en-GB-ThomasNeural"
    cfg.app.intro_enabled = False
    save_config(cfg)

    reloaded = load_config()
    assert reloaded.input.ptt_button_index == 9
    assert reloaded.ai.tts_voice_en == "en-GB-ThomasNeural"
    assert reloaded.app.intro_enabled is False
    # Bundled _MEIPASS copy remained untouched
    assert "ptt_button_index: 9" not in bundled_cfg.read_text(encoding="utf-8")

    # .env priority: APPDATA > bundle, and exe dir > APPDATA
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (expected_user_dir / ".env").write_text("GROQ_API_KEY=gsk_appdata_mid\n", encoding="utf-8")
    assert load_config().ai.groq_api_key == "gsk_appdata_mid"

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (exe_dir / ".env").write_text("GROQ_API_KEY=gsk_exedir_top\n", encoding="utf-8")
    assert load_config().ai.groq_api_key == "gsk_exedir_top"


def test_load_config_deep_merges_missing_defaults_without_clobbering(tmp_path):
    old_user_cfg = tmp_path / "config.yaml"
    old_user_cfg.write_text("""
app:
  name: "Custom User App"
input:
  ptt_button_index: 11
""", encoding="utf-8")
    loaded = load_config(str(old_user_cfg))
    assert loaded.app.name == "Custom User App"
    assert loaded.input.ptt_button_index == 11
    # Missing keys filled from defaults cleanly
    assert loaded.app.intro_enabled is True
    assert loaded.phone_companion.port == 8765


def test_race_updates_config_persists_and_normalizes(tmp_path):
    from src.config import RaceUpdatesConfig

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("""
app:
  name: "RaceEng AI"
race_updates:
  enabled: false
  frequency: "frequent"
input:
  ptt_button_index: 7
overlay:
  enabled: true
""", encoding="utf-8")

    cfg = load_config(str(cfg_path))
    assert cfg.race_updates.enabled is False
    assert cfg.race_updates.frequency == "frequent"

    # Invalid frequency safely normalizes to "normal"
    bad = RaceUpdatesConfig(enabled=True, frequency="every_second")
    assert bad.frequency == "normal"

    # Mutate & save back -> persists cleanly alongside other sections
    cfg.race_updates.enabled = True
    cfg.race_updates.frequency = "calm"
    save_config(cfg, str(cfg_path))

    reloaded = load_config(str(cfg_path))
    assert reloaded.race_updates.enabled is True
    assert reloaded.race_updates.frequency == "calm"
    assert reloaded.input.ptt_button_index == 7
    assert reloaded.overlay.enabled is True


def test_ai_tts_engine_local_voice_and_style_persist(tmp_path):
    from src.config import AIConfig

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("""
app:
  name: "RaceEng AI"
ai:
  tts_engine: "local"
  tts_voice_en: "en-GB-ThomasNeural"
  tts_voice_local: "bm_daniel"
  engineer_style: "concise"
input:
  ptt_button_index: 8
spotter:
  enabled: true
""", encoding="utf-8")

    cfg = load_config(str(cfg_path))
    assert cfg.ai.tts_engine == "local"
    assert cfg.ai.tts_voice_local == "bm_daniel"
    assert cfg.ai.engineer_style == "concise"

    # Normalizer guards invalid inputs cleanly
    bad_ai = AIConfig(tts_engine="bogus", tts_voice_local="unknown", engineer_style="kombinasi")
    assert bad_ai.tts_engine == "cloud"
    assert bad_ai.tts_voice_local == "bm_george"
    assert bad_ai.engineer_style == "adaptive"

    # Mutate & save back -> persists alongside all other sections
    cfg.ai.tts_engine = "cloud"
    cfg.ai.tts_voice_local = "bm_lewis"
    cfg.ai.engineer_style = "detailed"
    save_config(cfg, str(cfg_path))

    reloaded = load_config(str(cfg_path))
    assert reloaded.ai.tts_engine == "cloud"
    assert reloaded.ai.tts_voice_local == "bm_lewis"
    assert reloaded.ai.engineer_style == "detailed"
    assert reloaded.input.ptt_button_index == 8


def test_frozen_mode_auto_migrates_legacy_pitvoice_appdata(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "meipass_bundle"
    (bundle_dir / "pitvoice-core").mkdir(parents=True)
    (bundle_dir / "pitvoice-core" / "config.yaml").write_text(
        'app:\n  name: "RaceEngAI"\ninput:\n  ptt_button_index: 0\n',
        encoding="utf-8",
    )

    appdata_dir = tmp_path / "appdata"
    legacy_dir = appdata_dir / "PitVoice"
    for sub in ("tracks", "sessions", "models/kokoro", "spotter_cache"):
        (legacy_dir / sub).mkdir(parents=True, exist_ok=True)
    (legacy_dir / "config.yaml").write_text(
        'app:\n  name: "PitVoice Pro"\ninput:\n  ptt_button_index: 12\nai:\n  tts_voice_en: "en-GB-ThomasNeural"\n',
        encoding="utf-8",
    )
    (legacy_dir / "overlay_layout.json").write_text('{"profile": "GT3"}', encoding="utf-8")
    (legacy_dir / ".env").write_text("GROQ_API_KEY=gsk_legacy_migrated\n", encoding="utf-8")
    (legacy_dir / "tracks" / "spa.json").write_text('{"track_id": "spa"}', encoding="utf-8")
    (legacy_dir / "sessions" / "s1.json").write_text('{"session": {"track": "SPA"}}', encoding="utf-8")
    (legacy_dir / "models" / "kokoro" / "kokoro-v1.0.int8.onnx").write_bytes(b"onnx-stub")
    (legacy_dir / "spotter_cache" / "clear.wav").write_bytes(b"RIFFstub")

    exe_dir = tmp_path / "exe_folder"
    exe_dir.mkdir(parents=True)
    (exe_dir / "RaceEngAI.exe").write_text("", encoding="utf-8")

    monkeypatch.delenv("RACEENGAI_DATA_DIR", raising=False)
    monkeypatch.delenv("PITVOICE_DATA_DIR", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("APPDATA", str(appdata_dir))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "RaceEngAI.exe"))

    target_dir = get_user_data_dir()
    assert target_dir == appdata_dir / "RaceEngAI"
    assert (target_dir / "overlay_layout.json").read_text(encoding="utf-8") == '{"profile": "GT3"}'
    assert (target_dir / "tracks" / "spa.json").exists()
    assert (target_dir / "sessions" / "s1.json").exists()
    assert (target_dir / "models" / "kokoro" / "kokoro-v1.0.int8.onnx").read_bytes() == b"onnx-stub"
    assert (target_dir / "spotter_cache" / "clear.wav").read_bytes() == b"RIFFstub"

    cfg = load_config()
    assert cfg.input.ptt_button_index == 12
    assert cfg.ai.tts_voice_en == "en-GB-ThomasNeural"
    assert cfg.ai.groq_api_key == "gsk_legacy_migrated"

    # Subsequent startups must never clobber edited RaceEngAI config with legacy PitVoice config
    cfg.input.ptt_button_index = 15
    save_config(cfg)
    assert get_user_data_dir() == target_dir
    assert load_config().input.ptt_button_index == 15


def test_ui_language_config_roundtrip_and_normalization(tmp_path):
    from src.config import normalize_ui_language

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("app:\n  language: en\n", encoding="utf-8")

    cfg = load_config(str(cfg_path))
    assert cfg.app.ui_language == "id"
    assert cfg.app.language == "en"

    assert normalize_ui_language("EN-us") == "en"
    assert normalize_ui_language("english") == "en"
    assert normalize_ui_language("id") == "id"
    assert normalize_ui_language("fr") == "id"

    cfg.app.ui_language = "en"
    save_config(cfg, str(cfg_path))

    reloaded = load_config(str(cfg_path))
    assert reloaded.app.ui_language == "en"
    assert reloaded.app.language == "en"
    assert reloaded.ai.tts_engine == "cloud"
