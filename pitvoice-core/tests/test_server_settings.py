"""
Unit tests for Settings Sync endpoints in PitVoice Pro.
"""
import shutil
import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

# Ensure pitvoice-core root is in sys.path
_CORE_DIR = Path(__file__).resolve().parent.parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from src.config import load_config
from src.server import app, telemetry_hub
from src.telemetry import MockTelemetryProvider


@pytest.fixture
def client(tmp_path):
    orig_cfg = telemetry_hub.config
    tmp_cfg_path = tmp_path / "config.yaml"
    repo_cfg_path = _CORE_DIR / "config.yaml"
    if repo_cfg_path.exists():
        shutil.copy2(repo_cfg_path, tmp_cfg_path)
    else:
        tmp_cfg_path.write_text("app:\n  name: PitVoice Pro\n", encoding="utf-8")

    telemetry_hub.config = load_config(str(tmp_cfg_path))
    telemetry_hub.set_provider(MockTelemetryProvider())
    try:
        with TestClient(app) as test_client:
            test_client.tmp_cfg_path = tmp_cfg_path
            yield test_client
    finally:
        telemetry_hub.config = orig_cfg


def test_get_settings(client):
    response = client.get("/api/settings")
    assert response.status_code == 200
    data = response.json()
    assert "language" in data
    assert "tts_voice_en" in data
    assert "tts_voice_id" in data
    assert "intro_enabled" in data
    assert "intro_sound_enabled" in data
    assert data["intro_enabled"] is True
    assert data["intro_sound_enabled"] is True


def test_update_settings(client):
    new_settings = {
        "language": "id",
        "tts_voice_en": "en-GB-RyanNeural",
        "tts_voice_id": "id-ID-ArdiNeural",
        "groq_api_key": "test_gsk_key"
    }
    response = client.post("/api/settings", json=new_settings)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["settings"]["language"] == "id"


def test_intro_settings_persist_without_resetting_other_sections(client):
    # Pre-customize input/overlay/phone_companion in temp config
    cfg = telemetry_hub.config
    cfg.input.ptt_button_index = 4
    cfg.overlay.enabled = True
    cfg.overlay.profile = "Custom"
    cfg.phone_companion.enabled = True
    cfg.phone_companion.port = 8899

    res = client.post("/api/settings", json={"intro_enabled": False, "intro_sound_enabled": False})
    assert res.status_code == 200
    body = res.json()
    assert body["settings"]["intro_enabled"] is False
    assert body["settings"]["intro_sound_enabled"] is False

    # Confirm GET /api/settings reflects update
    get_res = client.get("/api/settings").json()
    assert get_res["intro_enabled"] is False
    assert get_res["intro_sound_enabled"] is False

    # Reload from temp config.yaml and verify persistence & untouched sections
    reloaded = load_config(str(client.tmp_cfg_path))
    assert reloaded.app.intro_enabled is False
    assert reloaded.app.intro_sound_enabled is False
    assert reloaded.input.ptt_button_index == 4
    assert reloaded.overlay.enabled is True
    assert reloaded.overlay.profile == "Custom"
    assert reloaded.phone_companion.enabled is True
    assert reloaded.phone_companion.port == 8899


def test_splash_present_on_desktop_only_and_absent_on_phone(client):
    desktop_html = client.get("/").text
    assert 'id="splash-intro"' in desktop_html
    assert '<div class="splash-title-main">RACEENG AI</div>' in desktop_html
    assert "PITVOICE PRO" not in desktop_html.split('<div id="splash-intro"', 1)[1].split("<!-- Bottom Skip Hint -->", 1)[0]
    splash_block = desktop_html.split('<div id="splash-intro"', 1)[1].split("<!-- Bottom Skip Hint -->", 1)[0]
    for removed in ("STANDBY", "CH 01", "PIT WALL LINK", "splash-corner-label"):
        assert removed not in splash_block
    assert "playIntroRadioSFX" in desktop_html
    assert 'id="toggle-intro-pembuka"' in desktop_html
    assert "Putar ulang" in desktop_html

    phone_html = client.get("/phone").text
    assert 'id="splash-intro"' not in phone_html
    assert "playIntroRadioSFX" not in phone_html
