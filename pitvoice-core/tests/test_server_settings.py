"""
Unit tests for Settings Sync endpoints in PitVoice Pro.
"""
import copy
import shutil
import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

# Ensure pitvoice-core root is in sys.path
_CORE_DIR = Path(__file__).resolve().parent.parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from src import server
from src.config import load_config
from src.server import app, telemetry_hub
from src.telemetry import MockTelemetryProvider


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PITVOICE_DATA_DIR", str(tmp_path))
    orig_cfg = telemetry_hub.config
    orig_overlay_state = copy.deepcopy(server._overlay_state)
    orig_layouts_store = copy.deepcopy(server._overlay_layouts_store)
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
        server._overlay_state.clear()
        server._overlay_state.update(orig_overlay_state)
        server._overlay_layouts_store.clear()
        server._overlay_layouts_store.update(orig_layouts_store)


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


def test_intro_settings_persist_without_resetting_other_sections(client, monkeypatch):
    # Pre-customize input/overlay/phone_companion in temp config
    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))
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


def test_full_settings_and_overlay_layout_persistence(client, monkeypatch):
    from src import server

    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))
    payload = {
        "ptt_binding": {"type": "gamepad", "deviceIndex": 1, "buttonIndex": 6, "label": "Wheel/Gamepad Button 6"},
        "tts_voice_en": "en-GB-ThomasNeural",
        "mic_device": "Microphone (Senary Audio)",
        "driver_name": "Max",
        "speaking_speed": 1.15,
        "radio_volume": 140,
        "intro_enabled": False,
        "spotter_enabled": False,
        "phone_companion_enabled": True,
    }
    res = client.post("/api/settings", json=payload)
    assert res.status_code == 200
    saved = res.json()["settings"]
    assert saved["ptt_binding"]["buttonIndex"] == 6
    assert saved["tts_voice_en"] == "en-GB-ThomasNeural"
    assert saved["mic_device"] == "Microphone (Senary Audio)"
    assert saved["driver_name"] == "Max"
    assert saved["intro_enabled"] is False
    assert saved["spotter_enabled"] is False

    reloaded = load_config(str(client.tmp_cfg_path))
    assert reloaded.input.ptt_button_index == 6
    assert reloaded.input.device_index == 1
    assert reloaded.ai.tts_voice_en == "en-GB-ThomasNeural"
    assert reloaded.audio.input_device_name == "Microphone (Senary Audio)"
    assert reloaded.ui.driver_name == "Max"
    assert reloaded.app.intro_enabled is False
    assert reloaded.phone_companion.enabled is True

    # Overlay layout saves to overlay_layout.json while keeping overlay.enabled false on fresh reload
    custom_widgets = [{"type": "position", "x": 10, "y": 15, "w": 20, "h": 14, "opacity": 85}]
    ov_res = client.post("/api/overlay/config", json={
        "enabled": True,
        "profile": "GT3 Endurance",
        "profiles": ["Race", "GT3 Endurance"],
        "widgets": custom_widgets,
    })
    assert ov_res.status_code == 200
    layout_file = client.tmp_cfg_path.parent / "overlay_layout.json"
    assert layout_file.exists()

    server._overlay_state["widgets"] = []
    server._overlay_state["enabled"] = True
    server._load_overlay_layout_store()
    assert server._overlay_state["profile"] == "GT3 Endurance"
    assert server._overlay_state["widgets"][0]["x"] == 10
    assert server._overlay_state["enabled"] is False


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


def test_audio_mix_ducking_settings_and_endpoints(client, monkeypatch):
    import base64
    import numpy as np

    # 1. Verify defaults in /api/settings
    res = client.get("/api/settings")
    assert res.status_code == 200
    data = res.json()
    assert data["audio_radio_volume"] == pytest.approx(1.35, abs=0.01)
    assert data["radio_volume"] == 135
    assert data["beep_volume"] == pytest.approx(1.0, abs=0.01)
    assert data["ducking_enabled"] is True
    assert data["ducking_level"] == pytest.approx(0.25, abs=0.01)
    assert "AC2-Win64-Shipping.exe" in data["ducking_processes"]
    assert data["output_device_name"] == "System default"

    # 2. Update audio & ducking fields and confirm persistence
    update_res = client.post("/api/settings", json={
        "audio_radio_volume": 1.6,
        "beep_volume": 1.25,
        "ducking_enabled": False,
        "ducking_level": 0.40,
        "ducking_processes": ["AC2-Win64-Shipping.exe", "acc.exe", "iracing.exe"],
        "output_device_name": "Headphones (Senary Audio)",
    })
    assert update_res.status_code == 200
    refetched = client.get("/api/settings").json()
    assert refetched["audio_radio_volume"] == pytest.approx(1.6, abs=0.01)
    assert refetched["radio_volume"] == 160
    assert refetched["beep_volume"] == pytest.approx(1.25, abs=0.01)
    assert refetched["ducking_enabled"] is False
    assert refetched["ducking_level"] == pytest.approx(0.40, abs=0.01)
    assert "iracing.exe" in refetched["ducking_processes"]
    assert refetched["output_device_name"] == "Headphones (Senary Audio)"

    reloaded = load_config(str(client.tmp_cfg_path))
    assert reloaded.audio.radio_volume == pytest.approx(1.6, abs=0.01)
    assert reloaded.audio.beep_volume == pytest.approx(1.25, abs=0.01)
    assert reloaded.audio.ducking_enabled is False
    assert reloaded.audio.ducking_level == pytest.approx(0.40, abs=0.01)
    assert reloaded.audio.output_device_name == "Headphones (Senary Audio)"

    # 3. Verify /api/audio/devices schema
    dev_res = client.get("/api/audio/devices")
    assert dev_res.status_code == 200
    dev_json = dev_res.json()
    assert "inputs" in dev_json and "outputs" in dev_json

    # 4. Verify manual WASAPI ducking endpoint respects ducking_enabled and toggles ducking state safely
    duck_disabled = client.post("/api/radio/duck", json={"active": True, "reason": "test_suite"})
    assert duck_disabled.status_code == 200
    assert duck_disabled.json()["is_ducked"] is False

    re_enable = client.post("/api/settings", json={"ducking_enabled": True})
    assert re_enable.status_code == 200
    duck_on = client.post("/api/radio/duck", json={"active": True, "reason": "test_suite"})
    assert duck_on.status_code == 200
    assert duck_on.json()["is_ducked"] is True
    duck_off = client.post("/api/radio/duck", json={"active": False, "reason": "test_suite"})
    assert duck_off.status_code == 200
    assert duck_off.json()["is_ducked"] is False

    # 5. Verify /api/audio/test and /api/radio/tts emit DSP WAV audio
    sample_pcm = (0.2 * np.sin(2 * np.pi * 1000 * np.linspace(0, 0.1, 2400))).astype(np.float32)
    fake_wav_uri = "data:audio/wav;base64," + base64.b64encode(b"RIFFfakewavpayload").decode("ascii")

    monkeypatch.setattr(server.radio_hub.player, "play", lambda *a, **kw: None)

    async def _fake_synth(text, voice, speaking_speed=1.05, include_squelch=True):
        return sample_pcm, 24000, fake_wav_uri

    monkeypatch.setattr(server.radio_hub, "synthesize_processed_radio", _fake_synth)

    test_res = client.post("/api/audio/test")
    assert test_res.status_code == 200
    tj = test_res.json()
    assert tj["status"] == "ok"
    assert tj["audio_base64"].startswith("data:audio/wav;base64,")
    assert tj["radio_volume"] == pytest.approx(1.6, abs=0.01)

    tts_res = client.post("/api/radio/tts", json={"text": "Box this lap", "voice": "en-GB-RyanNeural"})
    assert tts_res.status_code == 200
    assert tts_res.json()["audio_base64"].startswith("data:audio/wav;base64,")

    # 6. Verify Settings UI HTML includes new audio & ducking controls
    html = client.get("/").text
    for dom_id in (
        'id="slider-radio-volume"',
        'id="slider-beep-volume"',
        'id="select-output-device"',
        'id="toggle-ducking-enabled"',
        'id="slider-ducking-level"',
        'id="input-ducking-processes"',
        'id="btn-test-audio-ducking"',
    ):
        assert dom_id in html
