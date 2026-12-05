"""
Unit tests for Settings Sync endpoints in RaceEngAI.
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
    assert "<title>RaceEngAI</title>" in desktop_html
    assert 'id="splash-intro"' in desktop_html
    assert '<div class="splash-title-main">RACEENGAI</div>' in desktop_html
    assert "RACEENGAI" in desktop_html
    assert "RaceEng<span class=\"text-[#FF8000]\">AI</span>" in desktop_html
    assert "RACEENGAI <span class=\"text-[#FF8000]\">OVERLAY</span>" in desktop_html
    for setting_copy in (
        "Tampilkan HUD RaceEngAI di atas layar game",
        "Buat shortcut aplikasi RaceEngAI langsung di Desktop Windows.",
        "Tampilkan kokpit, live map, standings, dan radio RaceEngAI",
        "Agar HP dapat terhubung ke PC, RaceEngAI memerlukan izin Windows Firewall satu kali.",
        "Tampilkan animasi radio pembuka RaceEngAI saat aplikasi pertama kali dijalankan.",
    ):
        assert setting_copy in desktop_html
    splash_block = desktop_html.split('<div id="splash-intro"', 1)[1].split("<!-- Bottom Skip Hint -->", 1)[0]
    assert "PITVOICE PRO" not in splash_block
    for removed in ("STANDBY", "CH 01", "PIT WALL LINK", "splash-corner-label"):
        assert removed not in splash_block
    assert "playIntroRadioSFX" in desktop_html
    assert 'id="toggle-intro-pembuka"' in desktop_html
    assert "Putar ulang" in desktop_html

    phone_html = client.get("/phone").text
    assert "<title>RaceEngAI — Companion</title>" in phone_html
    assert "RaceEngAI — Companion" in phone_html
    assert "Menunggu koneksi RaceEngAI..." in phone_html
    assert "pitvoice" not in phone_html.lower()
    assert 'id="splash-intro"' not in phone_html
    assert "playIntroRadioSFX" not in phone_html


def test_audio_mix_ducking_settings_and_endpoints(client, monkeypatch):
    import base64
    import numpy as np

    # 1. Verify defaults in /api/settings (always-on 50% WASAPI ducking)
    res = client.get("/api/settings")
    assert res.status_code == 200
    data = res.json()
    assert data["audio_radio_volume"] == pytest.approx(1.35, abs=0.01)
    assert data["radio_volume"] == 135
    assert data["beep_volume"] == pytest.approx(1.0, abs=0.01)
    assert data["ducking_enabled"] is True
    assert data["ducking_level"] == pytest.approx(0.50, abs=0.01)
    assert "AC2-Win64-Shipping.exe" in data["ducking_processes"]
    assert data["output_device_name"] == "System default"

    # 2. Update audio mix & output device; verify locked 50% ducking cannot be disabled
    update_res = client.post("/api/settings", json={
        "audio_radio_volume": 1.6,
        "beep_volume": 1.25,
        "ducking_enabled": False,
        "ducking_level": 0.15,
        "ducking_processes": ["custom.exe"],
        "output_device_name": "Headphones (Senary Audio)",
    })
    assert update_res.status_code == 200
    refetched = client.get("/api/settings").json()
    assert refetched["audio_radio_volume"] == pytest.approx(1.6, abs=0.01)
    assert refetched["radio_volume"] == 160
    assert refetched["beep_volume"] == pytest.approx(1.25, abs=0.01)
    assert refetched["ducking_enabled"] is True
    assert refetched["ducking_level"] == pytest.approx(0.50, abs=0.01)
    assert "AC2-Win64-Shipping.exe" in refetched["ducking_processes"]
    assert refetched["output_device_name"] == "Headphones (Senary Audio)"

    reloaded = load_config(str(client.tmp_cfg_path))
    assert reloaded.audio.radio_volume == pytest.approx(1.6, abs=0.01)
    assert reloaded.audio.beep_volume == pytest.approx(1.25, abs=0.01)
    assert reloaded.audio.ducking_enabled is True
    assert reloaded.audio.ducking_level == pytest.approx(0.50, abs=0.01)
    assert reloaded.audio.output_device_name == "Headphones (Senary Audio)"

    # 3. Verify /api/audio/devices schema
    dev_res = client.get("/api/audio/devices")
    assert dev_res.status_code == 200
    dev_json = dev_res.json()
    assert "inputs" in dev_json and "outputs" in dev_json

    # 4. Verify always-on WASAPI ducking & playback queue endpoints toggle ducking state safely
    duck_on = client.post("/api/radio/duck", json={"active": True, "reason": "test_suite"})
    assert duck_on.status_code == 200
    assert duck_on.json()["is_ducked"] is True
    assert duck_on.json()["ducking_level"] == pytest.approx(0.50, abs=0.01)
    duck_off = client.post("/api/radio/duck", json={"active": False, "reason": "test_suite"})
    assert duck_off.status_code == 200
    assert duck_off.json()["is_ducked"] is False

    pb_on = client.post("/api/radio/playback", json={"active": True, "reason": "web_test"})
    assert pb_on.status_code == 200
    assert pb_on.json()["queue_busy"] is True
    assert pb_on.json()["is_ducked"] is True
    pb_off = client.post("/api/radio/playback", json={"active": False, "reason": "web_test"})
    assert pb_off.status_code == 200
    assert pb_off.json()["is_ducked"] is False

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
    assert tj["ducking_level"] == pytest.approx(0.50, abs=0.01)
    assert tj["radio_volume"] == pytest.approx(1.6, abs=0.01)
    # Clean up test duck holder after simulated /api/audio/test audio_base64
    client.post("/api/radio/duck", json={"active": False, "reason": "audio_test"})

    tts_res = client.post("/api/radio/tts", json={"text": "Box this lap", "voice": "en-GB-RyanNeural"})
    assert tts_res.status_code == 200
    assert tts_res.json()["audio_base64"].startswith("data:audio/wav;base64,")

    # 6. Verify Settings UI HTML keeps audio/output controls & removed manual ducking rows
    html = client.get("/").text
    assert "Atur tingkat volume suara AI Race Engineer dan radio." in html
    assert "sudah melewati DSP vocal presence" not in html
    for dom_id in (
        'id="slider-radio-volume"',
        'id="slider-beep-volume"',
        'id="select-mic-device"',
        'id="select-output-device"',
        'id="toggle-spotter-enabled"',
    ):
        assert dom_id in html
    for removed_id in (
        'id="toggle-ducking-enabled"',
        'id="slider-ducking-level"',
        'id="input-ducking-processes"',
        'id="btn-test-audio-ducking"',
    ):
        assert removed_id not in html


def test_race_updates_settings_sync_and_preview_ui(client, monkeypatch):
    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))

    # Customize sibling sections so we can verify no clobbering on save
    cfg = telemetry_hub.config
    cfg.input.ptt_button_index = 5
    cfg.overlay.enabled = True
    cfg.phone_companion.enabled = True
    cfg.phone_companion.port = 8777

    # Default schema exposed cleanly
    get_res = client.get("/api/settings").json()
    assert get_res["race_updates_enabled"] is True
    assert get_res["race_updates_frequency"] == "normal"

    # Update toggle + frequency via POST /api/settings
    post_res = client.post(
        "/api/settings",
        json={"race_updates_enabled": False, "race_updates_frequency": "frequent"},
    )
    assert post_res.status_code == 200
    body = post_res.json()["settings"]
    assert body["race_updates_enabled"] is False
    assert body["race_updates_frequency"] == "frequent"

    # Reload from config.yaml -> persisted without clobbering other sections
    reloaded = load_config(str(client.tmp_cfg_path))
    assert reloaded.race_updates.enabled is False
    assert reloaded.race_updates.frequency == "frequent"
    assert reloaded.input.ptt_button_index == 5
    assert reloaded.overlay.enabled is True
    assert reloaded.phone_companion.port == 8777

    # Re-enable with calm preset
    post_res2 = client.post(
        "/api/settings",
        json={"race_updates_enabled": True, "race_updates_frequency": "calm"},
    )
    assert post_res2.status_code == 200
    assert post_res2.json()["settings"]["race_updates_frequency"] == "calm"

    # Verify standalone Race Updates card & controls exist in preview.html
    html = client.get("/").text
    assert "Race Updates" in html
    assert 'id="toggle-race-updates-enabled"' in html
    assert 'id="race-updates-freq-pills"' in html
    assert "onRaceUpdatesFrequencyChange('calm')" in html
    assert "onRaceUpdatesFrequencyChange('normal')" in html
    assert "onRaceUpdatesFrequencyChange('frequent')" in html


def test_radio_hub_enqueue_periodic_update_broadcast_and_history(client, monkeypatch):
    import asyncio
    import numpy as np
    from src.proactive_watcher import ProactiveAlert

    async def _fake_synth(text, voice, speaking_speed=1.05, include_squelch=True):
        pcm = (0.1 * np.ones(120, dtype=np.float32))
        return pcm, 24000, None

    monkeypatch.setattr(server.radio_hub, "synthesize_processed_radio", _fake_synth)
    monkeypatch.setattr(server.radio_hub.player, "play", lambda *a, **kw: None)

    orig_text = server.radio_hub.latest_radio_text
    orig_history = list(server.radio_hub.radio_history)
    orig_state = server.radio_hub.current_state
    orig_in_flight = server.radio_hub._periodic_update_in_flight
    try:
        server.radio_hub.current_state = "IDLE"
        server.radio_hub._periodic_update_in_flight = False
        server.radio_hub.radio_history.clear()
        alert = ProactiveAlert(
            priority=3,
            event_type="periodic_tyres",
            message_text="Tyres looking good, pressures averaging 27.0 PSI.",
        )
        asyncio.run(server.radio_hub.enqueue_periodic_update(alert))
        assert server.radio_hub.latest_radio_text == alert.message_text
        assert len(server.radio_hub.radio_history) >= 1
        last_entry = server.radio_hub.radio_history[-1]
        assert last_entry["role"] == "engineer"
        assert last_entry["sender"] == server.radio_hub.get_active_voice_profile().display_name
        assert last_entry["source"] == "proactive_update"
        assert last_entry["text"] == alert.message_text
        assert last_entry.get("tag") == "UPDATE"
    finally:
        server.radio_hub.latest_radio_text = orig_text
        server.radio_hub.radio_history = orig_history
        server.radio_hub.current_state = orig_state
        server.radio_hub._periodic_update_in_flight = orig_in_flight


def test_server_broadcast_loop_proactive_not_blocked_by_clear_spotter(client, monkeypatch):
    import asyncio
    from src.telemetry import TelemetrySnapshot

    # Simulate realistic ACC on-track sequence starting at lap 2 -> advancing past lap threshold ("frequent")
    snap_lap2 = TelemetrySnapshot(
        is_live=True,
        acc_status=2,
        is_in_pit=False,
        speed_kmh=185.0,
        steer_angle=0.02,
        brake_input=0.0,
        completed_laps=2,
        tyres_psi=[27.0, 27.0, 27.0, 27.0],
        tyres_temp=[85.0, 85.0, 85.0, 85.0],
        fuel_liters=30.0,
        fuel_per_lap=2.5,
        used_fuel=5.0,
        active_cars=10,
        position=3,
        road_temp=30.0,
        air_temp=22.0,
        brake_temps=[400.0, 400.0, 350.0, 350.0],
    )
    snap_lap3 = TelemetrySnapshot(
        is_live=True,
        acc_status=2,
        is_in_pit=False,
        speed_kmh=190.0,
        steer_angle=0.01,
        brake_input=0.0,
        completed_laps=3,  # +1 lap triggers "frequent"
        tyres_psi=[27.0, 27.0, 27.0, 27.0],
        tyres_temp=[85.0, 85.0, 85.0, 85.0],
        fuel_liters=27.5,
        fuel_per_lap=2.5,
        used_fuel=7.5,
        active_cars=10,
        position=3,
        road_temp=30.0,
        air_temp=22.0,
        brake_temps=[400.0, 400.0, 350.0, 350.0],
    )
    snaps = [snap_lap2, snap_lap2, snap_lap3]
    idx = [0]

    class _SeqProvider:
        def get_snapshot(self):
            s = snaps[min(idx[0], len(snaps) - 1)]
            idx[0] += 1
            return s

    enqueued_alerts = []

    async def _fake_enqueue_periodic(alert):
        enqueued_alerts.append(alert)

    orig_state = server.radio_hub.current_state
    orig_in_flight = server.radio_hub._periodic_update_in_flight
    orig_freq = telemetry_hub.config.race_updates.frequency
    orig_enabled = telemetry_hub.config.race_updates.enabled
    try:
        client.post("/api/settings", json={"race_updates_enabled": True, "race_updates_frequency": "frequent"})
        telemetry_hub.set_provider(_SeqProvider())
        server.radio_hub.current_state = "IDLE"
        server.radio_hub._periodic_update_in_flight = False
        server.radio_hub.spotter_engine.reset()
        server.radio_hub.proactive_watcher.reset_periodic_state()
        assert server.radio_hub.spotter_engine.confirmed_state == "CLEAR"

        monkeypatch.setattr(server.radio_hub, "enqueue_periodic_update", _fake_enqueue_periodic)

        async def _run_two_ticks():
            telemetry_hub.is_running = True
            telemetry_hub.poll_interval = 0.01
            task = asyncio.create_task(telemetry_hub.broadcast_loop())
            await asyncio.sleep(0.08)
            telemetry_hub.is_running = False
            await asyncio.wait_for(task, timeout=1.0)

        asyncio.run(_run_two_ticks())
        assert len(enqueued_alerts) >= 1
        assert enqueued_alerts[0].event_type.startswith("periodic_")
    finally:
        telemetry_hub.is_running = False
        server.radio_hub.current_state = orig_state
        server.radio_hub._periodic_update_in_flight = orig_in_flight
        telemetry_hub.config.race_updates.frequency = orig_freq
        telemetry_hub.config.race_updates.enabled = orig_enabled


def test_voice_engine_and_engineer_style_endpoints_and_ui(client, monkeypatch, tmp_path):
    from unittest.mock import patch

    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))

    # 1. GET /api/settings includes defaults
    init_cfg = client.get("/api/settings").json()
    assert init_cfg["tts_engine"] in ("cloud", "local")
    assert "tts_voice_local" in init_cfg
    assert init_cfg["engineer_style"] in ("concise", "natural", "detailed", "adaptive")

    # 2. Switch to Local + detailed -> updates live engineer & persists atomically
    res = client.post(
        "/api/settings",
        json={
            "tts_engine": "local",
            "tts_voice_local": "bm_daniel",
            "engineer_style": "detailed",
        },
    )
    assert res.status_code == 200
    body = res.json()["settings"]
    assert body["tts_engine"] == "local"
    assert body["tts_voice_local"] == "bm_daniel"
    assert body["engineer_style"] == "detailed"
    assert server.radio_hub.engineer.config.ai.engineer_style == "detailed"

    reloaded = load_config(str(client.tmp_cfg_path))
    assert reloaded.ai.tts_engine == "local"
    assert reloaded.ai.tts_voice_local == "bm_daniel"
    assert reloaded.ai.engineer_style == "detailed"

    # 3. Switching back to Cloud unloads Local Kokoro session cleanly
    with patch.object(server.radio_hub.tts.local, "unload") as unload_mock:
        res2 = client.post("/api/settings", json={"tts_engine": "cloud", "engineer_style": "adaptive"})
        assert res2.status_code == 200
        assert res2.json()["settings"]["tts_engine"] == "cloud"
        assert unload_mock.called

    # 4. GET /api/tts/local/status schema
    st = client.get("/api/tts/local/status")
    assert st.status_code == 200
    st_json = st.json()
    for k in ("available", "downloading", "progress_pct", "size_mb", "error", "voices"):
        assert k in st_json
    assert any(v["id"] == "bm_george" for v in st_json["voices"])

    # 5. preview.html exposes Voice Engine, Local Model Box, Gaya Bicara Engineer, & Kokoro voices
    html = client.get("/").text
    for expected in (
        'id="tts-engine-pills"',
        'id="local-tts-model-box"',
        'id="btn-download-local-tts"',
        'id="engineer-style-pills"',
        "Cloud (Ringan)",
        "Local (Instan)",
        "Unduh Model Suara (~88 MB)",
        "Model suara lokal siap digunakan",
        "Khusus Bahasa Inggris",
        "Gaya Bicara Engineer",
        "Singkat",
        "Natural",
        "Detail",
        "Kombinasi",
        "George — British Engineer",
    ):
        assert expected in html


def test_settings_page_unified_grid_and_toggles(client, monkeypatch):
    import re

    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))
    html = client.get("/").text

    assert ".setting-row {" in html
    assert "grid-template-columns: minmax(0, 1fr) minmax(380px, 460px);" in html
    assert ".race-toggle" in html
    assert "#FF8000" in html

    setting_block = html.split('id="view-content-4"', 1)[1].split('id="mic-check-modal"', 1)[0]
    assert "Aktifkan Voice Greeting" not in setting_block
    assert setting_block.count('class="setting-row') >= 18
    assert setting_block.count('class="race-toggle"') == 6
    checkbox_inputs = re.findall(r'<input\s+type="checkbox"[^>]*>', setting_block)
    assert len(checkbox_inputs) == 6
    for tid in (
        'id="check-startup-greeting"',
        'id="toggle-spotter-enabled"',
        'id="toggle-race-updates-enabled"',
        'id="toggle-ingame-overlay"',
        'id="toggle-show-on-phone"',
        'id="toggle-intro-pembuka"',
    ):
        assert tid in setting_block

    # Toggling Greeting persists cleanly to config.yaml via /api/settings
    res_on = client.post("/api/settings", json={"startup_greeting": True})
    assert res_on.status_code == 200
    assert res_on.json()["settings"]["startup_greeting"] is True
    assert client.get("/api/settings").json()["startup_greeting"] is True
    assert load_config(str(client.tmp_cfg_path)).ui.startup_greeting is True

    res_off = client.post("/api/settings", json={"startup_greeting": False})
    assert res_off.status_code == 200
    assert res_off.json()["settings"]["startup_greeting"] is False
    assert load_config(str(client.tmp_cfg_path)).ui.startup_greeting is False


def test_ui_language_persistence_api_and_frontend_contract(client, monkeypatch):
    from src.config import AIConfig

    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))

    # Default AppConfig TTS engine is 'cloud'; UI language must stay independent of speech language & TTS engine
    assert AIConfig().tts_engine == "cloud"
    init_res = client.get("/api/settings")
    assert init_res.status_code == 200
    init_cfg = init_res.json()
    assert init_cfg["ui_language"] == "id"
    assert init_cfg["language"] == "en"
    initial_tts_engine = init_cfg["tts_engine"]
    assert initial_tts_engine in ("cloud", "local")

    # Toggle UI language -> 'en' must persist without modifying AI speech language or TTS engine
    res_en = client.post("/api/settings", json={"ui_language": "en"})
    assert res_en.status_code == 200
    s_en = res_en.json()["settings"]
    assert s_en["ui_language"] == "en"
    assert s_en["language"] == "en"
    assert s_en["tts_engine"] == initial_tts_engine
    assert load_config(str(client.tmp_cfg_path)).app.ui_language == "en"

    # Toggle back to 'id' -> persists cleanly and reports across history/phone endpoints
    res_id = client.post("/api/settings", json={"ui_language": "id"})
    assert res_id.status_code == 200
    assert res_id.json()["settings"]["ui_language"] == "id"
    assert load_config(str(client.tmp_cfg_path)).app.ui_language == "id"

    hist_res = client.get("/api/radio/history")
    assert hist_res.status_code == 200
    assert hist_res.json()["ui_language"] == "id"

    # Desktop & Phone HTML expose offline i18n dictionaries, switcher pills, WS sync, and clean audio selects
    desktop_html = client.get("/").text
    for marker in (
        'id="ui-language-pills"',
        'data-ui-lang="en"',
        'data-ui-lang="id"',
        "onUiLanguageChange",
        "applyLanguage",
        "const I18N = {",
        "ui_language_changed",
        '<option value="" selected>System default</option>',
        "opt.text = dev.cleanName;",
    ):
        assert marker in desktop_html
    assert "[${dev.hostapi}]" not in desktop_html

    phone_html = client.get("/phone").text
    for marker in (
        "const PHONE_I18N = {",
        "applyPhoneLanguage",
        "ui_language_changed",
    ):
        assert marker in phone_html

    # Audio devices endpoint returns valid structure
    dev_res = client.get("/api/audio/devices")
    assert dev_res.status_code == 200
    dev_json = dev_res.json()
    assert "inputs" in dev_json and "outputs" in dev_json


def test_local_voice_preview_no_cloud_fallback_when_model_missing(client, monkeypatch, tmp_path):
    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))

    missing_dir = tmp_path / "kokoro_missing"
    missing_dir.mkdir(parents=True, exist_ok=True)
    local_tts = server.radio_hub.tts.local
    monkeypatch.setattr(local_tts, "model_dir", missing_dir)
    monkeypatch.setattr(local_tts, "_kokoro", None)
    monkeypatch.setattr(local_tts, "_cached_bundle_meta", None)

    # Ensure Cloud Edge-TTS is NEVER invoked during local preview
    async def _fail_if_cloud_called(*args, **kwargs):
        raise AssertionError("Silent Cloud Edge-TTS fallback must not occur when tts_engine=='local'")

    monkeypatch.setattr(server.radio_hub.tts.cloud, "synthesize_to_pcm", _fail_if_cloud_called)

    client.post("/api/settings", json={"tts_engine": "local", "language": "en"})

    for vid in ("bm_george", "bm_daniel", "bm_lewis", "am_michael", "af_heart"):
        res = client.post("/api/voice/preview", json={"tts_engine": "local", "voice_id": vid})
        assert res.status_code == 409
        body = res.json()
        assert body["ok"] is False
        assert body["reason"] == "model_not_installed"
        assert body["voice_id"] == vid
        assert "audio_base64" not in body or body.get("audio_base64") is None

    # /api/radio/tts with tts_engine="local" also refuses silent cloud fallback when model is missing
    tts_res = client.post(
        "/api/radio/tts",
        json={"text": "Radio check", "voice": "bm_daniel", "tts_engine": "local"},
    )
    assert tts_res.status_code == 409
    assert tts_res.json()["reason"] == "model_not_installed"

    # Frontend HTML contains localized inline notices, button ID, and /api/voice/preview wiring
    html = client.get("/").text
    assert 'id="btn-listen-voice"' in html
    assert 'id="voice-preview-notice"' in html
    assert "/api/voice/preview" in html
    assert "Unduh model suara Kokoro (~88 MB) terlebih dahulu untuk mendengarkan pratinjau suara lokal." in html
    assert "Download the Kokoro voice model (~88 MB) first to preview local voices." in html
    assert "updateListenButtonState" in html


def test_local_voice_switching_wires_exact_kokoro_voice_for_preview_and_live(client, monkeypatch, tmp_path):
    import asyncio
    from unittest.mock import MagicMock
    import numpy as np

    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))

    ready_dir = tmp_path / "kokoro_ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    (ready_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-onnx-model")
    tmp_npz = ready_dir / "voices-v1.0.tmp.npz"
    all_voices = ("bm_george", "bm_daniel", "bm_lewis", "am_michael", "af_heart")
    np.savez(
        str(tmp_npz),
        **{vid: np.full((8, 1, 4), float(idx + 1), dtype=np.float32) for idx, vid in enumerate(all_voices)},
    )
    tmp_npz.replace(ready_dir / "voices-v1.0.bin")

    local_tts = server.radio_hub.tts.local
    monkeypatch.setattr(local_tts, "model_dir", ready_dir)
    monkeypatch.setattr(local_tts, "_kokoro", None)
    monkeypatch.setattr(local_tts, "_cached_bundle_meta", None)
    monkeypatch.setattr(local_tts, "deps_available", lambda: True)

    async def _fail_if_cloud_called(*args, **kwargs):
        raise AssertionError("Cloud Edge-TTS must not run when Local Kokoro is ready")

    monkeypatch.setattr(server.radio_hub.tts.cloud, "synthesize_to_pcm", _fail_if_cloud_called)

    create_calls = []
    fake_kokoro = MagicMock()
    fake_kokoro.get_voices.return_value = list(all_voices)

    def _fake_kokoro_create(text, voice, speed=1.0, lang="en-gb"):
        create_calls.append((voice, speed, lang, text))
        tone_map = {vid: 240.0 + (idx * 110.0) for idx, vid in enumerate(all_voices)}
        freq = tone_map[voice]
        t = np.linspace(0, 0.08, 1920, endpoint=False)
        pcm = (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        return pcm, 24000

    fake_kokoro.create.side_effect = _fake_kokoro_create
    monkeypatch.setattr(local_tts, "_load_kokoro_unlocked", lambda: fake_kokoro)

    # 1. Switching Local voices in preview passes exact voice_id to kokoro.create & caches distinct WAVs
    preview_b64_by_voice = {}
    for vid in ("bm_george", "bm_daniel", "am_michael", "af_heart"):
        res = client.post(
            "/api/voice/preview",
            json={"tts_engine": "local", "voice_id": vid, "speaking_speed": 1.05},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        assert body["tts_engine"] == "local"
        assert body["voice_id"] == vid
        assert body["cached"] is False
        assert body["audio_base64"].startswith("data:audio/wav;base64,")
        assert create_calls[-1][0] == vid
        assert (client.tmp_cfg_path.parent / "preview_cache" / f"local_{vid}_v1.wav").exists()
        preview_b64_by_voice[vid] = body["audio_base64"]

    # Every preview audio payload is distinct across voices
    assert len(set(preview_b64_by_voice.values())) == 4

    # Repeat preview click hits preview_cache/{voice_id}.wav without re-invoking kokoro.create
    calls_before_cached = len(create_calls)
    res_cached = client.post(
        "/api/voice/preview",
        json={"tts_engine": "local", "voice_id": "bm_daniel", "speaking_speed": 1.05},
    )
    assert res_cached.status_code == 200
    assert res_cached.json()["cached"] is True
    assert res_cached.json()["audio_base64"] == preview_b64_by_voice["bm_daniel"]
    assert len(create_calls) == calls_before_cached

    # 2. Live AI Engineer synthesis strictly uses updated config.ai.tts_voice_local
    monkeypatch.setattr(
        server.radio_hub.engineer,
        "process_query",
        lambda *a, **kw: ("Tyre pressures look optimal.", True, {"offline": False}),
    )
    for vid in ("bm_george", "bm_daniel", "am_michael", "af_heart"):
        upd = client.post("/api/settings", json={"tts_engine": "local", "tts_voice_local": vid, "language": "en"})
        assert upd.status_code == 200
        assert server.radio_hub.config.ai.tts_voice_local == vid
        assert server.global_ptt_listener.profile["voice"] == vid

        # Even if a caller passes the default Cloud voice string, local synthesis must use config.ai.tts_voice_local
        pcm, sr, b64 = asyncio.run(
            server.radio_hub.synthesize_processed_radio(
                "Box this lap.",
                voice="en-GB-RyanNeural",
                speaking_speed=1.10,
                include_squelch=False,
            )
        )
        assert pcm is not None and sr == 24000 and b64
        assert create_calls[-1][0] == vid

        qres = client.post("/api/radio/query", json={"query": "How are tyres?", "language": "en"})
        assert qres.status_code == 200
        assert qres.json()["audio_base64"]
        assert create_calls[-1][0] == vid


def test_settings_switch_non_blocking_grace_period_and_unified_preview_cache(client, monkeypatch, tmp_path):
    import threading
    import time
    from unittest.mock import MagicMock
    import numpy as np

    monkeypatch.setenv("PITVOICE_DATA_DIR", str(client.tmp_cfg_path.parent))

    ready_dir = tmp_path / "kokoro_fast"
    ready_dir.mkdir(parents=True, exist_ok=True)
    (ready_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake-onnx")
    tmp_npz = ready_dir / "voices-v1.0.tmp.npz"
    all_voices = ("bm_george", "bm_daniel", "bm_lewis", "am_michael", "af_heart")
    np.savez(
        str(tmp_npz),
        **{vid: np.full((8, 1, 4), float(idx + 1), dtype=np.float32) for idx, vid in enumerate(all_voices)},
    )
    tmp_npz.replace(ready_dir / "voices-v1.0.bin")

    local_tts = server.radio_hub.tts.local
    monkeypatch.setattr(local_tts, "model_dir", ready_dir)
    monkeypatch.setattr(local_tts, "_kokoro", None)
    monkeypatch.setattr(local_tts, "_cached_bundle_meta", None)
    monkeypatch.setattr(local_tts, "_prewarm_thread", None)
    monkeypatch.setattr(local_tts, "deps_available", lambda: True)
    monkeypatch.setattr(local_tts, "idle_unload_delay_s", 180.0)

    load_count = 0
    create_calls = []
    fake_kokoro = MagicMock()
    fake_kokoro.get_voices.return_value = list(all_voices)

    def _fake_create(text, voice, speed=1.0, lang="en-gb"):
        create_calls.append((voice, speed, lang, text))
        t = np.linspace(0, 0.06, 1440, endpoint=False)
        return (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), 24000

    fake_kokoro.create.side_effect = _fake_create

    def _slow_kokoro_load():
        nonlocal load_count
        if local_tts._kokoro is not None:
            return local_tts._kokoro
        time.sleep(0.25)
        load_count += 1
        local_tts._kokoro = fake_kokoro
        return fake_kokoro

    monkeypatch.setattr(local_tts, "_load_kokoro_unlocked", _slow_kokoro_load)

    try:
        # 1. Switching to local returns immediately (<0.15s) and warms ONNX in background
        t0 = time.perf_counter()
        res_local = client.post(
            "/api/settings",
            json={"tts_engine": "local", "tts_voice_local": "bm_lewis", "language": "en"},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res_local.status_code == 200
        assert elapsed_ms < 150.0
        th = local_tts._prewarm_thread
        assert th is not None
        th.join(timeout=2.0)
        assert load_count == 1
        assert local_tts._kokoro is fake_kokoro

        # 2. local -> cloud -> local within 180s grace period keeps session in RAM with zero reload
        t1 = time.perf_counter()
        res_cloud = client.post("/api/settings", json={"tts_engine": "cloud"})
        assert res_cloud.status_code == 200
        assert (time.perf_counter() - t1) < 0.15
        assert local_tts._kokoro is fake_kokoro
        assert local_tts._unload_timer is not None

        res_back = client.post("/api/settings", json={"tts_engine": "local"})
        assert res_back.status_code == 200
        assert local_tts._unload_timer is None
        assert local_tts._kokoro is fake_kokoro
        assert load_count == 1

        # 3. Unified preview_cache serves Local WAV immediately even while _kokoro_lock is busy
        first_local = client.post("/api/voice/preview", json={"tts_engine": "local", "voice_id": "bm_lewis"})
        assert first_local.status_code == 200
        assert first_local.json()["cached"] is False
        cached_file = client.tmp_cfg_path.parent / "preview_cache" / "local_bm_lewis_v1.wav"
        assert cached_file.exists()

        calls_before = len(create_calls)
        lock_holder_ready = threading.Event()
        release_lock = threading.Event()

        def _hold_kokoro_lock():
            with local_tts._kokoro_lock:
                lock_holder_ready.set()
                release_lock.wait(timeout=1.5)

        blocker = threading.Thread(target=_hold_kokoro_lock, daemon=True)
        blocker.start()
        assert lock_holder_ready.wait(timeout=1.0)
        try:
            t_hit = time.perf_counter()
            hit_local = client.post("/api/voice/preview", json={"tts_engine": "local", "voice_id": "bm_lewis"})
            assert (time.perf_counter() - t_hit) < 0.15
            assert hit_local.status_code == 200
            assert hit_local.json()["cached"] is True
            assert hit_local.json()["source"] == "preview_cache"
            assert hit_local.json()["audio_base64"] == first_local.json()["audio_base64"]
            assert len(create_calls) == calls_before
        finally:
            release_lock.set()
            blocker.join(timeout=1.5)

        # 4. Unified Cloud preview cache:
        #    (a) Unbundled voice (Sonia) hits Edge-TTS once -> saves cloud_en-GB-SoniaNeural_v1.wav -> instant hit 2nd time
        cloud_calls = 0

        async def _fake_cloud_synth(text, voice="en-GB-RyanNeural", rate="+0%"):
            nonlocal cloud_calls
            cloud_calls += 1
            t = np.linspace(0, 0.06, 1440, endpoint=False)
            return (0.2 * np.sin(2 * np.pi * 520.0 * t)).astype(np.float32), 24000

        monkeypatch.setattr(server.radio_hub.tts.cloud, "synthesize_to_pcm", _fake_cloud_synth)

        c1 = client.post("/api/voice/preview", json={"tts_engine": "cloud", "voice_id": "en-GB-SoniaNeural"})
        assert c1.status_code == 200
        assert c1.json()["cached"] is False
        assert c1.json()["source"] == "edge_tts"
        assert (client.tmp_cfg_path.parent / "preview_cache" / "cloud_en-GB-SoniaNeural_v1.wav").exists()
        assert cloud_calls == 1

        c2 = client.post("/api/voice/preview", json={"tts_engine": "cloud", "voice_id": "en-GB-SoniaNeural"})
        assert c2.status_code == 200
        assert c2.json()["cached"] is True
        assert c2.json()["source"] == "preview_cache"
        assert cloud_calls == 1

        #    (b) Bundled voice (Ryan -> ryan_sample.mp3) decodes offline sample & caches WAV with zero Edge-TTS calls
        b1 = client.post("/api/voice/preview", json={"tts_engine": "cloud", "voice_id": "en-GB-RyanNeural"})
        assert b1.status_code == 200
        assert b1.json()["source"] == "bundled_sample"
        assert b1.json()["audio_base64"].startswith("data:audio/wav;base64,")
        assert (client.tmp_cfg_path.parent / "preview_cache" / "cloud_en-GB-RyanNeural_v1.wav").exists()
        assert cloud_calls == 1

        b2 = client.post("/api/voice/preview", json={"tts_engine": "cloud", "voice_id": "en-GB-RyanNeural"})
        assert b2.status_code == 200
        assert b2.json()["cached"] is True
        assert b2.json()["source"] == "preview_cache"
        assert cloud_calls == 1

        # 5. Frontend UI contracts for instant switch, loading label, and overlap cancellation
        html = client.get("/").text
        for marker in (
            'id="btn-listen-voice-label"',
            "btn_listen_loading: 'Loading...'",
            "btn_listen_loading: 'Memuat...'",
            "cancelInFlightPreview",
            "stopActivePreviewPlayback",
            "setListenButtonLoading",
        ):
            assert marker in html
    finally:
        local_tts.cancel_idle_unload()
