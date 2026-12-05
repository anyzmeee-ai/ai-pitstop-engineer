"""
Unit tests for Radio & AI Voice Communication endpoints in PitVoice Pro.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from pathlib import Path
import sys

# Ensure pitvoice-core root is in sys.path
_CORE_DIR = Path(__file__).resolve().parent.parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from src.server import app, telemetry_hub, radio_hub
from src.telemetry import MockTelemetryProvider


@pytest.fixture
def client():
    telemetry_hub.set_provider(MockTelemetryProvider())
    with TestClient(app) as test_client:
        yield test_client


def test_radio_query_endpoint(client):
    # Test query handling with fast-path deterministic rules (tyres)
    response = client.post("/api/radio/query", json={
        "query": "How are the tyres?",
        "driver_name": "Zidane",
        "generate_audio": False
    })
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert "tyre" in data["reply"].lower() or "psi" in data["reply"].lower()
    assert data["is_fast"] is True


def test_radio_websocket_ptt_flow(client):
    with client.websocket_connect("/ws/radio") as ws:
        # Send PTT start event
        ws.send_json({"type": "ptt_start"})
        msg1 = ws.receive_json()
        assert msg1["type"] == "ptt_state"
        assert msg1["state"] in ["DRIVER_SPEAKING", "LISTENING"]

        # Send PTT stop event
        ws.send_json({"type": "ptt_stop"})
        msg2 = ws.receive_json()
        assert msg2["type"] == "ptt_state"
        assert msg2["state"] in ["PROCESSING", "IDLE"]


def test_radio_offline_graceful_status(client):
    import base64
    from src.speech import OFFLINE_RADIO_MESSAGE

    # Simulate Groq client throwing network unreachable during /api/radio/transcribe
    mock_stt_client = MagicMock()
    mock_stt_client.audio.transcriptions.create.side_effect = OSError("getaddrinfo failed")
    orig_stt_client = radio_hub.stt._client
    radio_hub.stt._client = mock_stt_client
    try:
        audio_b64 = base64.b64encode(b"\x00" * 1024).decode("ascii")
        res = client.post("/api/radio/transcribe", json={"audio_base64": audio_b64, "mime_type": "audio/webm"})
        assert res.status_code == 200
        data = res.json()
        assert data["text"] == ""
        assert data["offline"] is True
        assert data["message"] == OFFLINE_RADIO_MESSAGE
    finally:
        radio_hub.stt._client = orig_stt_client

    # Simulate Groq LLM unreachable during /api/radio/query deep reasoning fallback
    mock_llm_client = MagicMock()
    mock_llm_client.chat.completions.create.side_effect = OSError("network is unreachable")
    orig_llm_client = radio_hub.engineer._groq_client
    radio_hub.engineer._groq_client = mock_llm_client
    try:
        res_q = client.post("/api/radio/query", json={
            "query": "Should I adjust aero balance for high speed corners?",
            "driver_name": "Zidane",
            "generate_audio": False,
        })
        assert res_q.status_code == 200
        q_data = res_q.json()
        assert q_data["reply"] == OFFLINE_RADIO_MESSAGE
        assert q_data["stats"]["offline"] is True
    finally:
        radio_hub.engineer._groq_client = orig_llm_client


def test_startup_greeting_and_ptt_wait_on_kokoro_no_elena_clash(client, tmp_path, caplog):
    import copy
    import logging
    import numpy as np
    from src import server
    from src.speech import KOKORO_MODEL_FILENAME, KOKORO_VOICES_FILENAME

    (tmp_path / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (tmp_path / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    orig_cfg = copy.deepcopy(radio_hub.config)
    orig_history = list(radio_hub.radio_history)
    orig_model_dir = radio_hub.tts.local.model_dir
    orig_kokoro = radio_hub.tts.local._kokoro
    orig_state = radio_hub.current_state

    fake_kokoro = MagicMock()
    fake_kokoro.get_voices.return_value = ["bm_george", "am_michael", "af_heart"]
    fake_kokoro.create.return_value = (0.2 * np.ones(640, dtype=np.float32), 24000)

    def _slow_load():
        if radio_hub.tts.local._kokoro is not None:
            return radio_hub.tts.local._kokoro
        import time
        time.sleep(0.08)
        radio_hub.tts.local._kokoro = fake_kokoro
        return fake_kokoro

    async def _fail_cloud(*args, **kwargs):
        raise AssertionError("Cloud Edge-TTS must NOT run while Local Kokoro am_michael is active!")

    try:
        radio_hub.current_state = "IDLE"
        radio_hub.radio_history.clear()
        radio_hub.tts.local.model_dir = tmp_path
        radio_hub.tts.local._kokoro = None
        radio_hub.config.app.language = "en"
        radio_hub.config.ai.tts_engine = "local"
        radio_hub.config.ai.tts_voice_local = "am_michael"
        radio_hub.config.ai.tts_voice_en = "en-GB-SoniaNeural"
        radio_hub.config.ui.driver_name = "Zidane"
        radio_hub.config.ui.engineer_name = "Elena"
        radio_hub.sync_audio_config()

        with caplog.at_level(logging.INFO, logger="raceeng.server"), \
             patch.object(radio_hub.tts.local, "deps_available", return_value=True), \
             patch.object(radio_hub.tts.local, "_load_kokoro_unlocked", side_effect=_slow_load), \
             patch.object(radio_hub.tts.cloud, "synthesize_to_pcm", side_effect=_fail_cloud):
            # Trigger startup pre-warm right before greeting fires
            th = radio_hub.tts.prewarm_local_async()
            assert th is not None

            g_res = client.post("/api/radio/greeting", json={"driver_name": "Zidane", "generate_audio": True})
            assert g_res.status_code == 200
            g_data = g_res.json()
            assert g_data["cancelled"] is False
            assert g_data["role"] == "engineer"
            assert g_data["sender"] == "Michael"
            assert g_data["engine"] == "local"
            assert g_data["voice_id"] == "am_michael"
            assert g_data["source"] == "greeting"
            assert "Michael" in g_data["text"]
            assert "Elena" not in g_data["text"]
            assert g_data["audio_base64"]

            q_res = client.post("/api/radio/query", json={
                "query": "How are my tyres?",
                "driver_name": "Zidane",
                "engineer_name": "Elena",  # Stale UI name ignored by server single source of truth
                "voice": "en-GB-SoniaNeural",
                "generate_audio": True,
            })
            assert q_res.status_code == 200
            q_data = q_res.json()
            assert q_data["sender"] == "Michael"
            assert q_data["engine"] == "local"
            assert q_data["voice_id"] == "am_michael"
            assert q_data["source"] == "ptt_engineer"
            assert q_data["audio_base64"]

            th.join(timeout=2.0)

        # Verify unified /api/radio/history schema across all items
        h_res = client.get("/api/radio/history")
        assert h_res.status_code == 200
        h_data = h_res.json()
        assert h_data["engineer_name"] == "Michael"
        assert len(h_data["history"]) >= 3
        for item in h_data["history"]:
            for key in ("role", "sender", "engine", "voice_id", "text", "timestamp", "source"):
                assert key in item
            assert not item["sender"].startswith("Driver (")
            assert not item["sender"].startswith("Race Engineer (")
            assert item["sender"] != "Elena"

        # Verify diagnostic [RADIO-DISPATCH] logs
        assert "[RADIO-DISPATCH] source=greeting engine=local voice_id=am_michael speaker=Michael" in caplog.text
        assert "[RADIO-DISPATCH] source=ptt engine=local voice_id=am_michael speaker=Michael" in caplog.text
    finally:
        radio_hub.current_state = orig_state
        radio_hub.tts.local.cancel_idle_unload()
        radio_hub.tts.local.model_dir = orig_model_dir
        radio_hub.tts.local._kokoro = orig_kokoro
        radio_hub.config = orig_cfg
        telemetry_hub.config = orig_cfg
        radio_hub.sync_audio_config()
        radio_hub.radio_history = orig_history


def test_pending_greeting_cancelled_when_ptt_starts():
    import asyncio
    import copy
    orig_cfg = copy.deepcopy(radio_hub.config)
    orig_history = list(radio_hub.radio_history)

    async def _slow_synth(*args, **kwargs):
        await radio_hub.handle_ptt("ptt_start")
        return None, 24000, None

    try:
        radio_hub.current_state = "IDLE"
        radio_hub.radio_history.clear()
        with patch.object(radio_hub, "synthesize_processed_radio", side_effect=_slow_synth):
            res = asyncio.run(radio_hub.dispatch_startup_greeting(driver_name="Zidane", generate_audio=True))
            assert res["cancelled"] is True
            assert radio_hub.radio_history == []
    finally:
        radio_hub.current_state = "IDLE"
        radio_hub.config = orig_cfg
        radio_hub.radio_history = orig_history


def test_spotter_resolves_local_voice_when_local_engine_active(tmp_path):
    from src.config import AppConfig
    from src.spotter import resolve_spotter_voice
    from src.speech import LocalKokoroTTS, KOKORO_MODEL_FILENAME, KOKORO_VOICES_FILENAME

    (tmp_path / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (tmp_path / KOKORO_VOICES_FILENAME).write_bytes(b"voices")
    local_tts = LocalKokoroTTS(model_dir=tmp_path)

    cfg = AppConfig()
    cfg.app.language = "en"
    cfg.ai.tts_engine = "local"
    cfg.ai.tts_voice_local = "am_michael"
    cfg.ai.tts_voice_en = "en-GB-SoniaNeural"
    cfg.ui.spotter_voice = "same"

    with patch.object(local_tts, "deps_available", return_value=True):
        assert resolve_spotter_voice(cfg, local_tts=local_tts) == "am_michael"
