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
