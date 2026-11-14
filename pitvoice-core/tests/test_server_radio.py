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
