"""
Unit tests for Settings Sync endpoints in PitVoice Pro.
"""
import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

# Ensure pitvoice-core root is in sys.path
_CORE_DIR = Path(__file__).resolve().parent.parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from src.server import app, telemetry_hub
from src.telemetry import MockTelemetryProvider


@pytest.fixture
def client():
    telemetry_hub.set_provider(MockTelemetryProvider())
    with TestClient(app) as test_client:
        yield test_client


def test_get_settings(client):
    response = client.get("/api/settings")
    assert response.status_code == 200
    data = response.json()
    assert "language" in data
    assert "tts_voice_en" in data
    assert "tts_voice_id" in data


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
