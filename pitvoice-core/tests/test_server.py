"""
Unit tests for PitVoice Pro Web Server & Telemetry WebSocket.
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
from src.telemetry import MockTelemetryProvider, TelemetrySnapshot


@pytest.fixture
def client():
    # Use mock provider for testing
    telemetry_hub.set_provider(MockTelemetryProvider())
    with TestClient(app) as test_client:
        yield test_client


def test_status_endpoint(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "provider" in data
    assert "car_model" in data
    assert "track" in data
    assert data["status"] in ["live", "standby", "mock"]


def test_root_serves_preview_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "PitVoice" in response.text or "ACC" in response.text or "RaceEng" in response.text


def test_telemetry_websocket(client):
    with client.websocket_connect("/ws/telemetry") as websocket:
        data = websocket.receive_json()
        assert "speed_kmh" in data
        assert "gear_str" in data
        assert "rpm" in data
        assert "fuel_liters" in data
        assert "tyres_psi" in data
        assert len(data["tyres_psi"]) == 4
        assert "is_live" in data
        assert "circuit_trace" in data
