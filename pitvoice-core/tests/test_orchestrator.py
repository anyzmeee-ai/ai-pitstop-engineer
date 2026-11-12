import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.main import TabbedTerminalUI, PitVoiceApp
from src.telemetry import MockTelemetryProvider
from src.proactive_watcher import RadioCoordinator, RadioState
from src.config import AppConfig

def test_tabbed_ui_navigation():
    ui = TabbedTerminalUI()
    assert ui.active_tab == 1
    ui.switch_tab(3)
    assert ui.active_tab == 3
    ui.set_tab(2)
    assert ui.active_tab == 2
    ui.switch_tab(9)  # Invalid tab should clamp or ignore
    assert ui.active_tab == 2

def test_tabbed_ui_render_all_tabs():
    ui = TabbedTerminalUI()
    provider = MockTelemetryProvider()
    snap = provider.get_snapshot()
    coordinator = RadioCoordinator()
    logs = [
        {"timestamp": "12:00:00", "sender": "Driver", "text": "Fuel status?", "stats": {"route": "local"}},
        {"timestamp": "12:00:01", "sender": "Engineer", "text": "14 laps remaining.", "stats": {"latency_ms": 12.0}}
    ]

    # Tab 1: Live Dashboard
    out1 = ui.render_tab_view(1, snap, coordinator, logs)
    assert "PITVOICE PRO" in out1
    assert "TYRES" in out1 or "TELEMETRY" in out1
    assert "Front Left:" in out1

    # Tab 2: Comms History
    out2 = ui.render_tab_view(2, snap, coordinator, logs)
    assert "COMMS HISTORY" in out2 or "RADIO LOG" in out2
    assert "Fuel status?" in out2

    # Tab 3: Pit Strategy
    out3 = ui.render_tab_view(3, snap, coordinator, logs)
    assert "STRATEGY" in out3 or "FUEL" in out3
    assert "PIT WINDOW" in out3 or "WINDOW" in out3

    # Tab 4: Hardware & Audio
    out4 = ui.render_tab_view(4, snap, coordinator, logs)
    assert "HARDWARE" in out4 or "DIAGNOSTICS" in out4

    # Tab 5: Settings
    out5 = ui.render_tab_view(5, snap, coordinator, logs)
    assert "SETTINGS" in out5 or "CONFIG" in out5
    assert "Language" in out5 or "Voice" in out5

def test_pitvoice_app_initialization():
    cfg = AppConfig()
    cfg.telemetry.mock_telemetry_enabled = True
    cfg.input.keyboard_fallback_enabled = False
    
    app = PitVoiceApp(cfg, headless=True)
    assert app.is_running is False
    assert app.telemetry_provider.is_connected() is True
    assert app.coordinator.state == RadioState.IDLE

def test_pitvoice_app_lifecycle_and_cancelled_event():
    cfg = AppConfig()
    cfg.telemetry.mock_telemetry_enabled = True
    cfg.input.keyboard_fallback_enabled = False
    app = PitVoiceApp(cfg, headless=True)

    app.start()
    assert app.is_running is True

    # PTT pressed -> Listening
    app.on_ptt_pressed()
    assert app.coordinator.state == RadioState.LISTENING

    # PTT cancelled (misclick) -> cleanly returns to IDLE
    app.on_ptt_cancelled()
    assert app.coordinator.state == RadioState.IDLE

    app.stop()
    assert app.is_running is False
