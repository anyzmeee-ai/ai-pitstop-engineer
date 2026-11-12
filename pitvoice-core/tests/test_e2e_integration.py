import pytest
import sys
import time
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.main import PitVoiceApp
from src.proactive_watcher import RadioState
from src.config import AppConfig, TelemetryConfig, DuckingConfig

def test_e2e_voice_interaction_fast_path():
    cfg = AppConfig()
    cfg.telemetry.mock_telemetry_enabled = True
    cfg.input.keyboard_fallback_enabled = False
    
    app = PitVoiceApp(cfg, headless=True)
    
    # Mock TTS synthesis to avoid network calls during E2E test
    t = np.linspace(0, 0.05, 1200, endpoint=False).astype(np.float32)
    mock_pcm = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    
    with patch.object(app.stt, "transcribe_audio_buffer", return_value="how much fuel left?"):
        with patch.object(app.tts, "synthesize_to_pcm", return_value=(mock_pcm, 24000)):
            # 1. Driver pushes PTT
            app.on_ptt_pressed()
            assert app.coordinator.state == RadioState.LISTENING
            assert app.ducker.is_ducked is True
            
            # Feed simulated speech samples
            dummy_samples = (0.1 * np.sin(np.linspace(0, 10, 8000))).astype(np.float32)
            app.recorder.feed_samples(dummy_samples)
            
            # 2. Driver releases PTT
            app.on_ptt_released()
            
            # Allow worker thread to process pipeline
            time.sleep(0.3)
            
            # 3. Verify radio log captured interaction
            assert len(app.radio_logs) >= 2
            driver_log = [log for log in app.radio_logs if log["sender"] == "Driver"][0]
            engineer_log = [log for log in app.radio_logs if log["sender"] == "Engineer"][0]
            
            assert "fuel" in driver_log["text"].lower()
            assert "liter" in engineer_log["text"].lower() or "lap" in engineer_log["text"].lower()
            assert engineer_log["stats"]["route"] == "local_fast_path"
            
            # 4. State must return to IDLE and ducking restored
            assert app.coordinator.state == RadioState.IDLE
            assert app.ducker.is_ducked is False

def test_e2e_barge_in_preemption_on_alert():
    cfg = AppConfig()
    cfg.telemetry.mock_telemetry_enabled = True
    cfg.input.keyboard_fallback_enabled = False
    
    app = PitVoiceApp(cfg, headless=True)
    
    # Simulate an active alert speaking
    app.coordinator.transition_to(RadioState.ALERT_SPEAKING)
    assert app.coordinator.state == RadioState.ALERT_SPEAKING
    
    # Driver presses PTT -> must immediately preempt!
    app.on_ptt_pressed()
    assert app.coordinator.state == RadioState.LISTENING
    assert app.player.is_playing is False
