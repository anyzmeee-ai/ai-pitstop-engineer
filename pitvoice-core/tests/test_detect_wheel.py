import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.detect_wheel import format_device_info, format_button_event

def test_format_device_info():
    info = format_device_info(index=0, name="Fanatec ClubSport", num_buttons=32, num_axes=4)
    assert "[0] Fanatec ClubSport" in info
    assert "32 buttons" in info
    assert "4 axes" in info

def test_format_button_event_down():
    text = format_button_event(button_index=5, is_down=True)
    assert "PRESSED" in text
    assert "5" in text
    assert "ptt_button_index: 5" in text

def test_format_button_event_up():
    text = format_button_event(button_index=5, is_down=False)
    assert "RELEASED" in text
    assert "5" in text
