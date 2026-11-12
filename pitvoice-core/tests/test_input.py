import pytest
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.input_listener import (
    InputMode,
    InputChordingFilter,
    LongPressFilter,
    InputEventListener
)
from src.config import InputConfig

def test_chording_filter_activation():
    # Require button 4 and 5 pressed together
    chord = InputChordingFilter(required_buttons=[4, 5])
    assert chord.on_button_down(4) is False  # Only 1 down -> not active
    assert chord.on_button_down(5) is True   # Both down -> active!
    assert chord.on_button_up(4) is False    # Released 1 -> inactive
    assert chord.on_button_up(5) is False

def test_chording_filter_empty_list():
    chord = InputChordingFilter(required_buttons=[])
    assert chord.on_button_down(0) is False

def test_long_press_filter_activation():
    filt = LongPressFilter(duration_ms=150)
    filt.on_press()
    time.sleep(0.05)
    # Releasing after 50ms should be rejected as misclick
    assert filt.on_release() is False
    
    filt.on_press()
    time.sleep(0.18)
    # Releasing after 180ms satisfies threshold
    assert filt.on_release() is True

def test_input_event_listener_callbacks():
    cfg = InputConfig(
        device_index=0,
        mode="single",
        ptt_button_index=2,
        keyboard_fallback_enabled=False
    )
    
    pressed_events = []
    released_events = []
    
    listener = InputEventListener(
        config=cfg,
        on_ptt_pressed=lambda: pressed_events.append(time.time()),
        on_ptt_released=lambda: released_events.append(time.time()),
        auto_start=False
    )
    
    # Simulate single button event triggers
    listener.simulate_button_event(button_index=2, is_down=True)
    assert len(pressed_events) == 1
    assert len(released_events) == 0
    
    listener.simulate_button_event(button_index=2, is_down=False)
    assert len(pressed_events) == 1
    assert len(released_events) == 1
    
    # Irrelevant button should not trigger
    listener.simulate_button_event(button_index=7, is_down=True)
    assert len(pressed_events) == 1


def test_input_event_listener_long_press_misclick_cancelled():
    cfg = InputConfig(
        device_index=0,
        mode="long_press",
        ptt_button_index=3,
        long_press_duration_ms=200,
        keyboard_fallback_enabled=False
    )

    pressed = []
    released = []
    cancelled = []

    listener = InputEventListener(
        config=cfg,
        on_ptt_pressed=lambda: pressed.append(1),
        on_ptt_released=lambda: released.append(1),
        on_ptt_cancelled=lambda: cancelled.append(1),
        auto_start=False
    )

    # Tap quickly (50ms) -> should trigger cancelled, NOT released
    listener.simulate_button_event(button_index=3, is_down=True)
    assert len(pressed) == 1
    assert len(cancelled) == 0

    time.sleep(0.05)
    listener.simulate_button_event(button_index=3, is_down=False)
    assert len(cancelled) == 1
    assert len(released) == 0
