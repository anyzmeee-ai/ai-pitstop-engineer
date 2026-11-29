import ctypes
import logging
import os
import pytest
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.input_listener import (
    InputBackend,
    InputMode,
    InputChordingFilter,
    LongPressFilter,
    InputEventListener,
    Win32RawInputPoller,
    XInputReader,
    check_uipi_privilege,
    is_win32_key_down,
    is_xinput_button_pressed,
    resolve_vk_code,
)
from src.config import AppConfig, InputConfig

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


def test_sdl2_background_env_var_set():
    assert os.environ.get("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS") == "1"
    assert os.environ.get("SDL_JOYSTICK_RAWINPUT") == "0"
    assert os.environ.get("SDL_JOYSTICK_HIDAPI") == "0"
    assert os.environ.get("SDL_XINPUT_ENABLED") == "0"


def test_init_pygame_backend_reinitializes_when_already_initialized():
    cfg = InputConfig(backend="pygame", keyboard_fallback_enabled=False)
    listener = InputEventListener(config=cfg, auto_start=False)

    mock_pg = MagicMock()
    mock_pg.get_init.return_value = True
    mock_pg.joystick.get_count.return_value = 0

    call_order = []
    mock_pg.joystick.quit.side_effect = lambda: call_order.append("joy_quit")
    mock_pg.quit.side_effect = lambda: call_order.append("pg_quit")
    mock_pg.init.side_effect = lambda: call_order.append("pg_init")
    mock_pg.joystick.init.side_effect = lambda: call_order.append("joy_init")

    with patch.dict(sys.modules, {"pygame": mock_pg}):
        res = listener._init_pygame_backend()
        assert res is mock_pg

    assert call_order == ["joy_quit", "pg_quit", "pg_init", "joy_init"]


def test_edge_triggered_polling_state_machine():
    cfg = InputConfig(backend="auto", mode="single", ptt_button_index=0, keyboard_fallback_enabled=True)
    pressed, released = [], []
    listener = InputEventListener(
        config=cfg,
        on_ptt_pressed=lambda: pressed.append(1),
        on_ptt_released=lambda: released.append(1),
        auto_start=False,
    )

    # Repeated True ticks fire on_ptt_pressed strictly once
    for _ in range(5):
        listener.process_poll_states(hw_pressed=True, kb_pressed=False)
    assert len(pressed) == 1
    assert len(released) == 0
    assert listener.is_pressed is True

    # Holding keyboard simultaneously then releasing hw keeps PTT active
    listener.process_poll_states(hw_pressed=True, kb_pressed=True)
    listener.process_poll_states(hw_pressed=False, kb_pressed=True)
    assert len(pressed) == 1
    assert len(released) == 0
    assert listener.is_pressed is True

    # Repeated False ticks fire on_ptt_released strictly once
    for _ in range(5):
        listener.process_poll_states(hw_pressed=False, kb_pressed=False)
    assert len(pressed) == 1
    assert len(released) == 1
    assert listener.is_pressed is False


def test_edge_triggered_long_press_poll_states():
    cfg = InputConfig(mode="long_press", long_press_duration_ms=120, keyboard_fallback_enabled=False)
    pressed, released, cancelled = [], [], []
    listener = InputEventListener(
        config=cfg,
        on_ptt_pressed=lambda: pressed.append(1),
        on_ptt_released=lambda: released.append(1),
        on_ptt_cancelled=lambda: cancelled.append(1),
        auto_start=False,
    )

    # Short tap cancels
    listener.process_poll_states(hw_pressed=True, kb_pressed=False)
    time.sleep(0.03)
    listener.process_poll_states(hw_pressed=False, kb_pressed=False)
    assert len(pressed) == 1
    assert len(cancelled) == 1
    assert len(released) == 0

    # Valid long press releases
    listener.process_poll_states(hw_pressed=True, kb_pressed=False)
    time.sleep(0.15)
    listener.process_poll_states(hw_pressed=False, kb_pressed=False)
    assert len(pressed) == 2
    assert len(released) == 1


def test_xinput_bitmask_and_reader():
    assert is_xinput_button_pressed(0x1000, 0) is True   # A button
    assert is_xinput_button_pressed(0x1000, 1) is False  # B button
    assert is_xinput_button_pressed(0x0200, 5) is True   # RB button

    reader = XInputReader()
    mock_dll = MagicMock()

    def fake_xinput_get_state(user_idx, state_ptr):
        idx_val = getattr(user_idx, "value", user_idx)
        if idx_val == 0:
            state_ptr._obj.Gamepad.wButtons = 0x4000  # X button (index 2)
            return 0
        return 1167  # ERROR_DEVICE_NOT_CONNECTED

    mock_dll.XInputGetState.side_effect = fake_xinput_get_state
    reader._dll = mock_dll

    assert reader.get_state(0) == 0x4000
    assert reader.get_state(1) is None
    mask = reader.get_active_buttons_mask(preferred_index=0)
    assert mask == 0x4000
    assert is_xinput_button_pressed(mask, 2) is True


def test_win32_vk_resolution_and_key_poll():
    assert resolve_vk_code("space") == 0x20
    assert resolve_vk_code("v") == ord("V")
    assert resolve_vk_code("f1") == 0x70
    assert resolve_vk_code("0x56") == 0x56

    if os.name == "nt":
        with patch.object(ctypes.windll.user32, "GetAsyncKeyState", return_value=0x8000):
            assert is_win32_key_down(0x20) is True
        with patch.object(ctypes.windll.user32, "GetAsyncKeyState", return_value=0x0000):
            assert is_win32_key_down(0x20) is False


def test_uipi_warning_logged_when_not_admin(caplog):
    if os.name != "nt":
        pytest.skip("Windows-only UIPI check")
    with caplog.at_level(logging.WARNING):
        with patch.object(ctypes.windll.shell32, "IsUserAnAdmin", return_value=0):
            assert check_uipi_privilege() is False
            assert "[WARNING] Not running as Administrator" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with patch.object(ctypes.windll.shell32, "IsUserAnAdmin", return_value=1):
            assert check_uipi_privilege() is True
            assert caplog.text == ""


def test_xinput_sdl2_alias_mapping():
    # Standard XInput indices
    assert is_xinput_button_pressed(0x0100, 4) is True   # LB
    assert is_xinput_button_pressed(0x0200, 5) is True   # RB
    assert is_xinput_button_pressed(0x0020, 6) is True   # Back
    assert is_xinput_button_pressed(0x0010, 7) is True   # Start
    assert is_xinput_button_pressed(0x0008, 13) is True  # D-Pad Right

    # Strict mode rejects SDL2-only button indices
    assert is_xinput_button_pressed(0x0100, 9, include_sdl2_aliases=False) is False
    assert is_xinput_button_pressed(0x0008, 14, include_sdl2_aliases=False) is False

    # Auto/SDL2 alias mode supports SDL2 Xbox button calibration indices
    assert is_xinput_button_pressed(0x0020, 4, include_sdl2_aliases=True) is True   # SDL2 Back=4
    assert is_xinput_button_pressed(0x0010, 6, include_sdl2_aliases=True) is True   # SDL2 Start=6
    assert is_xinput_button_pressed(0x0040, 7, include_sdl2_aliases=True) is True   # SDL2 LS=7
    assert is_xinput_button_pressed(0x0080, 8, include_sdl2_aliases=True) is True   # SDL2 RS=8
    assert is_xinput_button_pressed(0x0100, 9, include_sdl2_aliases=True) is True   # SDL2 LB=9
    assert is_xinput_button_pressed(0x0200, 10, include_sdl2_aliases=True) is True  # SDL2 RB=10
    assert is_xinput_button_pressed(0x0001, 11, include_sdl2_aliases=True) is True  # SDL2 Up=11
    assert is_xinput_button_pressed(0x0002, 12, include_sdl2_aliases=True) is True  # SDL2 Down=12
    assert is_xinput_button_pressed(0x0004, 13, include_sdl2_aliases=True) is True  # SDL2 Left=13
    assert is_xinput_button_pressed(0x0008, 14, include_sdl2_aliases=True) is True  # SDL2 Right=14


def test_win32_raw_input_poller_lifecycle():
    if os.name != "nt":
        pytest.skip("Windows-only RawInput test")
    results = {}

    def worker():
        poller = Win32RawInputPoller()
        results["started"] = poller.start()
        results["has_hwnd"] = poller.is_initialized
        poller.pump()
        poller.close()
        results["closed"] = not poller.is_initialized

    t = __import__("threading").Thread(target=worker)
    t.start()
    t.join(timeout=3.0)
    assert results == {"started": True, "has_hwnd": True, "closed": True}


def test_input_source_diagnostic_logging(caplog):
    cfg = InputConfig(backend="auto", keyboard_fallback_enabled=True)
    listener = InputEventListener(config=cfg, auto_start=False)

    with caplog.at_level(logging.INFO, logger="src.input_listener"):
        listener.process_poll_states(hw_pressed=True, kb_pressed=False, source_label="Pygame-DirectInput")
        assert "[PTT] Pressed via Pygame-DirectInput" in caplog.text
        listener.process_poll_states(hw_pressed=False, kb_pressed=False)

        caplog.clear()
        listener.process_poll_states(hw_pressed=True, kb_pressed=False, source_label="Win32-XInput")
        assert "[PTT] Pressed via Win32-XInput" in caplog.text
        listener.process_poll_states(hw_pressed=False, kb_pressed=False)

        caplog.clear()
        listener.process_poll_states(hw_pressed=False, kb_pressed=True, source_label="Win32-RawInput/Keyboard")
        assert "[PTT] Pressed via Win32-RawInput/Keyboard" in caplog.text


def test_main_starts_input_listener_without_blocking_telemetry():
    from src.main import PitVoiceApp

    cfg = AppConfig()
    cfg.telemetry.mock_telemetry_enabled = True
    cfg.telemetry.poll_rate_hz = 30
    cfg.input.backend = "auto"
    cfg.input.keyboard_fallback_enabled = True

    app = PitVoiceApp(cfg, headless=True)
    t0 = time.time()
    app.start()
    elapsed = time.time() - t0
    try:
        assert elapsed < 1.0
        time.sleep(0.15)
        assert app.latest_snapshot.is_live is True
    finally:
        app.stop()
