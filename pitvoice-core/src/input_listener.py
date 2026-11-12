"""
Input Listener for Steering Wheels, Gamepads, and Keyboard Fallback.
Captures Push-To-Talk (PTT) events via Pygame and pynput in the background.
"""

from enum import Enum
import os
import threading
import time
from typing import Callable, List, Optional, Set
from src.config import InputConfig


class InputMode(str, Enum):
    SINGLE = "single"
    CHORD = "chord"
    LONG_PRESS = "long_press"


# ==============================================================================
# INPUT FILTERS (CHORDING & LONG-PRESS)
# ==============================================================================

class InputChordingFilter:
    """
    Requires multiple buttons to be depressed simultaneously to trigger PTT.
    """
    def __init__(self, required_buttons: List[int]):
        self.required_buttons: Set[int] = set(required_buttons)
        self.pressed_buttons: Set[int] = set()

    def on_button_down(self, button_index: int) -> bool:
        if not self.required_buttons:
            return False
        self.pressed_buttons.add(button_index)
        return self.required_buttons.issubset(self.pressed_buttons)

    def on_button_up(self, button_index: int) -> bool:
        self.pressed_buttons.discard(button_index)
        return False


class LongPressFilter:
    """
    Requires button to be held down for at least duration_ms to prevent misclicks.
    """
    def __init__(self, duration_ms: int = 250):
        self.duration_ms = duration_ms
        self._press_time: Optional[float] = None

    def on_press(self):
        self._press_time = time.time()

    def on_release(self) -> bool:
        if self._press_time is None:
            return False
        elapsed_ms = (time.time() - self._press_time) * 1000.0
        self._press_time = None
        return elapsed_ms >= self.duration_ms


# ==============================================================================
# BACKGROUND EVENT LISTENER (PYGAME JOYSTICK + KEYBOARD)
# ==============================================================================

class InputEventListener:
    """
    Background daemon listener capturing wheel button presses without stealing focus.
    Supports single buttons, button combinations (chording), and keyboard fallback.
    """
    def __init__(
        self,
        config: InputConfig,
        on_ptt_pressed: Optional[Callable[[], None]] = None,
        on_ptt_released: Optional[Callable[[], None]] = None,
        on_ptt_cancelled: Optional[Callable[[], None]] = None,
        auto_start: bool = True
    ):
        self.config = config
        self.on_ptt_pressed = on_ptt_pressed or (lambda: None)
        self.on_ptt_released = on_ptt_released or (lambda: None)
        self.on_ptt_cancelled = on_ptt_cancelled or (lambda: None)

        self.mode = InputMode(config.mode) if config.mode in InputMode._value2member_map_ else InputMode.SINGLE
        self.chording_filter = InputChordingFilter(config.ptt_chord_buttons)
        self.long_press_filter = LongPressFilter(config.long_press_duration_ms)

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._kb_listener = None
        self._is_ptt_active = False
        self._lock = threading.Lock()

        if auto_start:
            self.start()

    def start(self):
        """Starts background polling thread and keyboard listener."""
        with self._lock:
            if self._running:
                return
            self._running = True

            # Start keyboard fallback listener if enabled
            if self.config.keyboard_fallback_enabled:
                self._start_keyboard_listener()

            # Start pygame joystick polling thread
            self._thread = threading.Thread(target=self._joystick_poll_loop, daemon=True)
            self._thread.start()

    def stop(self):
        """Stops background listeners cleanly."""
        with self._lock:
            self._running = False
            if self._kb_listener:
                try:
                    self._kb_listener.stop()
                except Exception:
                    pass
                self._kb_listener = None

    def is_active(self) -> bool:
        with self._lock:
            return self._is_ptt_active

    def _trigger_pressed(self):
        with self._lock:
            if not self._is_ptt_active:
                self._is_ptt_active = True
                try:
                    self.on_ptt_pressed()
                except Exception:
                    pass

    def _trigger_released(self):
        with self._lock:
            if self._is_ptt_active:
                self._is_ptt_active = False
                try:
                    self.on_ptt_released()
                except Exception:
                    pass

    def _trigger_cancelled(self):
        with self._lock:
            if self._is_ptt_active:
                self._is_ptt_active = False
                try:
                    self.on_ptt_cancelled()
                except Exception:
                    pass

    def simulate_button_event(self, button_index: int, is_down: bool):
        """Dispatches button state changes programmatically for testing."""
        if self.mode == InputMode.SINGLE:
            if button_index == self.config.ptt_button_index:
                if is_down:
                    self._trigger_pressed()
                else:
                    self._trigger_released()

        elif self.mode == InputMode.CHORD:
            if is_down:
                if self.chording_filter.on_button_down(button_index):
                    self._trigger_pressed()
            else:
                self.chording_filter.on_button_up(button_index)
                if not self.chording_filter.required_buttons.issubset(self.chording_filter.pressed_buttons):
                    self._trigger_released()

        elif self.mode == InputMode.LONG_PRESS:
            if button_index == self.config.ptt_button_index:
                if is_down:
                    self.long_press_filter.on_press()
                    self._trigger_pressed()
                else:
                    if self.long_press_filter.on_release():
                        self._trigger_released()
                    else:
                        # Cancelled as misclick before duration threshold
                        self._trigger_cancelled()

    def _joystick_poll_loop(self):
        """Main polling loop for Pygame joystick events."""
        try:
            # Hide Pygame prompt in headless environments
            os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
            import pygame
            pygame.init()
            pygame.joystick.init()

            target_joystick = None
            if pygame.joystick.get_count() > self.config.device_index:
                target_joystick = pygame.joystick.Joystick(self.config.device_index)
                target_joystick.init()

            clock = pygame.time.Clock()
            while self._running:
                for event in pygame.event.get():
                    if event.type == pygame.JOYBUTTONDOWN:
                        self.simulate_button_event(event.button, is_down=True)
                    elif event.type == pygame.JOYBUTTONUP:
                        self.simulate_button_event(event.button, is_down=False)
                clock.tick(60)  # 60 Hz polling
        except Exception:
            pass

    def _start_keyboard_listener(self):
        """Hooks global keyboard listener via pynput."""
        try:
            from pynput import keyboard

            target_key = self.config.keyboard_ptt_key.lower()

            def on_press(key):
                key_name = ""
                try:
                    key_name = key.char.lower()
                except AttributeError:
                    key_name = key.name.lower()

                if key_name == target_key or (target_key == "space" and key == keyboard.Key.space):
                    self._trigger_pressed()

            def on_release(key):
                key_name = ""
                try:
                    key_name = key.char.lower()
                except AttributeError:
                    key_name = key.name.lower()

                if key_name == target_key or (target_key == "space" and key == keyboard.Key.space):
                    self._trigger_released()

            self._kb_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._kb_listener.daemon = True
            self._kb_listener.start()
        except Exception:
            pass


def enumerate_devices() -> List[dict]:
    """Enumerates all connected joysticks, steering wheels, and gamepads."""
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    devices = []
    try:
        import pygame
        pygame.init()
        pygame.joystick.init()
        count = pygame.joystick.get_count()
        for i in range(count):
            try:
                js = pygame.joystick.Joystick(i)
                js.init()
                devices.append({
                    "index": i,
                    "name": js.get_name(),
                    "num_buttons": js.get_numbuttons(),
                    "num_axes": js.get_numaxes(),
                })
            except Exception:
                pass
    except Exception:
        pass
    return devices


def capture_any_hardware_input(timeout_s: float = 15.0) -> Optional[dict]:
    """
    Waits for the driver to press ANY input:
    - Any button on any connected steering wheel or gamepad (via Pygame)
    - Any key on the keyboard (via pynput)
    Pressing ESC cancels the wait.
    Returns:
      {"source": "wheel", "device_index": i, "button_index": btn, "device_name": name}
      or
      {"source": "keyboard", "key": key_name}
      or None if cancelled or timed out.
    """
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    captured = None
    stop_event = threading.Event()

    def _poll_joysticks():
        nonlocal captured
        try:
            import pygame
            pygame.init()
            pygame.joystick.init()
            count = pygame.joystick.get_count()
            joysticks = []
            for i in range(count):
                try:
                    js = pygame.joystick.Joystick(i)
                    js.init()
                    joysticks.append(js)
                except Exception:
                    pass

            clock = pygame.time.Clock()
            while not stop_event.is_set():
                for event in pygame.event.get():
                    if event.type == pygame.JOYBUTTONDOWN:
                        dev_name = joysticks[event.joy].get_name() if event.joy < len(joysticks) else f"Device {event.joy}"
                        captured = {
                            "source": "wheel",
                            "device_index": event.joy,
                            "button_index": event.button,
                            "device_name": dev_name
                        }
                        stop_event.set()
                        return
                clock.tick(60)
        except Exception:
            pass

    def _on_key(key):
        nonlocal captured
        try:
            from pynput import keyboard
            if key == keyboard.Key.esc:
                stop_event.set()
                return

            key_name = ""
            try:
                key_name = key.char.lower()
            except AttributeError:
                key_name = key.name.lower()

            if key_name:
                captured = {
                    "source": "keyboard",
                    "key": key_name
                }
                stop_event.set()
        except Exception:
            pass

    t_joy = threading.Thread(target=_poll_joysticks, daemon=True)
    t_joy.start()

    kb_listener = None
    try:
        from pynput import keyboard
        kb_listener = keyboard.Listener(on_press=_on_key)
        kb_listener.daemon = True
        kb_listener.start()
    except Exception:
        pass

    stop_event.wait(timeout=timeout_s)
    stop_event.set()

    if kb_listener:
        try:
            kb_listener.stop()
        except Exception:
            pass

    return captured


def capture_button_press(device_index: int = 0, timeout_s: float = 10.0) -> Optional[int]:
    """Legacy helper for single joystick button capture."""
    res = capture_any_hardware_input(timeout_s=timeout_s)
    if res and res.get("source") == "wheel":
        return res.get("button_index")
    return None
