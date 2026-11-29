"""
Input Listener for Steering Wheels, Gamepads, and Global Keyboard Fallback.
Captures Push-To-Talk (PTT) state in the background regardless of window focus
using SDL2 background state polling, native Win32 XInput, and GetAsyncKeyState.
"""

import ctypes
from enum import Enum
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

# CRITICAL: Set SDL2 background joystick flag strictly BEFORE pygame is imported.
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from src.config import InputConfig

logger = logging.getLogger(__name__)


class InputMode(str, Enum):
    SINGLE = "single"
    CHORD = "chord"
    LONG_PRESS = "long_press"


class InputBackend(str, Enum):
    AUTO = "auto"
    PYGAME = "pygame"
    XINPUT = "xinput"


# ==============================================================================
# WIN32 PRIVILEGE (UIPI), VIRTUAL-KEY & XINPUT HELPERS
# ==============================================================================

_UIPI_WARNING_MESSAGE = (
    "[WARNING] Not running as Administrator. If PTT stops working inside ACC, "
    "restart your terminal as Administrator to bypass Windows UIPI focus restrictions."
)

_VK_KEY_NAME_MAP: Dict[str, int] = {
    "space": 0x20,
    "spacebar": 0x20,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "backspace": 0x08,
    "esc": 0x1B,
    "escape": 0x1B,
    "shift": 0x10,
    "shift_l": 0xA0,
    "shiftleft": 0xA0,
    "shift_r": 0xA1,
    "shiftright": 0xA1,
    "ctrl": 0x11,
    "ctrl_l": 0xA2,
    "controlleft": 0xA2,
    "ctrl_r": 0xA3,
    "controlright": 0xA3,
    "alt": 0x12,
    "alt_l": 0xA4,
    "altleft": 0xA4,
    "alt_r": 0xA5,
    "altright": 0xA5,
    "caps_lock": 0x14,
    "capslock": 0x14,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "arrowleft": 0x25,
    "arrowup": 0x26,
    "arrowright": 0x27,
    "arrowdown": 0x28,
}

# Standard Windows XInput wButtons bitmask mapping for controller button indices 0..13
_XINPUT_BUTTON_MAP: Dict[int, int] = {
    0: 0x1000,   # A
    1: 0x2000,   # B
    2: 0x4000,   # X
    3: 0x8000,   # Y
    4: 0x0100,   # LB / Left Shoulder
    5: 0x0200,   # RB / Right Shoulder
    6: 0x0020,   # Back / View
    7: 0x0010,   # Start / Menu
    8: 0x0040,   # Left Thumbstick Click
    9: 0x0080,   # Right Thumbstick Click
    10: 0x0001,  # D-Pad Up
    11: 0x0002,  # D-Pad Down
    12: 0x0004,  # D-Pad Left
    13: 0x0008,  # D-Pad Right
}


class _XInputGamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _XInputState(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_ulong),
        ("Gamepad", _XInputGamepad),
    ]


class XInputReader:
    """Native Win32 XInput driver wrapper (`xinput1_4.dll` with `xinput9_1_0.dll` fallback)."""

    def __init__(self) -> None:
        self._dll: Optional[Any] = None
        if os.name != "nt":
            return
        for dll_name in ("xinput1_4.dll", "xinput9_1_0.dll", "xinput1_3.dll"):
            try:
                dll = ctypes.windll.LoadLibrary(dll_name)
                dll.XInputGetState.argtypes = [ctypes.c_ulong, ctypes.POINTER(_XInputState)]
                dll.XInputGetState.restype = ctypes.c_ulong
                self._dll = dll
                break
            except Exception:
                continue

    @property
    def available(self) -> bool:
        return self._dll is not None

    def get_state(self, user_index: int) -> Optional[int]:
        """Returns `wButtons` bitmask for controller slot `0..3` if connected, else None."""
        if self._dll is None or not (0 <= user_index < 4):
            return None
        state = _XInputState()
        try:
            res = self._dll.XInputGetState(ctypes.c_ulong(user_index), ctypes.byref(state))
            if res == 0:
                return int(state.Gamepad.wButtons)
        except Exception:
            pass
        return None

    def get_active_buttons_mask(self, preferred_index: int = 0) -> Optional[int]:
        """Returns combined `wButtons` bitmask across connected XInput controllers (`0..3`), or None."""
        if self._dll is None:
            return None
        indices = list(range(4))
        if 0 <= preferred_index < 4:
            indices.remove(preferred_index)
            indices.insert(0, preferred_index)

        combined_mask = 0
        any_connected = False
        for idx in indices:
            mask = self.get_state(idx)
            if mask is not None:
                any_connected = True
                combined_mask |= mask
        return combined_mask if any_connected else None


def is_xinput_button_pressed(w_buttons: int, button_index: int) -> bool:
    """Checks whether `button_index` (or raw XInput bitmask if > 13) is set in `w_buttons`."""
    mask = _XINPUT_BUTTON_MAP.get(button_index)
    if mask is None and button_index > 13:
        mask = button_index
    return bool(mask and (w_buttons & mask))


def check_uipi_privilege() -> bool:
    """
    Checks Windows administrator elevation for UIPI focus diagnostics.
    Logs a clear warning if running un-elevated on Windows.
    """
    if os.name != "nt":
        return True
    try:
        is_admin = int(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return True

    if is_admin == 0:
        logger.warning(_UIPI_WARNING_MESSAGE)
        return False
    return True


def resolve_vk_code(key_name: Optional[str], fallback_vk: int = 0x20) -> int:
    """Converts a key name (e.g. 'space', 'v', 'f1') or hex string into a Win32 Virtual-Key code."""
    if not key_name:
        return fallback_vk
    raw = str(key_name).strip()
    norm = raw.lower()
    if norm in _VK_KEY_NAME_MAP:
        return _VK_KEY_NAME_MAP[norm]
    if norm.startswith("0x"):
        try:
            return int(norm, 16)
        except ValueError:
            return fallback_vk
    if norm.startswith("f") and norm[1:].isdigit():
        fnum = int(norm[1:])
        if 1 <= fnum <= 24:
            return 0x6F + fnum
    if norm.startswith("key") and len(norm) == 4 and norm[3].isalpha():
        return ord(norm[3].upper())
    if norm.startswith("digit") and len(norm) == 6 and norm[5].isdigit():
        return ord(norm[5])
    if len(norm) == 1 and (norm.isalpha() or norm.isdigit()):
        return ord(norm.upper())
    return fallback_vk


def is_win32_key_down(vk_code: int) -> bool:
    """Polls hardware keyboard state globally via Win32 `GetAsyncKeyState`."""
    if os.name != "nt" or vk_code <= 0:
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)
    except Exception:
        return False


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

    def is_satisfied(self, is_button_pressed_fn: Callable[[int], bool]) -> bool:
        """Evaluates chording directly from polled button states."""
        if not self.required_buttons:
            return False
        return all(is_button_pressed_fn(btn) for btn in self.required_buttons)


class LongPressFilter:
    """
    Requires button to be held down for at least duration_ms to prevent misclicks.
    """
    def __init__(self, duration_ms: int = 250):
        self.duration_ms = duration_ms
        self._press_time: Optional[float] = None

    def on_press(self) -> None:
        self._press_time = time.time()

    def on_release(self) -> bool:
        if self._press_time is None:
            return False
        elapsed_ms = (time.time() - self._press_time) * 1000.0
        self._press_time = None
        return elapsed_ms >= self.duration_ms


# ==============================================================================
# BACKGROUND EVENT LISTENER (SDL2 STATE POLL + XINPUT + WIN32 KEYBOARD)
# ==============================================================================

class InputEventListener:
    """
    Focus-independent background daemon listener capturing wheel, gamepad, and keyboard PTT.
    Combines SDL2 background joystick state-polling, native Win32 XInput (`XInputGetState`),
    and native Win32 keyboard polling (`GetAsyncKeyState`) cleanly via edge-triggered transitions.
    """
    POLL_HZ: float = 60.0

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
        backend_val = getattr(config, "backend", "auto")
        self.backend = InputBackend(backend_val) if backend_val in InputBackend._value2member_map_ else InputBackend.AUTO

        self.chording_filter = InputChordingFilter(config.ptt_chord_buttons)
        self.long_press_filter = LongPressFilter(config.long_press_duration_ms)
        self.xinput = XInputReader() if self.backend in (InputBackend.AUTO, InputBackend.XINPUT) else None

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._kb_listener: Optional[Any] = None
        self._is_ptt_active = False
        self._long_press_pending = False
        self._non_nt_kb_pressed = False
        self._lock = threading.Lock()
        self._target_joystick: Optional[Any] = None
        self._last_joy_count: int = -1

        check_uipi_privilege()

        if auto_start:
            self.start()

    @property
    def is_pressed(self) -> bool:
        """Current debounced edge-triggered PTT state."""
        return self.is_active()

    def start(self) -> None:
        """Starts the non-blocking background polling thread (and non-Windows fallback if needed)."""
        with self._lock:
            if self._running:
                return
            self._running = True

            # On Windows, global keyboard polling runs directly inside _poll_loop via GetAsyncKeyState.
            # On non-Windows platforms, fall back to pynput when keyboard fallback is enabled.
            if os.name != "nt" and self.config.keyboard_fallback_enabled:
                self._start_non_nt_keyboard_listener()

            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stops background listeners cleanly."""
        with self._lock:
            self._running = False
            self._is_ptt_active = False
            self._long_press_pending = False
            self._non_nt_kb_pressed = False
            if self._kb_listener:
                try:
                    self._kb_listener.stop()
                except Exception:
                    pass
                self._kb_listener = None

    def is_active(self) -> bool:
        with self._lock:
            return self._is_ptt_active

    def _trigger_pressed(self) -> None:
        should_fire = False
        with self._lock:
            if not self._is_ptt_active:
                self._is_ptt_active = True
                should_fire = True
        if should_fire:
            try:
                self.on_ptt_pressed()
            except Exception:
                pass

    def _trigger_released(self) -> None:
        should_fire = False
        with self._lock:
            if self._is_ptt_active:
                self._is_ptt_active = False
                should_fire = True
        if should_fire:
            try:
                self.on_ptt_released()
            except Exception:
                pass

    def _trigger_cancelled(self) -> None:
        should_fire = False
        with self._lock:
            if self._is_ptt_active:
                self._is_ptt_active = False
                should_fire = True
        if should_fire:
            try:
                self.on_ptt_cancelled()
            except Exception:
                pass

    def simulate_button_event(self, button_index: int, is_down: bool) -> None:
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

    def _get_effective_vk_code(self) -> int:
        """Resolves configured Virtual-Key code, honoring custom key names if VK left at default."""
        vk = getattr(self.config, "keyboard_fallback_vk", 0x20)
        key_name = (getattr(self.config, "keyboard_ptt_key", "space") or "space").strip().lower()
        if vk == 0x20 and key_name not in ("", "space", "spacebar"):
            return resolve_vk_code(key_name, fallback_vk=0x20)
        return int(vk) if vk else resolve_vk_code(key_name, fallback_vk=0x20)

    def _select_pygame_joystick(self, pygame_mod: Any) -> Optional[Any]:
        """Selects and initializes the configured Pygame joystick device."""
        try:
            count = pygame_mod.joystick.get_count()
        except Exception:
            return None

        if count <= 0:
            self._last_joy_count = 0
            return None

        self._last_joy_count = count
        pattern = (self.config.device_name_pattern or "").strip().lower()
        if pattern:
            for idx in range(count):
                try:
                    js = pygame_mod.joystick.Joystick(idx)
                    js.init()
                    if pattern in js.get_name().lower():
                        return js
                except Exception:
                    continue

        if 0 <= self.config.device_index < count:
            try:
                js = pygame_mod.joystick.Joystick(self.config.device_index)
                js.init()
                return js
            except Exception:
                return None
        return None

    def _evaluate_button_predicate(self, is_button_pressed_fn: Callable[[int], bool]) -> bool:
        """Evaluates single/chord/long_press button demand using a state-polling predicate."""
        if self.mode == InputMode.CHORD:
            return self.chording_filter.is_satisfied(is_button_pressed_fn)
        return is_button_pressed_fn(self.config.ptt_button_index)

    def _poll_pygame_pressed(self, pygame_mod: Optional[Any]) -> bool:
        """Pumps SDL2 events and reads DirectInput/joystick state directly."""
        if pygame_mod is None:
            return False
        try:
            pygame_mod.event.pump()
            current_count = pygame_mod.joystick.get_count()
            if self._target_joystick is None or current_count != self._last_joy_count:
                self._target_joystick = self._select_pygame_joystick(pygame_mod)

            js = self._target_joystick
            if js is None:
                return False

            num_buttons = js.get_numbuttons()
            return self._evaluate_button_predicate(
                lambda btn: 0 <= btn < num_buttons and bool(js.get_button(btn))
            )
        except Exception:
            self._target_joystick = None
            return False

    def _poll_xinput_pressed(self) -> bool:
        """Polls native Win32 XInput controllers directly at the driver level."""
        if self.xinput is None or not self.xinput.available:
            return False
        mask = self.xinput.get_active_buttons_mask(preferred_index=self.config.device_index)
        if mask is None:
            return False
        return self._evaluate_button_predicate(lambda btn: is_xinput_button_pressed(mask, btn))

    def _poll_keyboard_pressed(self) -> bool:
        """Polls global keyboard fallback state."""
        if not self.config.keyboard_fallback_enabled:
            return False
        if os.name == "nt":
            return is_win32_key_down(self._get_effective_vk_code())
        return self._non_nt_kb_pressed

    def process_poll_states(self, hw_pressed: bool, kb_pressed: bool) -> None:
        """
        Edge-triggered state machine across polling cycles.
        Fires on_ptt_pressed strictly once on False -> True and
        on_ptt_released / on_ptt_cancelled strictly once on True -> False.
        """
        combined_pressed = bool(hw_pressed or kb_pressed)

        if kb_pressed:
            # Keyboard fallback overrides hardware long-press cancellation if active.
            self._long_press_pending = False

        if not self._is_ptt_active and combined_pressed:
            if hw_pressed and not kb_pressed and self.mode == InputMode.LONG_PRESS:
                self.long_press_filter.on_press()
                self._long_press_pending = True
            else:
                self._long_press_pending = False
            self._trigger_pressed()
        elif self._is_ptt_active and not combined_pressed:
            if self._long_press_pending:
                self._long_press_pending = False
                if self.long_press_filter.on_release():
                    self._trigger_released()
                else:
                    self._trigger_cancelled()
            else:
                self._trigger_released()

    def _init_pygame_backend(self) -> Optional[Any]:
        """Initializes Pygame with SDL2 background events enabled strictly before import."""
        if self.backend not in (InputBackend.AUTO, InputBackend.PYGAME):
            return None
        try:
            os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
            os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
            import pygame
            pygame.init()
            pygame.joystick.init()
            self._target_joystick = self._select_pygame_joystick(pygame)
            return pygame
        except Exception:
            return None

    def _poll_loop(self) -> None:
        """Main high-frequency (60 Hz) background state-polling loop."""
        pygame_mod = self._init_pygame_backend()
        tick_interval = 1.0 / self.POLL_HZ

        while self._running:
            try:
                pg_pressed = self._poll_pygame_pressed(pygame_mod)
                xi_pressed = self._poll_xinput_pressed()
                kb_pressed = self._poll_keyboard_pressed()
                self.process_poll_states(hw_pressed=(pg_pressed or xi_pressed), kb_pressed=kb_pressed)
            except Exception:
                pass
            time.sleep(tick_interval)

    def _start_non_nt_keyboard_listener(self) -> None:
        """Fallback keyboard listener on non-Windows platforms via pynput."""
        try:
            from pynput import keyboard

            target_key = self.config.keyboard_ptt_key.lower()

            def _matches(key: Any) -> bool:
                try:
                    key_name = key.char.lower()
                except AttributeError:
                    key_name = key.name.lower()
                return key_name == target_key or (target_key == "space" and key == keyboard.Key.space)

            def on_press(key: Any) -> None:
                if _matches(key):
                    self._non_nt_kb_pressed = True

            def on_release(key: Any) -> None:
                if _matches(key):
                    self._non_nt_kb_pressed = False

            self._kb_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._kb_listener.daemon = True
            self._kb_listener.start()
        except Exception:
            self._kb_listener = None


def enumerate_devices() -> List[dict]:
    """Enumerates all connected joysticks, steering wheels, and gamepads."""
    os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    devices: List[dict] = []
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
    - Any button on any connected steering wheel or gamepad (via Pygame state poll or XInput)
    - Any key on the keyboard (via pynput or Win32)
    Pressing ESC cancels the wait.
    """
    os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    captured: Optional[dict] = None
    stop_event = threading.Event()

    def _poll_hardware() -> None:
        nonlocal captured
        joysticks: List[Any] = []
        pygame_mod: Optional[Any] = None
        try:
            import pygame
            pygame.init()
            pygame.joystick.init()
            pygame_mod = pygame
            for i in range(pygame.joystick.get_count()):
                try:
                    js = pygame.joystick.Joystick(i)
                    js.init()
                    joysticks.append(js)
                except Exception:
                    pass
        except Exception:
            pygame_mod = None

        xinput = XInputReader()
        baseline_xi: Dict[int, int] = {}
        if xinput.available:
            for slot in range(4):
                st = xinput.get_state(slot)
                if st is not None:
                    baseline_xi[slot] = st

        baseline_pg: Dict[int, Set[int]] = {}
        for idx, js in enumerate(joysticks):
            try:
                baseline_pg[idx] = {b for b in range(js.get_numbuttons()) if js.get_button(b)}
            except Exception:
                baseline_pg[idx] = set()

        while not stop_event.is_set():
            if pygame_mod is not None:
                try:
                    pygame_mod.event.pump()
                    for idx, js in enumerate(joysticks):
                        num_b = js.get_numbuttons()
                        prev_b = baseline_pg.get(idx, set())
                        for b in range(num_b):
                            if js.get_button(b) and b not in prev_b:
                                captured = {
                                    "source": "wheel",
                                    "device_index": idx,
                                    "button_index": b,
                                    "device_name": js.get_name(),
                                }
                                stop_event.set()
                                return
                except Exception:
                    pass

            if xinput.available:
                for slot in range(4):
                    st = xinput.get_state(slot)
                    if st is None:
                        continue
                    prev_st = baseline_xi.get(slot, 0)
                    newly_pressed = st & ~prev_st
                    if newly_pressed:
                        for btn_idx, mask in _XINPUT_BUTTON_MAP.items():
                            if newly_pressed & mask:
                                captured = {
                                    "source": "wheel",
                                    "device_index": slot,
                                    "button_index": btn_idx,
                                    "device_name": f"XInput Controller {slot}",
                                }
                                stop_event.set()
                                return
            time.sleep(1.0 / 60.0)

    def _on_key(key: Any) -> None:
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

    t_hw = threading.Thread(target=_poll_hardware, daemon=True)
    t_hw.start()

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
