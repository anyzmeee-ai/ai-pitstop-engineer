"""
Input Listener for Steering Wheels, Gamepads, and Global Keyboard Fallback.
Captures Push-To-Talk (PTT) state in the background regardless of window focus
using thread-local SDL2 DirectInput polling, Win32 Raw Input (RIDEV_INPUTSINK),
native Win32 XInput, and GetAsyncKeyState.
"""

import ctypes
from ctypes import wintypes
from enum import Enum
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# CRITICAL: Set SDL2 background & pure DirectInput flags strictly BEFORE pygame is imported.
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
os.environ["SDL_JOYSTICK_RAWINPUT"] = "0"
os.environ["SDL_JOYSTICK_HIDAPI"] = "0"
os.environ["SDL_XINPUT_ENABLED"] = "0"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from src.config import InputConfig

logger = logging.getLogger(__name__)
_pygame_lock = threading.RLock()


class InputMode(str, Enum):
    SINGLE = "single"
    CHORD = "chord"
    LONG_PRESS = "long_press"


class InputBackend(str, Enum):
    AUTO = "auto"
    PYGAME = "pygame"
    XINPUT = "xinput"


# ==============================================================================
# WIN32 PRIVILEGE (UIPI), VIRTUAL-KEY, RAWINPUT & XINPUT HELPERS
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

# SDL2 GameController / Xbox button indices (when calibrated via SDL2/Pygame)
_SDL2_XINPUT_BUTTON_MAP: Dict[int, int] = {
    0: 0x1000,   # A
    1: 0x2000,   # B
    2: 0x4000,   # X
    3: 0x8000,   # Y
    4: 0x0020,   # Back
    6: 0x0010,   # Start
    7: 0x0040,   # LS
    8: 0x0080,   # RS
    9: 0x0100,   # LB
    10: 0x0200,  # RB
    11: 0x0001,  # D-Pad Up
    12: 0x0002,  # D-Pad Down
    13: 0x0004,  # D-Pad Left
    14: 0x0008,  # D-Pad Right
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


# Win32 Raw Input constants & structures
_WM_INPUT = 0x00FF
_PM_REMOVE = 0x0001
_RID_INPUT = 0x10000003
_RIM_TYPEKEYBOARD = 1
_RIM_TYPEHID = 2
_RIDEV_INPUTSINK = 0x00000100
_RI_KEY_BREAK = 0x0001
_RI_KEY_E0 = 0x0002

if os.name == "nt":
    _WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t,
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", _WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HICON),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class _RAWINPUTDEVICE(ctypes.Structure):
        _fields_ = [
            ("usUsagePage", wintypes.USHORT),
            ("usUsage", wintypes.USHORT),
            ("dwFlags", wintypes.DWORD),
            ("hwndTarget", wintypes.HWND),
        ]

    class _RAWINPUTHEADER(ctypes.Structure):
        _fields_ = [
            ("dwType", wintypes.DWORD),
            ("dwSize", wintypes.DWORD),
            ("hDevice", wintypes.HANDLE),
            ("wParam", wintypes.WPARAM),
        ]

    class _RAWKEYBOARD(ctypes.Structure):
        _fields_ = [
            ("MakeCode", wintypes.USHORT),
            ("Flags", wintypes.USHORT),
            ("Reserved", wintypes.USHORT),
            ("VKey", wintypes.USHORT),
            ("Message", wintypes.UINT),
            ("ExtraInformation", wintypes.ULONG),
        ]


class Win32RawInputPoller:
    """
    Thread-local Win32 Raw Input (`RIDEV_INPUTSINK`) background listener.
    Must be created (`start()`), pumped (`pump()`), and destroyed (`close()`)
    on the exact same polling thread so `PeekMessageW` receives `WM_INPUT`
    even when ACC holds exclusive foreground focus.
    """

    def __init__(self) -> None:
        self._hwnd: Optional[Any] = None
        self._hinstance: Optional[Any] = None
        self._class_name: Optional[str] = None
        self._wndproc_ref: Optional[Any] = None
        self._user32: Optional[Any] = None
        self._keys_down: Set[int] = set()
        self.last_hid_event_ts: float = 0.0
        self.last_hid_report: bytes = b""

    @property
    def is_initialized(self) -> bool:
        return self._hwnd is not None

    def start(self) -> bool:
        """Creates the hidden HWND and registers RawInput sinks on the current thread."""
        if os.name != "nt":
            return False
        if self._hwnd is not None:
            return True
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32

            kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
            kernel32.GetModuleHandleW.restype = wintypes.HMODULE

            user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            user32.DefWindowProcW.restype = ctypes.c_ssize_t

            user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
            user32.RegisterClassExW.restype = wintypes.ATOM

            user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
            user32.UnregisterClassW.restype = wintypes.BOOL

            user32.CreateWindowExW.argtypes = [
                wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
            ]
            user32.CreateWindowExW.restype = wintypes.HWND

            user32.DestroyWindow.argtypes = [wintypes.HWND]
            user32.DestroyWindow.restype = wintypes.BOOL

            user32.RegisterRawInputDevices.argtypes = [
                ctypes.POINTER(_RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT,
            ]
            user32.RegisterRawInputDevices.restype = wintypes.BOOL

            user32.PeekMessageW.argtypes = [
                ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
            ]
            user32.PeekMessageW.restype = wintypes.BOOL

            user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
            user32.TranslateMessage.restype = wintypes.BOOL

            user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
            user32.DispatchMessageW.restype = ctypes.c_ssize_t

            user32.GetRawInputData.argtypes = [
                wintypes.HANDLE, wintypes.UINT, wintypes.LPVOID,
                ctypes.POINTER(wintypes.UINT), wintypes.UINT,
            ]
            user32.GetRawInputData.restype = wintypes.UINT

            def _wndproc(hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
                return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

            self._user32 = user32
            self._hinstance = kernel32.GetModuleHandleW(None)
            self._class_name = f"PitVoiceRawInput_{id(self)}_{threading.get_ident()}"
            self._wndproc_ref = _WNDPROC(_wndproc)

            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = self._hinstance
            wc.lpszClassName = self._class_name

            atom = user32.RegisterClassExW(ctypes.byref(wc))
            if not atom and ctypes.GetLastError() != 1410:  # ERROR_CLASS_ALREADY_EXISTS
                return False

            hwnd_message = ctypes.c_void_p(-3)
            hwnd = user32.CreateWindowExW(
                0, self._class_name, "PitVoiceRawInputSink", 0,
                0, 0, 0, 0,
                hwnd_message, None, self._hinstance, None,
            )
            if not hwnd:
                # Fallback to hidden top-level overlapped window if HWND_MESSAGE is unavailable
                hwnd = user32.CreateWindowExW(
                    0, self._class_name, "PitVoiceRawInputSink", 0,
                    0, 0, 0, 0,
                    None, None, self._hinstance, None,
                )
            if not hwnd:
                return False

            devices = (_RAWINPUTDEVICE * 3)(
                _RAWINPUTDEVICE(0x01, 0x04, _RIDEV_INPUTSINK, hwnd),  # Joystick
                _RAWINPUTDEVICE(0x01, 0x05, _RIDEV_INPUTSINK, hwnd),  # Gamepad
                _RAWINPUTDEVICE(0x01, 0x06, _RIDEV_INPUTSINK, hwnd),  # Keyboard
            )
            if not user32.RegisterRawInputDevices(
                devices, 3, ctypes.sizeof(_RAWINPUTDEVICE)
            ):
                user32.DestroyWindow(hwnd)
                return False

            self._hwnd = hwnd
            return True
        except Exception:
            self.close()
            return False

    def _expand_modifier_vks(self, vkey: int, make_code: int, flags: int) -> List[int]:
        """Normalizes generic Shift/Ctrl/Alt VKeys alongside left/right variants."""
        keys = [vkey]
        is_e0 = bool(flags & _RI_KEY_E0)
        if vkey == 0x10:  # VK_SHIFT
            keys.append(0xA1 if make_code == 0x36 else 0xA0)
        elif vkey == 0x11:  # VK_CONTROL
            keys.append(0xA3 if is_e0 else 0xA2)
        elif vkey == 0x12:  # VK_MENU (Alt)
            keys.append(0xA5 if is_e0 else 0xA4)
        return keys

    def _process_raw_input(self, hrawinput: int) -> None:
        """Parses a single WM_INPUT event via GetRawInputData."""
        if not self._user32 or not hrawinput:
            return
        header_size = ctypes.sizeof(_RAWINPUTHEADER)
        size = wintypes.UINT(0)
        handle = wintypes.HANDLE(hrawinput)

        res = self._user32.GetRawInputData(
            handle, _RID_INPUT, None, ctypes.byref(size), header_size
        )
        if res == 0xFFFFFFFF or size.value < header_size:
            return

        buf = ctypes.create_string_buffer(size.value)
        copied = self._user32.GetRawInputData(
            handle, _RID_INPUT, buf, ctypes.byref(size), header_size
        )
        if copied == 0xFFFFFFFF or copied < header_size:
            return

        header = _RAWINPUTHEADER.from_buffer_copy(buf.raw[:header_size])
        if header.dwType == _RIM_TYPEKEYBOARD:
            kb_size = ctypes.sizeof(_RAWKEYBOARD)
            if len(buf.raw) >= header_size + kb_size:
                kb = _RAWKEYBOARD.from_buffer_copy(buf.raw[header_size:header_size + kb_size])
                vkey = int(kb.VKey)
                if 0 < vkey < 255:
                    expanded = self._expand_modifier_vks(vkey, int(kb.MakeCode), int(kb.Flags))
                    is_break = bool(kb.Flags & _RI_KEY_BREAK)
                    for vk in expanded:
                        if is_break:
                            self._keys_down.discard(vk)
                        else:
                            self._keys_down.add(vk)
        elif header.dwType == _RIM_TYPEHID:
            self.last_hid_event_ts = time.time()
            self.last_hid_report = bytes(buf.raw[header_size:copied])

    def pump(self) -> None:
        """Drains pending thread-owned Win32 messages via PeekMessageW."""
        if not self._user32 or not self._hwnd:
            return
        msg = wintypes.MSG()
        try:
            while self._user32.PeekMessageW(ctypes.byref(msg), self._hwnd, 0, 0, _PM_REMOVE):
                if msg.message == _WM_INPUT:
                    self._process_raw_input(int(msg.lParam))
                self._user32.TranslateMessage(ctypes.byref(msg))
                self._user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            pass

    def is_key_down(self, vk_code: int) -> bool:
        """Returns True if `vk_code` is currently depressed according to RawInput WM_INPUT."""
        return vk_code in self._keys_down

    def close(self) -> None:
        """Destroys the hidden HWND and unregisters the window class on the owning thread."""
        self._keys_down.clear()
        if self._user32 is not None and self._hwnd is not None:
            try:
                self._user32.DestroyWindow(self._hwnd)
            except Exception:
                pass
            self._hwnd = None
        if self._user32 is not None and self._class_name and self._hinstance is not None:
            try:
                self._user32.UnregisterClassW(self._class_name, self._hinstance)
            except Exception:
                pass
        self._class_name = None
        self._wndproc_ref = None


def is_xinput_button_pressed(
    w_buttons: int,
    button_index: int,
    include_sdl2_aliases: bool = False,
) -> bool:
    """
    Checks whether `button_index` is active in `w_buttons`.
    Uses standard XInput indices (0:A, 1:B, 2:X, 3:Y, 4:LB, 5:RB, 6:Back, 7:Start,
    8:LS, 9:RS, 10..13:D-Pad) and optionally checks SDL2 Xbox aliases when `include_sdl2_aliases=True`.
    """
    mask = _XINPUT_BUTTON_MAP.get(button_index, 0)
    if include_sdl2_aliases:
        mask |= _SDL2_XINPUT_BUTTON_MAP.get(button_index, 0)
    if mask == 0 and button_index > 14:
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


def _configure_sdl_directinput_env() -> None:
    """Forces SDL2 background events and pure DirectInput prior to importing pygame."""
    os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
    os.environ["SDL_JOYSTICK_RAWINPUT"] = "0"
    os.environ["SDL_JOYSTICK_HIDAPI"] = "0"
    os.environ["SDL_XINPUT_ENABLED"] = "0"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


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
# BACKGROUND EVENT LISTENER (DIRECTINPUT + RAWINPUT + XINPUT + WIN32 KEYBOARD)
# ==============================================================================

class InputEventListener:
    """
    Focus-independent background daemon listener capturing wheel, gamepad, and keyboard PTT.
    Combines thread-owned SDL2 DirectInput polling, Win32 RawInput (`RIDEV_INPUTSINK`),
    native Win32 XInput (`XInputGetState`), and `GetAsyncKeyState` via edge-triggered transitions.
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
        self.raw_input: Optional[Win32RawInputPoller] = None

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

            if os.name != "nt" and self.config.keyboard_fallback_enabled:
                self._start_non_nt_keyboard_listener()

            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stops background listeners cleanly and waits briefly for thread exit."""
        with self._lock:
            self._running = False
            self._is_ptt_active = False
            self._long_press_pending = False
            self._non_nt_kb_pressed = False
            thread = self._thread
            self._thread = None
            if self._kb_listener:
                try:
                    self._kb_listener.stop()
                except Exception:
                    pass
                self._kb_listener = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=0.5)

    def is_active(self) -> bool:
        with self._lock:
            return self._is_ptt_active

    def _trigger_pressed(self, source_label: Optional[str] = None) -> None:
        should_fire = False
        with self._lock:
            if not self._is_ptt_active:
                self._is_ptt_active = True
                should_fire = True
        if should_fire:
            if source_label:
                logger.info("[PTT] Pressed via %s", source_label)
            else:
                logger.info("[PTT] Pressed via Simulated/Direct")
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
                    self._trigger_pressed("Simulated-Button")
                else:
                    self._trigger_released()

        elif self.mode == InputMode.CHORD:
            if is_down:
                if self.chording_filter.on_button_down(button_index):
                    self._trigger_pressed("Simulated-Chord")
            else:
                self.chording_filter.on_button_up(button_index)
                if not self.chording_filter.required_buttons.issubset(self.chording_filter.pressed_buttons):
                    self._trigger_released()

        elif self.mode == InputMode.LONG_PRESS:
            if button_index == self.config.ptt_button_index:
                if is_down:
                    self.long_press_filter.on_press()
                    self._trigger_pressed("Simulated-LongPress")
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
        """Pumps SDL2 events on this owning thread and reads DirectInput state directly."""
        if pygame_mod is None:
            return False
        try:
            with _pygame_lock:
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
        include_sdl2 = self.backend == InputBackend.AUTO
        return self._evaluate_button_predicate(
            lambda btn: is_xinput_button_pressed(mask, btn, include_sdl2_aliases=include_sdl2)
        )

    def _poll_keyboard_state(self, raw_poller: Optional[Win32RawInputPoller] = None) -> Tuple[bool, Optional[str]]:
        """Polls global keyboard fallback via Win32 RawInput and GetAsyncKeyState."""
        if not self.config.keyboard_fallback_enabled:
            return False, None
        if os.name == "nt":
            vk = self._get_effective_vk_code()
            raw_down = bool(raw_poller is not None and raw_poller.is_key_down(vk))
            async_down = is_win32_key_down(vk)
            if raw_down or async_down:
                return True, "Win32-RawInput/Keyboard"
            return False, None
        if self._non_nt_kb_pressed:
            return True, "Keyboard-Fallback"
        return False, None

    def _poll_keyboard_pressed(self) -> bool:
        """Boolean wrapper for global keyboard fallback state."""
        pressed, _ = self._poll_keyboard_state(self.raw_input)
        return pressed

    def process_poll_states(
        self,
        hw_pressed: bool,
        kb_pressed: bool,
        source_label: Optional[str] = None,
    ) -> None:
        """
        Edge-triggered state machine across polling cycles.
        Fires on_ptt_pressed strictly once on False -> True and
        on_ptt_released / on_ptt_cancelled strictly once on True -> False.
        """
        combined_pressed = bool(hw_pressed or kb_pressed)

        if kb_pressed:
            self._long_press_pending = False

        if not self._is_ptt_active and combined_pressed:
            if hw_pressed and not kb_pressed and self.mode == InputMode.LONG_PRESS:
                self.long_press_filter.on_press()
                self._long_press_pending = True
            else:
                self._long_press_pending = False
            self._trigger_pressed(source_label)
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
        """
        Forces pure DirectInput and re-initializes Pygame inside the _poll_loop thread
        so SDL2's hidden helper window is owned by this polling thread.
        """
        if self.backend not in (InputBackend.AUTO, InputBackend.PYGAME):
            return None
        try:
            _configure_sdl_directinput_env()
            import pygame
            with _pygame_lock:
                if pygame.get_init():
                    try:
                        pygame.joystick.quit()
                    except Exception:
                        pass
                    try:
                        pygame.quit()
                    except Exception:
                        pass
                pygame.init()
                pygame.joystick.init()
                self._target_joystick = self._select_pygame_joystick(pygame)
            return pygame
        except Exception:
            return None

    def _poll_loop(self) -> None:
        """Main high-frequency (60 Hz) background polling loop with thread-local HWND."""
        pygame_mod = self._init_pygame_backend()
        raw_poller = Win32RawInputPoller() if os.name == "nt" else None
        if raw_poller is not None:
            raw_poller.start()
        self.raw_input = raw_poller

        tick_interval = 1.0 / self.POLL_HZ
        try:
            while self._running:
                try:
                    if raw_poller is not None:
                        raw_poller.pump()

                    pg_pressed = self._poll_pygame_pressed(pygame_mod)
                    xi_pressed = self._poll_xinput_pressed()
                    kb_pressed, kb_source = self._poll_keyboard_state(raw_poller)

                    sources: List[str] = []
                    if pg_pressed:
                        sources.append("Pygame-DirectInput")
                    if xi_pressed:
                        sources.append("Win32-XInput")
                    if kb_pressed:
                        sources.append(kb_source or "Win32-RawInput/Keyboard")

                    self.process_poll_states(
                        hw_pressed=(pg_pressed or xi_pressed),
                        kb_pressed=kb_pressed,
                        source_label=" + ".join(sources) if sources else None,
                    )
                except Exception:
                    pass
                time.sleep(tick_interval)
        finally:
            if raw_poller is not None:
                raw_poller.close()
            self.raw_input = None
            self._target_joystick = None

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
    _configure_sdl_directinput_env()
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
    - Any button on any connected steering wheel or gamepad (via DirectInput or XInput)
    - Any key on the keyboard (via pynput)
    Pressing ESC cancels the wait.
    """
    _configure_sdl_directinput_env()
    captured: Optional[dict] = None
    stop_event = threading.Event()

    def _poll_hardware() -> None:
        nonlocal captured
        joysticks: List[Any] = []
        pygame_mod: Optional[Any] = None
        try:
            import pygame
            if pygame.get_init():
                try:
                    pygame.joystick.quit()
                except Exception:
                    pass
                try:
                    pygame.quit()
                except Exception:
                    pass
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
