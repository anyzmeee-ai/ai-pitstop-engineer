"""
Native Tkinter Transparent Click-Through OSD Telemetry Overlay HUD.
Uses Windows GDI -transparentcolor chroma keying + WS_EX_TRANSPARENT without
conflicting with DirectComposition/WebView2.
Supports physical DPI monitor geometry and live 1:1 sync with Edit Layout presets.
"""

import ctypes
import ctypes.wintypes as wt
import math
import os
import queue
import threading
import tkinter as tk
from typing import Callable, Dict, List, Optional, Tuple


CHROMA_KEY = "#010203"

# Win32 Extended Window Style constants
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040

# Carbon Dark Design System tokens (strictly no CHROMA_KEY #010203 inside cards)
CARD_BG = "#13161C"
CARD_ELEVATED = "#1C2029"
CARD_BORDER = "#242933"
TEXT_PRIMARY = "#F4F6F9"
TEXT_SECONDARY = "#949BA8"
TEXT_MUTED = "#5A6270"
ACCENT_CYAN = "#00D8FF"
ACCENT_ORANGE = "#FF8000"
STATUS_GREEN = "#00E676"
STATUS_AMBER = "#FFB300"
STATUS_RED = "#FF1E27"

# Pixel-sized fonts (negative integers in Tk always mean exact pixels, avoiding 150% DPI bloat)
def _px_font(family: str, px: int, weight: str = "bold") -> Tuple[str, int, str]:
    return (family, -max(9, int(round(px))), weight)


DEFAULT_WIDGETS: List[dict] = [
    {"type": "position", "x": 2, "y": 3, "w": 16, "h": 13, "opacity": 90},
    {"type": "delta", "x": 42, "y": 3, "w": 16, "h": 11, "opacity": 90},
    {"type": "radio", "x": 72, "y": 3, "w": 26, "h": 18, "opacity": 92},
    {"type": "tyres", "x": 2, "y": 74, "w": 18, "h": 22, "opacity": 90},
    {"type": "relative", "x": 74, "y": 74, "w": 24, "h": 22, "opacity": 90},
]


def enable_windows_dpi_awareness() -> None:
    """
    Configures the current process as Per-Monitor DPI Aware before creating any
    WinForms or Tkinter windows so Win32 and Tkinter share exact physical pixels.
    """
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def get_primary_monitor_physical_rect() -> Tuple[int, int, int, int]:
    """
    Queries Windows MonitorFromPoint/GetMonitorInfoW and EnumDisplaySettingsW
    to retrieve `(x, y, phys_w, phys_h)` of the primary monitor in physical pixels,
    independent of DPI scaling factors such as 150%.
    """
    if os.name != "nt":
        return (0, 0, 1920, 1080)

    user32 = ctypes.windll.user32
    mon_x, mon_y, mon_w, mon_h = 0, 0, 0, 0
    dev_name: Optional[str] = None

    try:
        class _POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        class _MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wt.DWORD),
                ("rcMonitor", _RECT),
                ("rcWork", _RECT),
                ("dwFlags", wt.DWORD),
                ("szDevice", ctypes.c_wchar * 32),
            ]

        hmon = user32.MonitorFromPoint(_POINT(0, 0), 1)
        mi = _MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            mon_x = int(mi.rcMonitor.left)
            mon_y = int(mi.rcMonitor.top)
            mon_w = int(mi.rcMonitor.right - mi.rcMonitor.left)
            mon_h = int(mi.rcMonitor.bottom - mi.rcMonitor.top)
            dev_name = mi.szDevice or None
    except Exception:
        pass

    dm_w, dm_h = 0, 0
    try:
        class _DEVMODEW(ctypes.Structure):
            _fields_ = [
                ("dmDeviceName", ctypes.c_wchar * 32),
                ("dmSpecVersion", wt.WORD),
                ("dmDriverVersion", wt.WORD),
                ("dmSize", wt.WORD),
                ("dmDriverExtra", wt.WORD),
                ("dmFields", wt.DWORD),
                ("dmPositionX", wt.LONG),
                ("dmPositionY", wt.LONG),
                ("dmDisplayOrientation", wt.DWORD),
                ("dmDisplayFixedOutput", wt.DWORD),
                ("dmColor", ctypes.c_short),
                ("dmDuplex", ctypes.c_short),
                ("dmYResolution", ctypes.c_short),
                ("dmTTOption", ctypes.c_short),
                ("dmCollate", ctypes.c_short),
                ("dmFormName", ctypes.c_wchar * 32),
                ("dmLogPixels", wt.WORD),
                ("dmBitsPerPel", wt.DWORD),
                ("dmPelsWidth", wt.DWORD),
                ("dmPelsHeight", wt.DWORD),
                ("dmDisplayFlags", wt.DWORD),
                ("dmDisplayFrequency", wt.DWORD),
                ("dmICMMethod", wt.DWORD),
                ("dmICMIntent", wt.DWORD),
                ("dmMediaType", wt.DWORD),
                ("dmDitherType", wt.DWORD),
                ("dmReserved1", wt.DWORD),
                ("dmReserved2", wt.DWORD),
                ("dmPanningWidth", wt.DWORD),
                ("dmPanningHeight", wt.DWORD),
            ]

        dm = _DEVMODEW()
        dm.dmSize = ctypes.sizeof(_DEVMODEW)
        if user32.EnumDisplaySettingsW(dev_name, -1, ctypes.byref(dm)):
            dm_w = int(dm.dmPelsWidth)
            dm_h = int(dm.dmPelsHeight)
    except Exception:
        pass

    sys_w = int(user32.GetSystemMetrics(0) or 0)
    sys_h = int(user32.GetSystemMetrics(1) or 0)
    phys_w = max(dm_w, mon_w, sys_w, 800)
    phys_h = max(dm_h, mon_h, sys_h, 600)
    return (mon_x, mon_y, phys_w, phys_h)


def compute_click_through_ex_style(existing_ex_style: int) -> int:
    """
    ORs WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, and WS_EX_NOACTIVATE onto the
    existing GWL_EXSTYLE while preserving WS_EX_LAYERED set by Tkinter's
    -transparentcolor attribute.
    """
    return int(existing_ex_style) | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE


def compute_block_geometry(block: dict, full_w: int, full_h: int) -> Tuple[int, int, int, int]:
    """
    Converts percentage coordinates `{x, y, w, h}` (0..100 or normalized 0..1)
    to physical screen pixel `(x_px, y_px, w_px, h_px)` clamped strictly inside
    `[0, full_w]` and `[0, full_h]`.
    """
    raw_x = float(block.get("x", 0.0))
    raw_y = float(block.get("y", 0.0))
    raw_w = float(block.get("w", 16.0))
    raw_h = float(block.get("h", 12.0))

    # Support 0..100 percentages (Edit Layout editor) as well as 0..1 normalized ratios
    x_pct = raw_x if (0.0 <= raw_x <= 1.0 and 0.0 < raw_w <= 1.0) else (raw_x / 100.0)
    y_pct = raw_y if (0.0 <= raw_y <= 1.0 and 0.0 < raw_h <= 1.0) else (raw_y / 100.0)
    w_pct = raw_w if (0.0 < raw_w <= 1.0) else (raw_w / 100.0)
    h_pct = raw_h if (0.0 < raw_h <= 1.0) else (raw_h / 100.0)

    fw = max(1, int(full_w))
    fh = max(1, int(full_h))
    w_px = max(72, min(fw, int(round(w_pct * fw))))
    h_px = max(44, min(fh, int(round(h_pct * fh))))
    x_px = max(0, min(fw - w_px, int(round(x_pct * fw))))
    y_px = max(0, min(fh - h_px, int(round(y_pct * fh))))
    return (x_px, y_px, w_px, h_px)


def tyre_psi_color(psi: float) -> str:
    """Returns semantic GT3 pressure color (26.8-27.3 PSI optimal)."""
    if psi <= 0.0:
        return TEXT_SECONDARY
    if 26.8 <= psi <= 27.3:
        return STATUS_GREEN
    if psi <= 25.5 or psi >= 28.2:
        return STATUS_RED
    return STATUS_AMBER


def rpm_bar_color(rpm_ratio: float) -> str:
    """Returns progressive RPM bar fill (#00D8FF -> #FFB300 -> #FF1E27)."""
    if rpm_ratio >= 0.88:
        return STATUS_RED
    if rpm_ratio >= 0.70:
        return STATUS_AMBER
    return ACCENT_CYAN


class TkOverlayHUD:
    """
    Self-contained native Tkinter transparent click-through OSD HUD.
    Owns a dedicated daemon thread running its own tk.Tk() mainloop; all Tk
    operations happen strictly inside that thread via a thread-safe Queue.
    """

    def __init__(
        self,
        state_getter: Optional[Callable[[], Dict]] = None,
        layout_getter: Optional[Callable[[], List[dict]]] = None,
        refresh_ms: int = 50,
    ) -> None:
        self._state_getter = state_getter
        self._layout_getter = layout_getter
        self._refresh_ms = max(20, int(refresh_ms))
        self._cmd_queue: "queue.Queue[str]" = queue.Queue()
        self._visible_lock = threading.Lock()
        self._visible: bool = False
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._ready_event = threading.Event()
        self._root: Optional[tk.Tk] = None
        self._mon_rect: Tuple[int, int, int, int] = (0, 0, 1920, 1080)
        self._cards: List[dict] = []
        self._last_error: Optional[str] = None
        self._last_cmd: Optional[str] = None
        self._tick_count: int = 0

    def get_debug_info(self) -> dict:
        return {
            "thread_alive": bool(self._thread is not None and self._thread.is_alive()),
            "visible_flag": self.is_visible(),
            "cards_count": len(self._cards),
            "tick_count": self._tick_count,
            "last_cmd": self._last_cmd,
            "last_error": self._last_error,
            "mon_rect": list(self._mon_rect),
        }

    def start(self, wait_ready: bool = True, timeout_s: float = 3.0) -> None:
        """Starts the dedicated Tkinter daemon thread (with overlay initially hidden)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._ready_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run_tk_loop,
            name="TkOverlayHUD",
            daemon=True,
        )
        self._thread.start()
        if wait_ready:
            self._ready_event.wait(timeout=timeout_s)

    def set_visible(self, visible: bool) -> bool:
        """Thread-safe toggle to show or hide the overlay HUD."""
        want = bool(visible)
        with self._visible_lock:
            self._visible = want
        self._cmd_queue.put("SHOW" if want else "HIDE")
        return want

    def toggle(self) -> bool:
        """Thread-safe inversion of current overlay visibility."""
        with self._visible_lock:
            next_state = not self._visible
            self._visible = next_state
        self._cmd_queue.put("SHOW" if next_state else "HIDE")
        return next_state

    def reload_layout(self) -> None:
        """Queues a thread-safe rebuild of HUD cards from the active Edit Layout preset."""
        self._cmd_queue.put("RELOAD_LAYOUT")

    def is_visible(self) -> bool:
        with self._visible_lock:
            return self._visible

    def stop(self) -> None:
        """Requests clean shutdown of the Tkinter overlay thread."""
        with self._visible_lock:
            self._visible = False
        self._running = False
        self._cmd_queue.put("QUIT")
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)

    # ------------------------------------------------------------------
    # Tkinter Thread Internals (MUST only run inside self._thread)
    # ------------------------------------------------------------------

    def _run_tk_loop(self) -> None:
        try:
            enable_windows_dpi_awareness()
            root = tk.Tk()
            self._root = root
            root.title("RaceEng AI Overlay")
            root.overrideredirect(True)

            mon_x, mon_y, phys_w, phys_h = get_primary_monitor_physical_rect()
            if os.name != "nt":
                phys_w = root.winfo_screenwidth()
                phys_h = root.winfo_screenheight()
                mon_x, mon_y = 0, 0
            self._mon_rect = (mon_x, mon_y, phys_w, phys_h)

            root.geometry(f"{phys_w}x{phys_h}+{mon_x}+{mon_y}")
            root.configure(bg=CHROMA_KEY)
            root.attributes("-topmost", True)
            if os.name == "nt":
                root.attributes("-transparentcolor", CHROMA_KEY)

            self._rebuild_layout_cards(root)

            # Default-OFF startup: withdraw immediately before entering mainloop
            root.update_idletasks()
            self._apply_win32_geometry_and_click_through(root, show_window=self.is_visible())
            if not self.is_visible():
                root.withdraw()
            else:
                root.deiconify()
                self._apply_win32_geometry_and_click_through(root, show_window=True)

            self._ready_event.set()
            root.after(self._refresh_ms, self._tick)
            root.mainloop()
        except Exception as exc:
            self._last_error = f"loop: {exc}"
            self._ready_event.set()
        finally:
            self._root = None

    def _apply_win32_geometry_and_click_through(self, root: tk.Tk, show_window: bool = False) -> None:
        """
        Enforces true physical monitor bounds via SetWindowPos AND applies
        WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE while preserving
        WS_EX_LAYERED managed by Tkinter (-transparentcolor).
        Does NOT call SetLayeredWindowAttributes manually.
        """
        if os.name != "nt":
            return
        try:
            mon_x, mon_y, phys_w, phys_h = get_primary_monitor_physical_rect()
            self._mon_rect = (mon_x, mon_y, phys_w, phys_h)
            root.geometry(f"{phys_w}x{phys_h}+{mon_x}+{mon_y}")
            root.update_idletasks()

            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
            if not hwnd:
                return
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            new_style = compute_click_through_ex_style(ex_style)
            if new_style != ex_style:
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
            flags = SWP_NOACTIVATE | (SWP_SHOWWINDOW if show_window else 0)
            user32.SetWindowPos(
                hwnd,
                ctypes.c_void_p(HWND_TOPMOST),
                mon_x,
                mon_y,
                phys_w,
                phys_h,
                flags,
            )
        except Exception:
            pass

    def _get_active_layout(self) -> List[dict]:
        if self._layout_getter is not None:
            try:
                items = self._layout_getter()
                if isinstance(items, list):
                    return items
            except Exception:
                pass
        return list(DEFAULT_WIDGETS)

    def _rebuild_layout_cards(self, root: tk.Tk) -> None:
        for entry in self._cards:
            frame = entry.get("frame")
            if frame is not None:
                try:
                    frame.destroy()
                except Exception:
                    pass
        self._cards = []

        _, _, full_w, full_h = self._mon_rect
        blocks = self._get_active_layout()
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            w_type = str(blk.get("type") or "").strip().lower()
            if not w_type:
                continue
            x_px, y_px, w_px, h_px = compute_block_geometry(blk, full_w, full_h)
            card = self._build_card_for_type(root, w_type, w_px, h_px)
            if card is not None:
                card["frame"].place(x=x_px, y=y_px, width=w_px, height=h_px)
                self._cards.append(card)

    def _make_card_frame(self, parent: tk.Tk, w_px: int, h_px: int, border: str = CARD_BORDER) -> tk.Frame:
        pad_x = max(6, min(12, int(round(w_px * 0.04))))
        pad_y = max(4, min(10, int(round(h_px * 0.06))))
        f = tk.Frame(
            parent,
            bg=CARD_BG,
            highlightbackground=border,
            highlightcolor=border,
            highlightthickness=1,
            bd=0,
            padx=pad_x,
            pady=pad_y,
        )
        f.pack_propagate(False)
        f.grid_propagate(False)
        return f

    def _build_card_for_type(self, root: tk.Tk, w_type: str, w_px: int, h_px: int) -> Optional[dict]:
        # Scale pixel fonts cleanly relative to card height and 1200p baseline
        u = max(0.75, min(1.5, h_px / 135.0))
        f_lbl = _px_font("Segoe UI", max(9, int(round(11 * u))), "bold")
        f_body = _px_font("Segoe UI", max(10, int(round(12 * u))), "normal")
        f_hero = _px_font("Consolas", max(18, min(40, int(round(h_px * 0.24)))), "bold")
        f_med = _px_font("Consolas", max(12, min(22, int(round(16 * u)))), "bold")
        f_sm = _px_font("Consolas", max(10, min(16, int(round(13 * u)))), "bold")

        frame = self._make_card_frame(root, w_px, h_px)
        refs: Dict[str, object] = {}

        if w_type == "position":
            tk.Label(frame, text="POS / LAP", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_lbl).pack(anchor="w")
            row = tk.Frame(frame, bg=CARD_BG)
            row.pack(anchor="w", fill="x", pady=(2, 0))
            lbl_pos = tk.Label(row, text="P--", bg=CARD_BG, fg=ACCENT_CYAN, font=f_hero)
            lbl_pos.pack(side="left", padx=(0, 10))
            col = tk.Frame(row, bg=CARD_BG)
            col.pack(side="left", fill="y")
            lbl_lap = tk.Label(col, text="LAP 0/0", bg=CARD_BG, fg=TEXT_PRIMARY, font=f_sm)
            lbl_lap.pack(anchor="w")
            lbl_cur = tk.Label(col, text="--:--.---", bg=CARD_BG, fg=STATUS_GREEN, font=f_sm)
            lbl_cur.pack(anchor="w")
            refs.update(lbl_pos=lbl_pos, lbl_lap=lbl_lap, lbl_cur=lbl_cur)

        elif w_type == "dash":
            top = tk.Frame(frame, bg=CARD_BG)
            top.pack(fill="x")
            tk.Label(top, text="GEAR / SPEED", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_lbl).pack(side="left")
            lbl_rpm = tk.Label(top, text="0 RPM", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_sm)
            lbl_rpm.pack(side="right")
            mid = tk.Frame(frame, bg=CARD_BG)
            mid.pack(fill="x", pady=(2, 4))
            lbl_gear = tk.Label(mid, text="N", bg=CARD_BG, fg=STATUS_GREEN, font=f_hero)
            lbl_gear.pack(side="left")
            lbl_speed = tk.Label(mid, text="0", bg=CARD_BG, fg=TEXT_PRIMARY, font=f_hero)
            lbl_speed.pack(side="left", padx=(10, 4))
            tk.Label(mid, text="KM/H", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_lbl).pack(side="left", anchor="s", pady=(0, 4))
            bar_w = max(80, w_px - 24)
            rpm_canvas = tk.Canvas(frame, width=bar_w, height=6, bg=CARD_ELEVATED, highlightthickness=0, bd=0)
            rpm_canvas.pack(fill="x")
            rpm_rect = rpm_canvas.create_rectangle(0, 0, 0, 6, fill=ACCENT_CYAN, outline="")
            refs.update(lbl_rpm=lbl_rpm, lbl_gear=lbl_gear, lbl_speed=lbl_speed, rpm_canvas=rpm_canvas, rpm_rect=rpm_rect, bar_w=bar_w)

        elif w_type == "delta":
            tk.Label(frame, text="LAP DELTA / BEST", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_lbl).pack(anchor="w")
            lbl_best = tk.Label(frame, text="BEST --:--.---", bg=CARD_BG, fg=STATUS_GREEN, font=f_med)
            lbl_best.pack(anchor="w", pady=(2, 0))
            lbl_last = tk.Label(frame, text="LAST --:--.---", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_sm)
            lbl_last.pack(anchor="w")
            refs.update(lbl_best=lbl_best, lbl_last=lbl_last)

        elif w_type == "radio":
            hdr = tk.Frame(frame, bg=CARD_BG)
            hdr.pack(fill="x")
            lbl_hdr = tk.Label(hdr, text="RADIO • ALEX", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_lbl)
            lbl_hdr.pack(side="left")
            lbl_state = tk.Label(hdr, text="STANDBY", bg=CARD_ELEVATED, fg=TEXT_SECONDARY, font=f_lbl, padx=5, pady=1)
            lbl_state.pack(side="right")
            wrap_px = max(120, w_px - 26)
            lbl_msg = tk.Label(
                frame,
                text='"Radio standby..."',
                bg=CARD_BG,
                fg=TEXT_PRIMARY,
                font=f_body,
                justify="left",
                anchor="nw",
                wraplength=wrap_px,
            )
            lbl_msg.pack(fill="both", expand=True, pady=(4, 0))
            refs.update(lbl_hdr=lbl_hdr, lbl_state=lbl_state, lbl_msg=lbl_msg)

        elif w_type == "tyres":
            tk.Label(frame, text="TYRES PSI / TEMP", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_lbl).pack(anchor="w", pady=(0, 3))
            grid = tk.Frame(frame, bg=CARD_BG)
            grid.pack(fill="both", expand=True)
            grid.columnconfigure(0, weight=1)
            grid.columnconfigure(1, weight=1)
            grid.rowconfigure(0, weight=1)
            grid.rowconfigure(1, weight=1)
            tyre_labels: List[tk.Label] = []
            for idx, (tag, r, c) in enumerate((("FL", 0, 0), ("FR", 0, 1), ("RL", 1, 0), ("RR", 1, 1))):
                lbl = tk.Label(
                    grid,
                    text=f"{tag} 0.0 0°",
                    bg=CARD_ELEVATED,
                    fg=TEXT_PRIMARY,
                    font=f_sm,
                    anchor="w",
                    padx=5,
                    pady=2,
                )
                lbl.grid(row=r, column=c, sticky="nsew", padx=2, pady=2)
                tyre_labels.append(lbl)
            refs.update(tyre_labels=tyre_labels)

        elif w_type == "fuel":
            tk.Label(frame, text="FUEL", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_lbl).pack(anchor="w")
            lbl_liters = tk.Label(frame, text="0.0 L", bg=CARD_BG, fg=TEXT_PRIMARY, font=f_hero)
            lbl_liters.pack(anchor="w", pady=(2, 0))
            sub = tk.Frame(frame, bg=CARD_BG)
            sub.pack(anchor="w", fill="x")
            lbl_burn = tk.Label(sub, text="0.00 L/LAP", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_sm)
            lbl_burn.pack(side="left", padx=(0, 8))
            lbl_laps = tk.Label(sub, text="0.0 LAPS", bg=CARD_BG, fg=STATUS_GREEN, font=f_sm)
            lbl_laps.pack(side="left")
            refs.update(lbl_liters=lbl_liters, lbl_burn=lbl_burn, lbl_laps=lbl_laps)

        elif w_type == "relative":
            tk.Label(frame, text="RELATIVE", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_lbl).pack(anchor="w", pady=(0, 2))
            lbl_ahead = tk.Label(frame, text="AHEAD     -0.00s", bg=CARD_BG, fg=STATUS_GREEN, font=f_sm, anchor="w")
            lbl_ahead.pack(fill="x", anchor="w")
            lbl_you = tk.Label(frame, text="YOU (P--)  0.00s", bg=CARD_ELEVATED, fg=ACCENT_CYAN, font=f_sm, anchor="w", padx=4, pady=2)
            lbl_you.pack(fill="x", anchor="w", pady=2)
            lbl_behind = tk.Label(frame, text="BEHIND    +0.00s", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_sm, anchor="w")
            lbl_behind.pack(fill="x", anchor="w")
            refs.update(lbl_ahead=lbl_ahead, lbl_you=lbl_you, lbl_behind=lbl_behind)

        elif w_type == "map":
            hdr = tk.Frame(frame, bg=CARD_BG)
            hdr.pack(fill="x")
            lbl_trk = tk.Label(hdr, text="TRACK MAP", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_lbl)
            lbl_trk.pack(side="left")
            lbl_cars = tk.Label(hdr, text="0 CARS", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_lbl)
            lbl_cars.pack(side="right")
            cw = max(60, w_px - 22)
            ch = max(40, h_px - 36)
            map_canvas = tk.Canvas(frame, width=cw, height=ch, bg="#0B0D10", highlightthickness=0, bd=0)
            map_canvas.pack(fill="both", expand=True, pady=(3, 0))
            refs.update(lbl_trk=lbl_trk, lbl_cars=lbl_cars, map_canvas=map_canvas)

        elif w_type == "radar":
            lbl_hdr = tk.Label(frame, text="RADAR • 0.00G", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_lbl)
            lbl_hdr.pack(anchor="w")
            cw = max(60, w_px - 22)
            ch = max(40, h_px - 36)
            rad_canvas = tk.Canvas(frame, width=cw, height=ch, bg="#0B0D10", highlightthickness=0, bd=0)
            rad_canvas.pack(fill="both", expand=True, pady=(3, 0))
            refs.update(lbl_hdr=lbl_hdr, rad_canvas=rad_canvas)

        elif w_type == "pedals":
            lbl_hdr = tk.Label(frame, text="PEDALS • 0% / 0%", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_lbl)
            lbl_hdr.pack(anchor="w")
            bw = max(60, w_px - 24)
            thr_c = tk.Canvas(frame, width=bw, height=10, bg=CARD_ELEVATED, highlightthickness=0, bd=0)
            thr_c.pack(fill="x", pady=(6, 4))
            thr_r = thr_c.create_rectangle(0, 0, 0, 10, fill=STATUS_GREEN, outline="")
            brk_c = tk.Canvas(frame, width=bw, height=10, bg=CARD_ELEVATED, highlightthickness=0, bd=0)
            brk_c.pack(fill="x")
            brk_r = brk_c.create_rectangle(0, 0, 0, 10, fill=STATUS_RED, outline="")
            refs.update(lbl_hdr=lbl_hdr, thr_c=thr_c, thr_r=thr_r, brk_c=brk_c, brk_r=brk_r, bw=bw)

        elif w_type == "flag":
            tk.Label(frame, text="TRACK FLAG", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_lbl).pack(anchor="w")
            lbl_flag = tk.Label(frame, text="GREEN", bg=CARD_BG, fg=STATUS_GREEN, font=f_med)
            lbl_flag.pack(anchor="w", pady=(4, 0))
            refs.update(lbl_flag=lbl_flag)

        elif w_type == "compact":
            row = tk.Frame(frame, bg=CARD_BG)
            row.pack(fill="both", expand=True)
            lbl_cpos = tk.Label(row, text="P--", bg=CARD_BG, fg=ACCENT_ORANGE, font=f_med)
            lbl_cpos.pack(side="left", padx=(0, 10))
            lbl_cspd = tk.Label(row, text="0 KM/H (N)", bg=CARD_BG, fg=TEXT_PRIMARY, font=f_sm)
            lbl_cspd.pack(side="left", padx=(0, 10))
            lbl_cfuel = tk.Label(row, text="0.0L", bg=CARD_BG, fg=STATUS_GREEN, font=f_sm)
            lbl_cfuel.pack(side="left")
            lbl_cbest = tk.Label(row, text="--:--.---", bg=CARD_BG, fg=TEXT_SECONDARY, font=f_sm)
            lbl_cbest.pack(side="right")
            refs.update(lbl_cpos=lbl_cpos, lbl_cspd=lbl_cspd, lbl_cfuel=lbl_cfuel, lbl_cbest=lbl_cbest)

        else:
            tk.Label(frame, text=w_type.upper(), bg=CARD_BG, fg=ACCENT_ORANGE, font=f_lbl).pack(anchor="w")
            lbl_gen = tk.Label(frame, text="--", bg=CARD_BG, fg=TEXT_PRIMARY, font=f_med)
            lbl_gen.pack(anchor="w")
            refs.update(lbl_gen=lbl_gen)

        return {"type": w_type, "frame": frame, "refs": refs}

    def _process_commands(self) -> bool:
        """Processes pending queue commands. Returns False if QUIT was received."""
        root = self._root
        if root is None:
            return False
        while True:
            try:
                cmd = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if cmd == "QUIT":
                self._last_cmd = "QUIT"
                try:
                    root.withdraw()
                    root.quit()
                except Exception:
                    pass
                return False
            elif cmd == "RELOAD_LAYOUT":
                self._last_cmd = "RELOAD_LAYOUT"
                try:
                    self._rebuild_layout_cards(root)
                    if self.is_visible() and self._state_getter is not None:
                        st = self._state_getter()
                        if st:
                            self._update_hud_widgets(st)
                    self._apply_win32_geometry_and_click_through(root, show_window=self.is_visible())
                except Exception as exc:
                    self._last_error = f"reload: {exc}"
            elif cmd == "SHOW":
                self._last_cmd = "SHOW"
                try:
                    self._rebuild_layout_cards(root)
                    root.deiconify()
                    root.attributes("-topmost", True)
                    self._apply_win32_geometry_and_click_through(root, show_window=True)
                except Exception as exc:
                    self._last_error = f"show: {exc}"
            elif cmd == "HIDE":
                self._last_cmd = "HIDE"
                try:
                    root.withdraw()
                except Exception as exc:
                    self._last_error = f"hide: {exc}"
        return True

    def _tick(self) -> None:
        self._tick_count += 1
        root = self._root
        if root is None or not self._running:
            return
        if not self._process_commands():
            return

        if self.is_visible() and self._state_getter is not None:
            try:
                state = self._state_getter()
                if state:
                    self._update_hud_widgets(state)
            except Exception as exc:
                self._last_error = f"tick: {exc}"

        root.after(self._refresh_ms, self._tick)

    def _update_hud_widgets(self, state: Dict) -> None:
        if not self._cards:
            return

        pos = int(state.get("position") or 0)
        pos_str = f"P{pos}" if pos > 0 else "P--"
        comp_laps = int(state.get("completed_laps") or 0)
        tot_laps = int(state.get("total_laps") or 0)
        cur_lap = str(state.get("current_lap_time") or "--:--.---")
        best_lap = str(state.get("best_lap_time") or "--:--.---")
        last_lap = str(state.get("last_lap_time") or "--:--.---")
        speed = int(round(float(state.get("speed_kmh") or 0.0)))
        gear_str = str(state.get("gear_str") or "N")
        rpm = int(state.get("rpm") or 0)
        max_rpm = max(1000, int(state.get("max_rpm") or 8500))
        ratio = max(0.0, min(1.0, rpm / float(max_rpm)))

        eng = str(state.get("engineer_name") or "ALEX").upper()
        radio_text = str(state.get("radio_text") or "Radio standby...")
        radio_state = str(state.get("radio_state") or "IDLE").upper()
        is_speaking = bool(state.get("is_ai_speaking"))

        psi = state.get("tyres_psi") or [0.0, 0.0, 0.0, 0.0]
        temps = state.get("tyres_temp") or [0.0, 0.0, 0.0, 0.0]
        fuel = float(state.get("fuel_liters") or 0.0)
        fpl = float(state.get("fuel_per_lap") or 0.0)
        laps_rem = float(state.get("laps_remaining") or 0.0)
        gap_a = abs(float(state.get("gap_ahead") or 0.0))
        gap_b = abs(float(state.get("gap_behind") or 0.0))

        for entry in self._cards:
            w_type = entry["type"]
            frame = entry["frame"]
            r = entry["refs"]

            if w_type == "position":
                r["lbl_pos"].config(text=pos_str)
                r["lbl_lap"].config(text=f"LAP {comp_laps}/{tot_laps}")
                r["lbl_cur"].config(text=cur_lap)

            elif w_type == "dash":
                r["lbl_rpm"].config(text=f"{rpm} RPM")
                r["lbl_gear"].config(text=gear_str)
                r["lbl_speed"].config(text=str(speed))
                cw = max(int(r["rpm_canvas"].winfo_width() or 0), int(r["bar_w"]))
                fill_w = int(round(cw * ratio))
                r["rpm_canvas"].coords(r["rpm_rect"], 0, 0, fill_w, 6)
                r["rpm_canvas"].itemconfig(r["rpm_rect"], fill=rpm_bar_color(ratio))

            elif w_type == "delta":
                r["lbl_best"].config(text=f"BEST {best_lap}")
                r["lbl_last"].config(text=f"LAST {last_lap}")

            elif w_type == "radio":
                r["lbl_hdr"].config(text=f"RADIO • {eng}")
                r["lbl_msg"].config(text=f'"{radio_text}"')
                if radio_state == "DRIVER_SPEAKING":
                    frame.config(highlightbackground=STATUS_RED, highlightcolor=STATUS_RED, highlightthickness=2)
                    r["lbl_state"].config(text="PTT LIVE", fg=STATUS_RED)
                elif is_speaking or radio_state in ("AI_SPEAKING", "PROCESSING"):
                    frame.config(highlightbackground=ACCENT_CYAN, highlightcolor=ACCENT_CYAN, highlightthickness=2)
                    r["lbl_state"].config(text="SPEAKING" if is_speaking else "THINKING", fg=ACCENT_CYAN)
                else:
                    frame.config(highlightbackground=CARD_BORDER, highlightcolor=CARD_BORDER, highlightthickness=1)
                    r["lbl_state"].config(text="STANDBY", fg=TEXT_SECONDARY)

            elif w_type == "tyres":
                tags = ("FL", "FR", "RL", "RR")
                for idx, lbl in enumerate(r["tyre_labels"]):
                    p_val = float(psi[idx]) if idx < len(psi) else 0.0
                    t_val = int(round(float(temps[idx]))) if idx < len(temps) else 0
                    lbl.config(text=f"{tags[idx]} {p_val:4.1f} {t_val:2d}°", fg=tyre_psi_color(p_val))

            elif w_type == "fuel":
                fuel_col = STATUS_GREEN if laps_rem >= 3.0 else (STATUS_AMBER if laps_rem >= 1.5 else STATUS_RED)
                if fuel <= 0.0 and not state.get("is_live"):
                    fuel_col = TEXT_SECONDARY
                r["lbl_liters"].config(text=f"{fuel:.1f} L")
                r["lbl_burn"].config(text=f"{fpl:.2f} L/LAP")
                r["lbl_laps"].config(text=f"{laps_rem:.1f} LAPS", fg=fuel_col)

            elif w_type == "relative":
                r["lbl_ahead"].config(text=f"AHEAD     -{gap_a:4.2f}s")
                r["lbl_you"].config(text=f"YOU ({pos_str})  0.00s")
                r["lbl_behind"].config(text=f"BEHIND    +{gap_b:4.2f}s")

            elif w_type == "map":
                self._draw_mini_track_map(r["map_canvas"], r["lbl_trk"], r["lbl_cars"], state)

            elif w_type == "radar":
                self._draw_radar_widget(r["rad_canvas"], r["lbl_hdr"], state)

            elif w_type == "pedals":
                thr = max(0.0, min(1.0, float(state.get("throttle_input") or 0.0)))
                brk = max(0.0, min(1.0, float(state.get("brake_input") or 0.0)))
                r["lbl_hdr"].config(text=f"PEDALS • {int(round(thr * 100))}% / {int(round(brk * 100))}%")
                bw = max(int(r["thr_c"].winfo_width() or 0), int(r["bw"]))
                r["thr_c"].coords(r["thr_r"], 0, 0, int(round(bw * thr)), 10)
                r["brk_c"].coords(r["brk_r"], 0, 0, int(round(bw * brk)), 10)

            elif w_type == "flag":
                flag_i = int(state.get("flag") or 0)
                f_map = {
                    0: ("GREEN FLAG", STATUS_GREEN),
                    1: ("BLUE FLAG", ACCENT_CYAN),
                    2: ("YELLOW FLAG", STATUS_AMBER),
                    3: ("BLACK FLAG", STATUS_RED),
                    4: ("WHITE FLAG", TEXT_PRIMARY),
                    5: ("CHECKERED", ACCENT_ORANGE),
                    7: ("GREEN FLAG", STATUS_GREEN),
                }
                txt, col = f_map.get(flag_i, ("GREEN FLAG", STATUS_GREEN))
                r["lbl_flag"].config(text=txt, fg=col)

            elif w_type == "compact":
                r["lbl_cpos"].config(text=pos_str)
                r["lbl_cspd"].config(text=f"{speed} KM/H ({gear_str})")
                r["lbl_cfuel"].config(text=f"{fuel:.1f}L")
                r["lbl_cbest"].config(text=best_lap)

    def _draw_mini_track_map(self, canvas: tk.Canvas, lbl_trk: tk.Label, lbl_cars: tk.Label, state: Dict) -> None:
        trk = str(state.get("track") or "TRACK").upper()
        cars = state.get("cars") or []
        outline = state.get("track_outline") or []
        lbl_trk.config(text=f"MAP • {trk[:12]}")
        lbl_cars.config(text=f"{len(cars)} CARS")

        cw = int(canvas.winfo_width() or 180)
        ch = int(canvas.winfo_height() or 120)
        if cw < 20 or ch < 20:
            return
        canvas.delete("all")

        pts = [[float(p[0]), float(p[1])] for p in outline if isinstance(p, (list, tuple)) and len(p) >= 2]
        for c in cars:
            if isinstance(c.get("x"), (int, float)) and isinstance(c.get("z"), (int, float)):
                pts.append([float(c["x"]), float(c["z"])])
        if not pts:
            canvas.create_text(cw / 2, ch / 2, text="STANDBY", fill=TEXT_MUTED, font=_px_font("Consolas", 11))
            return

        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_z, max_z = min(zs), max(zs)
        span_x = max(80.0, max_x - min_x)
        span_z = max(80.0, max_z - min_z)
        pad = 12
        scale = min((cw - pad * 2) / span_x, (ch - pad * 2) / span_z)
        cx0 = (min_x + max_x) / 2.0
        cz0 = (min_z + max_z) / 2.0

        def to_xy(x: float, z: float) -> Tuple[float, float]:
            return (cw / 2.0 + (x - cx0) * scale, ch / 2.0 + (z - cz0) * scale)

        if len(outline) >= 2:
            coords: List[float] = []
            for p in outline:
                sx, sy = to_xy(float(p[0]), float(p[1]))
                coords.extend((sx, sy))
            if state.get("is_track_mapped") and len(coords) >= 4:
                coords.extend((coords[0], coords[1]))
                canvas.create_line(*coords, fill="#242933", width=5, smooth=False, joinstyle="round", capstyle="round")
                canvas.create_line(*coords, fill="#3A4252", width=2, smooth=False, joinstyle="round", capstyle="round")
            elif len(coords) >= 4:
                canvas.create_line(*coords, fill=ACCENT_CYAN, width=2, dash=(4, 3))

        for car in cars:
            if car.get("is_player"):
                continue
            if not (isinstance(car.get("x"), (int, float)) and isinstance(car.get("z"), (int, float))):
                continue
            sx, sy = to_xy(float(car["x"]), float(car["z"]))
            if car.get("is_in_pit"):
                canvas.create_oval(sx - 3, sy - 3, sx + 3, sy + 3, fill=CARD_BG, outline=STATUS_AMBER, width=1.5)
            else:
                canvas.create_oval(sx - 3.5, sy - 3.5, sx + 3.5, sy + 3.5, fill="#949BA8", outline="")

        player = next((c for c in cars if c.get("is_player")), None)
        if player is not None and isinstance(player.get("x"), (int, float)) and isinstance(player.get("z"), (int, float)):
            px, py = to_xy(float(player["x"]), float(player["z"]))
            canvas.create_oval(px - 5, py - 5, px + 5, py + 5, fill=ACCENT_CYAN, outline=TEXT_PRIMARY, width=1.5)

    def _draw_radar_widget(self, canvas: tk.Canvas, lbl_hdr: tk.Label, state: Dict) -> None:
        lat_g = float(state.get("lateral_g") or 0.0)
        lbl_hdr.config(text=f"RADAR • {lat_g:.2f}G")
        cw = int(canvas.winfo_width() or 120)
        ch = int(canvas.winfo_height() or 100)
        if cw < 20 or ch < 20:
            return
        canvas.delete("all")
        cx, cy = cw / 2.0, ch / 2.0
        canvas.create_oval(cx - 28, cy - 28, cx + 28, cy + 28, outline="#242933", width=1)
        canvas.create_rectangle(cx - 8, cy - 15, cx + 8, cy + 15, fill="#1C2029", outline=ACCENT_ORANGE, width=2)
        cars = state.get("cars") or []
        player = next((c for c in cars if c.get("is_player")), None)
        if player is not None:
            px0, pz0 = float(player.get("x", 0.0)), float(player.get("z", 0.0))
            for car in cars:
                if car.get("is_player") or car.get("is_in_pit"):
                    continue
                dx = float(car.get("x", 0.0)) - px0
                dz = float(car.get("z", 0.0)) - pz0
                dist = math.hypot(dx, dz)
                if dist <= 35.0:
                    rx = max(8.0, min(cw - 8.0, cx + dx * 1.5))
                    ry = max(8.0, min(ch - 8.0, cy + dz * 1.5))
                    col = STATUS_RED if dist <= 12.0 else STATUS_AMBER
                    canvas.create_rectangle(rx - 6, ry - 11, rx + 6, ry + 11, fill=col, outline="")
