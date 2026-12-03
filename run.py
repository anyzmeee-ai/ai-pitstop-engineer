"""
RaceEngAI: Root Application Launcher & Web Dashboard Bridge.
Assetto Corsa Competizione (ACC) AI Race Engineer.
"""

import argparse
import os
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
os.environ.setdefault("SDL_JOYSTICK_RAWINPUT", "0")
os.environ.setdefault("SDL_JOYSTICK_HIDAPI", "0")
os.environ.setdefault("SDL_XINPUT_ENABLED", "0")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser

# Ensure safe UTF-8 console output (and handle --windowed where stdout/stderr can be None)
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is None:
        try:
            setattr(sys, _stream_name, open(os.devnull, "w", encoding="utf-8"))
        except Exception:
            pass
    elif hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Ensure pitvoice-core root directory is in sys.path
_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
_CORE_DIR = _ROOT / "pitvoice-core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))


APP_WINDOW_TITLE = "RaceEngAI"


def parse_launcher_args(args=None):
    """Parses command-line arguments for the RaceEngAI launcher."""
    parser = argparse.ArgumentParser(
        description="RaceEngAI: Assetto Corsa Competizione (ACC) AI Race Engineer Launcher"
    )
    parser.add_argument(
        "--mode",
        choices=["desktop", "web", "cli"],
        default="desktop",
        help="Run mode: 'desktop' (native window, default), 'web' (browser), or 'cli' (terminal UI)"
    )
    parser.add_argument(
        "--desktop",
        dest="mode",
        action="store_const",
        const="desktop",
        help="Shortcut to run in native Desktop App mode (default)"
    )
    parser.add_argument(
        "--cli",
        dest="mode",
        action="store_const",
        const="cli",
        help="Shortcut to run in interactive terminal UI mode"
    )
    parser.add_argument(
        "--web",
        dest="mode",
        action="store_const",
        const="web",
        help="Shortcut to run in Web Dashboard (browser) mode"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the web server (default: 8000)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind the web server (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not automatically open the browser on startup"
    )
    return parser.parse_args(args)


def open_browser_delayed(url: str, delay_s: float = 0.8):
    """Opens the user's default browser after a short delay so uvicorn can bind first."""
    time.sleep(delay_s)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def find_available_port(host: str, preferred_port: int, max_tries: int = 10) -> int:
    """Finds an available TCP port starting from preferred_port."""
    for offset in range(max_tries):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


def wait_for_server(host: str, port: int, timeout_s: float = 10.0) -> bool:
    """Polls until the local HTTP server accepts TCP connections."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def calculate_window_rect(
    work_rect_phys: tuple,
    dpi: int = 96,
    target_w: int = 1140,
    target_h: int = 680,
) -> tuple:
    """
    Computes DPI-aware logical `(x, y, width, height, min_w, min_h)` so the
    desktop window fits comfortably within the monitor work area (~84%) and
    opens centered regardless of Windows display scaling (e.g. 125%/150%).
    """
    wx, wy, wr, wb = [int(v) for v in work_rect_phys]
    scale = max(1.0, float(dpi or 96) / 96.0)
    work_x_log = wx / scale
    work_y_log = wy / scale
    work_w_log = max(640.0, (wr - wx) / scale)
    work_h_log = max(480.0, (wb - wy) / scale)

    max_fit_w = max(640, int(work_w_log - 32))
    max_fit_h = max(480, int(work_h_log - 32))
    win_w = max(860, min(int(target_w), int(round(work_w_log * 0.84))))
    win_h = max(540, min(int(target_h), int(round(work_h_log * 0.84))))
    win_w = min(win_w, max_fit_w)
    win_h = min(win_h, max_fit_h)

    win_x = int(round(work_x_log + (work_w_log - win_w) / 2.0))
    win_y = int(round(work_y_log + (work_h_log - win_h) / 2.0))
    min_w = min(960, win_w)
    min_h = min(580, win_h)
    return (win_x, win_y, win_w, win_h, min_w, min_h)


def compute_centered_window_geometry(target_w: int = 1140, target_h: int = 680) -> tuple:
    """Queries the primary monitor work area and DPI to return centered logical geometry."""
    if os.name != "nt":
        return (None, None, target_w, target_h, min(960, target_w), min(580, target_h))
    try:
        import ctypes
        from ctypes import wintypes

        class _MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        user32 = ctypes.windll.user32
        MONITOR_DEFAULTTOPRIMARY = 1
        hmon = user32.MonitorFromPoint(wintypes.POINT(0, 0), MONITOR_DEFAULTTOPRIMARY)
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return (None, None, target_w, target_h, min(960, target_w), min(580, target_h))

        dpi_val = 96
        try:
            dpi_x = ctypes.c_uint(96)
            dpi_y = ctypes.c_uint(96)
            if ctypes.windll.shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y)) == 0:
                dpi_val = int(dpi_x.value or 96)
        except Exception:
            try:
                dpi_val = int(user32.GetDpiForSystem() or 96)
            except Exception:
                dpi_val = 96

        work_rect = (mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom)
        return calculate_window_rect(work_rect, dpi=dpi_val, target_w=target_w, target_h=target_h)
    except Exception:
        return (None, None, target_w, target_h, min(960, target_w), min(580, target_h))


def _bring_window_to_front(win) -> None:
    """
    Promotes the newly created desktop window to the foreground / top Z-order
    on startup, then clears temporary TopMost so normal app switching works.
    """
    if os.name != "nt":
        return
    try:
        import ctypes

        hwnd = 0
        native = getattr(win, "native", None)
        if native is not None and hasattr(native, "Handle"):
            hwnd = int(native.Handle.ToInt32())
        if not hwnd:
            return

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        SW_RESTORE = 9
        HWND_TOP = 0
        HWND_TOPMOST = -1
        HWND_NOTOPMOST = -2
        SWP_NOMOVE = 0x0002
        SWP_NOSIZE = 0x0001
        SWP_SHOWWINDOW = 0x0040

        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)

        # Momentarily assert TopMost + attached foreground activation so Windows
        # Explorer / launcher process does not push the cold-started window behind.
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)

        fg_hwnd = user32.GetForegroundWindow()
        curr_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        win_tid = user32.GetWindowThreadProcessId(hwnd, None)

        attached_fg = False
        attached_win = False
        try:
            if fg_tid and fg_tid != curr_tid:
                attached_fg = bool(user32.AttachThreadInput(curr_tid, fg_tid, True))
            if win_tid and win_tid != curr_tid:
                attached_win = bool(user32.AttachThreadInput(curr_tid, win_tid, True))

            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            user32.SetActiveWindow(hwnd)
        finally:
            if attached_win:
                user32.AttachThreadInput(curr_tid, win_tid, False)
            if attached_fg:
                user32.AttachThreadInput(curr_tid, fg_tid, False)

        # Clear temporary TopMost while keeping the window at top of normal Z-order
        try:
            if getattr(win, "on_top", False):
                win.on_top = False
        except Exception:
            pass
        user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
        user32.SetWindowPos(hwnd, HWND_TOP, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
    except Exception:
        pass


def get_webview_storage_dir() -> Path:
    """Returns persistent Edge WebView2 user-data directory inside the user data root."""
    from src.config import get_user_data_dir

    webview_dir = get_user_data_dir() / "webview2_data"
    webview_dir.mkdir(parents=True, exist_ok=True)
    return webview_dir


def launch():
    args = parse_launcher_args()

    if args.mode == "cli":
        from src.main import main as run_cli_main
        run_cli_main()
    elif args.mode == "desktop":
        import uvicorn
        import webview
        from src.config import get_config_path, get_user_data_dir
        from src.overlay_hud import TkOverlayHUD, enable_windows_dpi_awareness
        from src.server import (
            app,
            get_overlay_layout_widgets,
            get_overlay_live_state,
            set_overlay_controller,
        )

        # Ensure Per-Monitor DPI awareness BEFORE Tkinter or pywebview initializes windows
        enable_windows_dpi_awareness()

        cfg_path = get_config_path()
        data_dir = get_user_data_dir()
        webview_storage_dir = get_webview_storage_dir()
        print(f"[STORAGE] Config: {cfg_path} | Data dir: {data_dir}")

        port = find_available_port(args.host, args.port)
        url = f"http://{args.host}:{port}"

        config = uvicorn.Config(
            app,
            host=args.host,
            port=port,
            log_level="warning",
            log_config=None
        )
        server = uvicorn.Server(config)
        server_thread = threading.Thread(target=server.run, daemon=True)
        server_thread.start()

        wait_for_server(args.host, port, timeout_s=10.0)

        # Native Tkinter transparent click-through OSD overlay (Default-OFF on startup).
        # Registered upfront cleanly; started once main_win is shown so Tcl/Tk never
        # interferes with startup foreground window activation.
        overlay_hud = TkOverlayHUD(
            state_getter=get_overlay_live_state,
            layout_getter=get_overlay_layout_widgets,
            refresh_ms=50,
        )
        set_overlay_controller(
            overlay_hud.set_visible,
            reload_cb=overlay_hud.reload_layout,
            debug_cb=overlay_hud.get_debug_info,
        )

        win_x, win_y, win_w, win_h, min_w, min_h = compute_centered_window_geometry()
        create_kwargs = dict(
            width=win_w,
            height=win_h,
            min_size=(min_w, min_h),
            on_top=True,
            background_color="#0B0D10",
        )
        if win_x is not None and win_y is not None:
            create_kwargs["x"] = win_x
            create_kwargs["y"] = win_y

        main_win = webview.create_window(
            APP_WINDOW_TITLE,
            url,
            **create_kwargs,
        )

        def _on_main_shown():
            _bring_window_to_front(main_win)

        def _on_main_ready():
            overlay_hud.start(wait_ready=True, timeout_s=3.0)

        def _on_main_closed():
            overlay_hud.stop()

        main_win.events.shown += _on_main_shown
        main_win.events.closed += _on_main_closed

        try:
            webview.start(
                _on_main_ready,
                storage_path=str(webview_storage_dir),
                private_mode=False,
            )
        finally:
            overlay_hud.stop()
            server.should_exit = True
    else:
        import uvicorn
        from src.config import get_config_path, get_user_data_dir

        print(f"[STORAGE] Config: {get_config_path()} | Data dir: {get_user_data_dir()}")
        url = f"http://{args.host}:{args.port}"
        print("=" * 72)
        print("RACEENGAI: ASSETTO CORSA COMPETIZIONE AI RACE ENGINEER")
        print(f"Web Dashboard live at: {url}")
        print("   Press Ctrl+C to stop.")
        print("=" * 72)

        if not args.no_browser:
            threading.Thread(
                target=open_browser_delayed,
                args=(url,),
                daemon=True
            ).start()

        # Run uvicorn server
        from src.server import app
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    try:
        launch()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        import traceback
        err_text = traceback.format_exc()
        print(f"\n[ERROR] RaceEngAI gagal dijalankan: {exc}")
        print(err_text)
        if getattr(sys, "frozen", False):
            try:
                from src.config import atomic_write_text, get_crash_log_path

                atomic_write_text(get_crash_log_path(), err_text, encoding="utf-8")
            except Exception:
                try:
                    log_path = Path(sys.executable).resolve().parent / "raceengai_crash.log"
                    log_path.write_text(err_text, encoding="utf-8")
                except Exception:
                    pass
            try:
                input("\nTekan Enter untuk menutup jendela ini...")
            except Exception:
                pass
        sys.exit(1)
