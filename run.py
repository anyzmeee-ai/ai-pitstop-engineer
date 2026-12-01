"""
PitVoice Pro: Root Application Launcher & Web Dashboard Bridge.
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


def parse_launcher_args(args=None):
    """Parses command-line arguments for the PitVoice launcher."""
    parser = argparse.ArgumentParser(
        description="PitVoice Pro: Assetto Corsa Competizione (ACC) AI Race Engineer Launcher"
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


def launch():
    args = parse_launcher_args()

    if args.mode == "cli":
        from src.main import main as run_cli_main
        run_cli_main()
    elif args.mode == "desktop":
        import uvicorn
        import webview
        from src.overlay_hud import TkOverlayHUD, enable_windows_dpi_awareness
        from src.server import (
            app,
            get_overlay_layout_widgets,
            get_overlay_live_state,
            set_overlay_controller,
        )

        # Ensure Per-Monitor DPI awareness BEFORE Tkinter or pywebview initializes windows
        enable_windows_dpi_awareness()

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

        # Native Tkinter transparent click-through OSD overlay (Default-OFF on startup)
        overlay_hud = TkOverlayHUD(
            state_getter=get_overlay_live_state,
            layout_getter=get_overlay_layout_widgets,
            refresh_ms=50,
        )
        overlay_hud.start(wait_ready=True, timeout_s=3.0)
        set_overlay_controller(
            overlay_hud.set_visible,
            reload_cb=overlay_hud.reload_layout,
            debug_cb=overlay_hud.get_debug_info,
        )

        main_win = webview.create_window(
            "RaceEng AI — PitVoice Pro",
            url,
            width=1360,
            height=860,
            min_size=(1024, 680),
            background_color="#0B0D10"
        )

        def _on_main_closed():
            overlay_hud.stop()

        main_win.events.closed += _on_main_closed

        try:
            webview.start()
        finally:
            overlay_hud.stop()
            server.should_exit = True
    else:
        import uvicorn
        url = f"http://{args.host}:{args.port}"
        print("=" * 72)
        print("PITVOICE PRO: ASSETTO CORSA COMPETIZIONE AI RACE ENGINEER")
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
        print(f"\n[ERROR] PitVoice Pro gagal dijalankan: {exc}")
        print(err_text)
        if getattr(sys, "frozen", False):
            try:
                log_path = Path(sys.executable).resolve().parent / "pitvoice_crash.log"
                log_path.write_text(err_text, encoding="utf-8")
            except Exception:
                pass
            try:
                input("\nTekan Enter untuk menutup jendela ini...")
            except Exception:
                pass
        sys.exit(1)
