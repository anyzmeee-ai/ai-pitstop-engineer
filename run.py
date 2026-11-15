"""
PitVoice Pro: Root Application Launcher & Web Dashboard Bridge.
Assetto Corsa Competizione (ACC) AI Race Engineer.
"""

import argparse
from pathlib import Path
import sys
import threading
import time
import webbrowser

# Ensure pitvoice-core root directory is in sys.path
_ROOT = Path(__file__).resolve().parent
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
        choices=["web", "cli"],
        default="web",
        help="Run mode: 'web' (browser dashboard) or 'cli' (interactive terminal tabs)"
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
        help="Shortcut to run in Web Dashboard mode (default)"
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


def launch():
    args = parse_launcher_args()

    if args.mode == "cli":
        from src.main import main as run_cli_main
        run_cli_main()
    else:
        import uvicorn
        url = f"http://{args.host}:{args.port}"
        print("=" * 72)
        print("🎧 PITVOICE PRO: ASSETTO CORSA COMPETIZIONE AI RACE ENGINEER")
        print(f"📡 Web Dashboard live at: {url}")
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
    launch()
