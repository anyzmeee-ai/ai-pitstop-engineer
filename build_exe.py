"""
PitVoice Pro: Standalone Executable (.exe) Packager using PyInstaller.
Builds a single-click Windows binary for PitVoice Pro.
"""

import os
from pathlib import Path
import subprocess
import sys

_ROOT = Path(__file__).resolve().parent

def build():
    print("=" * 72)
    print("📦 BUILDING PITVOICE PRO STANDALONE EXECUTABLE (.EXE)")
    print("=" * 72)

    # Check if pyinstaller is installed
    try:
        import PyInstaller
    except ImportError:
        print("Installing PyInstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])

    icon_path = _ROOT / "assets" / "favicon.ico"
    icon_arg = [f"--icon={icon_path}"] if icon_path.exists() else []

    # Prepare data files (Windows path separator ;)
    add_data_args = [
        "--add-data", f"{_ROOT / 'preview.html'};.",
        "--add-data", f"{_ROOT / 'assets'};assets",
        "--add-data", f"{_ROOT / 'audio_samples'};audio_samples",
        "--add-data", f"{_ROOT / 'pitvoice-core'};pitvoice-core",
    ]

    # Hidden imports required by uvicorn, fastapi & sounddevice
    hidden_imports = [
        "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops",
        "--hidden-import", "uvicorn.loops.auto",
        "--hidden-import", "uvicorn.protocols",
        "--hidden-import", "uvicorn.protocols.http",
        "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.protocols.websockets",
        "--hidden-import", "uvicorn.protocols.websockets.auto",
        "--hidden-import", "uvicorn.lifespans",
        "--hidden-import", "uvicorn.lifespans.on",
        "--hidden-import", "fastapi",
        "--hidden-import", "websockets",
        "--hidden-import", "sounddevice",
        "--hidden-import", "edge_tts",
        "--hidden-import", "colorama",
        "--hidden-import", "pynput.keyboard._win32",
        "--hidden-import", "yaml",
    ]

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", "PitVoice",
        "--onedir",
        "--noconfirm",
        *icon_arg,
        *add_data_args,
        *hidden_imports,
        str(_ROOT / "run.py")
    ]

    print("Running PyInstaller command:")
    print(" ".join(cmd))
    subprocess.check_call(cmd)

    print("\n✅ Build complete! Executable is located in:")
    print(f"   {_ROOT / 'dist' / 'PitVoice' / 'PitVoice.exe'}")


if __name__ == "__main__":
    build()
