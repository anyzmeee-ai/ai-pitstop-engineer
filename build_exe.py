"""
PitVoice Pro: Standalone Executable (.exe) Packager using PyInstaller.
Builds a single-click Windows binary for PitVoice Pro.
"""

import os
from pathlib import Path
import shutil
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
        "--add-data", f"{_ROOT / 'phone.html'};.",
        "--add-data", f"{_ROOT / 'assets'};assets",
        "--add-data", f"{_ROOT / 'audio_samples'};audio_samples",
        "--add-data", f"{_ROOT / 'pitvoice-core'};pitvoice-core",
    ]

    # Hidden imports & submodule collections required by uvicorn, fastapi, pitvoice-core & audio
    hidden_imports = [
        "--paths", str(_ROOT / "pitvoice-core"),
        "--collect-submodules", "fastapi",
        "--collect-submodules", "starlette",
        "--collect-submodules", "uvicorn",
        "--hidden-import", "src.server",
        "--hidden-import", "src.main",
        "--hidden-import", "src.overlay_hud",
        "--hidden-import", "src.qr_svg",
        "--hidden-import", "tkinter",
        "--hidden-import", "_tkinter",
        "--collect-submodules", "tkinter",
        "--hidden-import", "dotenv",
        "--hidden-import", "groq",
        "--hidden-import", "httpx",
        "--hidden-import", "websockets",
        "--hidden-import", "sounddevice",
        "--collect-submodules", "sounddevice",
        "--collect-data", "sounddevice",
        "--hidden-import", "edge_tts",
        "--hidden-import", "colorama",
        "--hidden-import", "pynput.keyboard._win32",
        "--collect-submodules", "pynput",
        "--collect-submodules", "pygame",
        "--hidden-import", "yaml",
        "--collect-submodules", "webview",
        "--collect-data", "webview",
        "--collect-submodules", "pythonnet",
        "--collect-submodules", "clr_loader",
        "--collect-data", "clr_loader",
    ]

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", "PitVoice",
        "--onedir",
        "--windowed",
        "--noconfirm",
        *icon_arg,
        *add_data_args,
        *hidden_imports,
        str(_ROOT / "run.py")
    ]

    print("Running PyInstaller command:")
    print(" ".join(cmd))
    subprocess.check_call(cmd)

    # Ensure persistent tracks/ folder exists beside PitVoice.exe and copy any pre-bundled tracks
    dist_tracks_dir = _ROOT / "dist" / "PitVoice" / "tracks"
    dist_tracks_dir.mkdir(parents=True, exist_ok=True)
    src_tracks_dir = _ROOT / "tracks"
    if src_tracks_dir.exists():
        for track_file in src_tracks_dir.glob("*.json"):
            shutil.copy2(track_file, dist_tracks_dir / track_file.name)

    print("\n✅ Build complete! Executable is located in:")
    print(f"   {_ROOT / 'dist' / 'PitVoice' / 'PitVoice.exe'}")


if __name__ == "__main__":
    build()
