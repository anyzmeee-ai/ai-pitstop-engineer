"""
RaceEngAI: Standalone Executable (.exe) Packager using PyInstaller.
Builds a single-click Windows binary for RaceEngAI.
"""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

_ROOT = Path(__file__).resolve().parent


def _write_windows_version_file(target_path: Path) -> list:
    """Generates a PyInstaller VSVersionInfo file so Windows shows 'RaceEngAI' in Taskbar & Task Manager."""
    try:
        from PyInstaller.utils.win32.versioninfo import (
            VSVersionInfo,
            FixedFileInfo,
            StringFileInfo,
            StringTable,
            StringStruct,
            VarFileInfo,
            VarStruct,
        )

        target_path.parent.mkdir(parents=True, exist_ok=True)
        vi = VSVersionInfo(
            ffi=FixedFileInfo(
                filevers=(1, 0, 0, 0),
                prodvers=(1, 0, 0, 0),
                mask=0x3F,
                flags=0x0,
                OS=0x40004,
                fileType=0x1,
                subtype=0x0,
                date=(0, 0),
            ),
            kids=[
                StringFileInfo(
                    [
                        StringTable(
                            "040904B0",
                            [
                                StringStruct("CompanyName", "RaceEngAI"),
                                StringStruct("FileDescription", "RaceEngAI"),
                                StringStruct("FileVersion", "1.0.0.0"),
                                StringStruct("InternalName", "RaceEngAI"),
                                StringStruct("OriginalFilename", "RaceEngAI.exe"),
                                StringStruct("ProductName", "RaceEngAI"),
                                StringStruct("ProductVersion", "1.0.0.0"),
                            ],
                        )
                    ]
                ),
                VarFileInfo([VarStruct("Translation", [1033, 1200])]),
            ],
        )
        target_path.write_text(str(vi), encoding="utf-8")
        return [f"--version-file={target_path}"]
    except Exception:
        return []


def build():
    print("=" * 72)
    print("📦 BUILDING RACEENGAI STANDALONE EXECUTABLE (.EXE)")
    print("=" * 72)

    # Check if pyinstaller is installed
    try:
        import PyInstaller
    except ImportError:
        print("Installing PyInstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])

    icon_path = _ROOT / "assets" / "favicon.ico"
    icon_arg = [f"--icon={icon_path}"] if icon_path.exists() else []
    version_arg = _write_windows_version_file(_ROOT / "build" / "version_info.txt")

    # Prepare data files (Windows path separator ;)
    add_data_args = [
        "--add-data", f"{_ROOT / 'preview.html'};.",
        "--add-data", f"{_ROOT / 'phone.html'};.",
        "--add-data", f"{_ROOT / 'assets'};assets",
        "--add-data", f"{_ROOT / 'audio_samples'};audio_samples",
        "--add-data", f"{_ROOT / 'tracks'};tracks",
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
        "--hidden-import", "src.spotter",
        "--hidden-import", "src.overlay_hud",
        "--hidden-import", "src.qr_svg",
        "--hidden-import", "tkinter",
        "--hidden-import", "_tkinter",
        "--collect-submodules", "tkinter",
        "--hidden-import", "dotenv",
        "--hidden-import", "groq",
        "--hidden-import", "httpx",
        "--hidden-import", "onnxruntime",
        "--collect-data", "onnxruntime",
        "--hidden-import", "websockets",
        "--hidden-import", "sounddevice",
        "--collect-submodules", "sounddevice",
        "--collect-data", "sounddevice",
        "--hidden-import", "pycaw",
        "--collect-submodules", "pycaw",
        "--hidden-import", "comtypes",
        "--collect-submodules", "comtypes",
        "--hidden-import", "psutil",
        "--hidden-import", "miniaudio",
        "--hidden-import", "scipy.signal",
        "--hidden-import", "edge_tts",
        "--hidden-import", "soundfile",
    ]
    if importlib.util.find_spec("kokoro_onnx") is not None:
        hidden_imports.extend(["--collect-all", "kokoro_onnx"])
        if importlib.util.find_spec("espeakng_loader") is not None:
            hidden_imports.extend(["--collect-all", "espeakng_loader"])
        if importlib.util.find_spec("phonemizer") is not None:
            hidden_imports.extend(["--collect-all", "phonemizer"])
        if importlib.util.find_spec("dlinfo") is not None:
            hidden_imports.extend(["--hidden-import", "dlinfo"])
    hidden_imports += [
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
        "--name", "RaceEngAI",
        "--onedir",
        "--windowed",
        "--noconfirm",
        *icon_arg,
        *version_arg,
        *add_data_args,
        *hidden_imports,
        str(_ROOT / "run.py")
    ]

    print("Running PyInstaller command:")
    print(" ".join(cmd))
    subprocess.check_call(cmd)

    # Ensure persistent tracks/ folder exists beside RaceEngAI.exe and copy any pre-bundled tracks
    dist_tracks_dir = _ROOT / "dist" / "RaceEngAI" / "tracks"
    dist_tracks_dir.mkdir(parents=True, exist_ok=True)
    src_tracks_dir = _ROOT / "tracks"
    if src_tracks_dir.exists():
        for track_file in src_tracks_dir.glob("*.json"):
            shutil.copy2(track_file, dist_tracks_dir / track_file.name)

    print("\n✅ Build complete! Executable is located in:")
    print(f"   {_ROOT / 'dist' / 'RaceEngAI' / 'RaceEngAI.exe'}")


if __name__ == "__main__":
    build()
