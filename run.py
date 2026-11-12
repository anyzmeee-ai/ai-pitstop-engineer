"""
PitVoice Pro: Root Application Launcher.
Assetto Corsa Competizione (ACC) AI Race Engineer.
"""
import sys
from pathlib import Path

# Add pitvoice-core to sys.path
core_dir = Path(__file__).resolve().parent / "pitvoice-core"
if str(core_dir) not in sys.path:
    sys.path.insert(0, str(core_dir))

from src.main import main

if __name__ == "__main__":
    main()
