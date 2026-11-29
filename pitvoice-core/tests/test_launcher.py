"""
Unit tests for PitVoice Pro Master Application Launcher.
"""
import pytest
import sys
from pathlib import Path

# Add project root to path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from run import parse_launcher_args


def test_launcher_default_args():
    args = parse_launcher_args([])
    assert args.mode == "desktop"
    assert args.port == 8000
    assert args.host == "127.0.0.1"
    assert args.no_browser is False


def test_launcher_cli_flag():
    args = parse_launcher_args(["--cli"])
    assert args.mode == "cli"


def test_launcher_custom_port():
    args = parse_launcher_args(["--port", "8080", "--no-browser"])
    assert args.port == 8080
    assert args.no_browser is True
