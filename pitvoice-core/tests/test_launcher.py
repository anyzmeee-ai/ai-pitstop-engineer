"""
Unit tests for RaceEngAI Master Application Launcher.
"""
import pytest
import sys
from pathlib import Path
from types import SimpleNamespace

# Add project root to path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from run import APP_WINDOW_TITLE, calculate_window_rect, get_webview_storage_dir, parse_launcher_args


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


def test_calculate_window_rect_150_dpi_centered():
    # 1920x1200 at 150% DPI (144 DPI) -> 1280x800 logical screen
    x, y, w, h, min_w, min_h = calculate_window_rect((0, 0, 1920, 1200), dpi=144)
    assert w == 1075
    assert h == 672
    assert x == (1280 - w) // 2
    assert y == (800 - h) // 2
    assert min_w <= w
    assert min_h <= h


def test_calculate_window_rect_100_dpi_1080p_centered():
    # 1920x1080 (with 48px taskbar -> 1920x1032) at 100% DPI
    x, y, w, h, _, _ = calculate_window_rect((0, 0, 1920, 1032), dpi=96)
    assert w == 1140
    assert h == 680
    assert x == (1920 - 1140) // 2
    assert y == (1032 - 680) // 2


def test_webview_storage_dir_uses_user_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PITVOICE_DATA_DIR", str(tmp_path))
    wv_dir = get_webview_storage_dir()
    assert wv_dir == tmp_path / "webview2_data"
    assert wv_dir.exists()


def test_launcher_window_title_and_branding(monkeypatch, tmp_path):
    assert APP_WINDOW_TITLE == "RaceEngAI"
    monkeypatch.setenv("PITVOICE_DATA_DIR", str(tmp_path))

    captured = {}

    class _FakeEvent:
        def __iadd__(self, cb):
            return self

    class _FakeWin:
        events = SimpleNamespace(shown=_FakeEvent(), closed=_FakeEvent())

    fake_webview = SimpleNamespace(
        create_window=lambda title, url, **kw: captured.setdefault("title", title) and _FakeWin(),
        start=lambda *a, **kw: None,
    )
    fake_uvicorn = SimpleNamespace(
        Config=lambda *a, **kw: SimpleNamespace(),
        Server=lambda cfg: SimpleNamespace(run=lambda: None, should_exit=False),
    )
    fake_hud_mod = SimpleNamespace(
        TkOverlayHUD=lambda **kw: SimpleNamespace(start=lambda **k: None, stop=lambda: None, set_visible=lambda *a: None, reload_layout=lambda: None, get_debug_info=lambda: {}),
        enable_windows_dpi_awareness=lambda: None,
    )
    fake_server_mod = SimpleNamespace(
        app=object(),
        get_overlay_layout_widgets=lambda: [],
        get_overlay_live_state=lambda: {},
        set_overlay_controller=lambda *a, **kw: None,
    )

    monkeypatch.setitem(sys.modules, "webview", fake_webview)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setitem(sys.modules, "src.overlay_hud", fake_hud_mod)
    monkeypatch.setitem(sys.modules, "src.server", fake_server_mod)

    import run as launcher_mod
    monkeypatch.setattr(launcher_mod, "parse_launcher_args", lambda: SimpleNamespace(mode="desktop", host="127.0.0.1", port=8769, no_browser=True))
    monkeypatch.setattr(launcher_mod, "find_available_port", lambda h, p: p)
    monkeypatch.setattr(launcher_mod, "wait_for_server", lambda *a, **kw: True)
    monkeypatch.setattr(launcher_mod, "compute_centered_window_geometry", lambda: (0, 0, 1140, 680, 960, 580))

    launcher_mod.launch()
    assert captured["title"] == "RaceEngAI"
