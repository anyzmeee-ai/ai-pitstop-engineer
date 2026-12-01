"""
Unit & Integration Tests for Native Tkinter Transparent Click-Through OSD HUD.
"""
import ctypes
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.overlay_hud import (
    ACCENT_CYAN,
    CARD_BG,
    CARD_BORDER,
    CARD_ELEVATED,
    CHROMA_KEY,
    GWL_EXSTYLE,
    STATUS_AMBER,
    STATUS_GREEN,
    STATUS_RED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TkOverlayHUD,
    WS_EX_LAYERED,
    WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW,
    WS_EX_TRANSPARENT,
    compute_block_geometry,
    compute_click_through_ex_style,
    get_primary_monitor_physical_rect,
    rpm_bar_color,
    tyre_psi_color,
)


def test_overlay_design_tokens_never_collide_with_chroma_key():
    card_colors = [
        CARD_BG,
        CARD_ELEVATED,
        CARD_BORDER,
        TEXT_PRIMARY,
        TEXT_SECONDARY,
        ACCENT_CYAN,
        STATUS_GREEN,
        STATUS_AMBER,
        STATUS_RED,
    ]
    assert CHROMA_KEY == "#010203"
    assert CHROMA_KEY not in card_colors


def test_compute_click_through_preserves_layered_bit():
    style = compute_click_through_ex_style(WS_EX_LAYERED)
    assert style & WS_EX_LAYERED
    assert style & WS_EX_TRANSPARENT
    assert style & WS_EX_TOOLWINDOW
    assert style & WS_EX_NOACTIVATE


def test_tyre_psi_and_rpm_color_thresholds():
    assert tyre_psi_color(27.0) == STATUS_GREEN
    assert tyre_psi_color(26.2) == STATUS_AMBER
    assert tyre_psi_color(25.0) == STATUS_RED
    assert rpm_bar_color(0.50) == ACCENT_CYAN
    assert rpm_bar_color(0.75) == STATUS_AMBER
    assert rpm_bar_color(0.92) == STATUS_RED


def test_compute_block_geometry_clamping():
    # Percentage coordinates mapped cleanly onto 1920x1200 physical pixels
    x, y, w, h = compute_block_geometry({"x": 74, "y": 74, "w": 24, "h": 22}, 1920, 1200)
    assert x == int(round(0.74 * 1920))
    assert y == int(round(0.74 * 1200))
    assert w == int(round(0.24 * 1920))
    assert h == int(round(0.22 * 1200))
    assert x + w <= 1920 and y + h <= 1200

    # Overflowing right/bottom edge gets strictly clamped inside screen
    xc, yc, wc, hc = compute_block_geometry({"x": 95, "y": 95, "w": 20, "h": 15}, 1920, 1200)
    assert xc + wc == 1920
    assert yc + hc == 1200
    assert xc >= 0 and yc >= 0


def test_tk_overlay_hud_default_off_toggle_and_layout_reload():
    poll_count = 0
    active_layout = [
        {"type": "position", "x": 2, "y": 3, "w": 16, "h": 13, "opacity": 90},
        {"type": "dash", "x": 40, "y": 3, "w": 20, "h": 16, "opacity": 90},
        {"type": "relative", "x": 74, "y": 74, "w": 24, "h": 22, "opacity": 90},
    ]

    def sample_state():
        nonlocal poll_count
        poll_count += 1
        return {
            "is_live": True,
            "position": 3,
            "completed_laps": 4,
            "total_laps": 15,
            "current_lap_time": "1:47.821",
            "best_lap_time": "1:46.990",
            "last_lap_time": "1:47.410",
            "gear_str": "4",
            "speed_kmh": 212.5,
            "rpm": 7650,
            "max_rpm": 8500,
            "throttle_input": 0.9,
            "brake_input": 0.1,
            "flag": 7,
            "track": "monza",
            "tyres_psi": [27.0, 27.1, 26.5, 28.4],
            "tyres_temp": [84, 85, 80, 91],
            "fuel_liters": 32.4,
            "fuel_per_lap": 2.75,
            "laps_remaining": 11.8,
            "gap_ahead": 1.12,
            "gap_behind": 2.45,
            "engineer_name": "Alex",
            "radio_text": "Box this lap, tyres ready.",
            "radio_state": "DRIVER_SPEAKING",
            "is_ai_speaking": False,
        }

    hud = TkOverlayHUD(
        state_getter=sample_state,
        layout_getter=lambda: list(active_layout),
        refresh_ms=30,
    )
    hud.start(wait_ready=True, timeout_s=4.0)
    try:
        assert hud.is_visible() is False
        assert hud._root is not None
        assert len(hud._cards) == 3

        # Pause UI redraws when OFF
        time.sleep(0.15)
        assert poll_count == 0

        # Toggle ON -> shows & starts 20Hz polling + full physical monitor rect + click-through flags
        assert hud.set_visible(True) is True
        time.sleep(0.25)
        assert poll_count >= 1
        by_type = {c["type"]: c for c in hud._cards}
        assert by_type["position"]["refs"]["lbl_pos"].cget("text") == "P3"
        assert by_type["dash"]["refs"]["lbl_speed"].cget("text") == "212"

        if os.name == "nt":
            _mx, _my, phys_w, phys_h = get_primary_monitor_physical_rect()
            hwnd = ctypes.windll.user32.GetParent(hud._root.winfo_id()) or hud._root.winfo_id()
            ex = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            assert ex & WS_EX_LAYERED
            assert ex & WS_EX_TRANSPARENT
            assert ex & WS_EX_TOOLWINDOW
            assert ex & WS_EX_NOACTIVATE
            # Verify window covers true physical monitor dimensions (no 150% DPI 1280x800 clipping)
            class _RECT(ctypes.Structure):
                _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
            rc = _RECT()
            ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rc))
            assert (rc.right - rc.left) == phys_w
            assert (rc.bottom - rc.top) == phys_h

        # Mutate layout preset & trigger RELOAD_LAYOUT -> renders new widget set live
        active_layout[:] = [
            {"type": "compact", "x": 33, "y": 3, "w": 34, "h": 10, "opacity": 90},
            {"type": "pedals", "x": 10, "y": 75, "w": 15, "h": 16, "opacity": 90},
            {"type": "flag", "x": 80, "y": 10, "w": 14, "h": 11, "opacity": 90},
        ]
        hud.reload_layout()
        time.sleep(0.20)
        assert [c["type"] for c in hud._cards] == ["compact", "pedals", "flag"]
        assert hud._cards[0]["refs"]["lbl_cpos"].cget("text") == "P3"

        # Toggle OFF -> hides cleanly and stops polling
        assert hud.toggle() is False
        time.sleep(0.12)
        count_when_hidden = poll_count
        time.sleep(0.15)
        assert poll_count == count_when_hidden
    finally:
        hud.stop()
