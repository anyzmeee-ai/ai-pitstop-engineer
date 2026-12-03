"""
Unit tests for RaceEngAI Web Server & Telemetry WebSocket.
"""
import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

# Ensure pitvoice-core root is in sys.path
_CORE_DIR = Path(__file__).resolve().parent.parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from src.server import app, telemetry_hub
from src.telemetry import MockTelemetryProvider, TelemetrySnapshot


@pytest.fixture
def client(tmp_path, monkeypatch):
    import shutil
    from src import server
    from src.config import load_config

    orig_cfg = server.telemetry_hub.config
    monkeypatch.setenv("PITVOICE_DATA_DIR", str(tmp_path))
    tmp_cfg = tmp_path / "config.yaml"
    repo_cfg = _CORE_DIR / "config.yaml"
    if repo_cfg.exists():
        shutil.copy2(repo_cfg, tmp_cfg)
    else:
        tmp_cfg.write_text("app:\n  name: RaceEng AI\n", encoding="utf-8")

    server.telemetry_hub.config = load_config(str(tmp_cfg))
    server.telemetry_hub.set_provider(MockTelemetryProvider())
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        server.telemetry_hub.config = orig_cfg


def test_status_endpoint(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "provider" in data
    assert "car_model" in data
    assert "track" in data
    assert data["status"] in ["live", "standby", "mock"]


def test_root_serves_preview_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "RaceEngAI" in response.text


def test_telemetry_websocket(client):
    with client.websocket_connect("/ws/telemetry") as websocket:
        data = websocket.receive_json()
        assert "speed_kmh" in data
        assert "gear_str" in data
        assert "rpm" in data
        assert "fuel_liters" in data
        assert "tyres_psi" in data
        assert len(data["tyres_psi"]) == 4
        assert "is_live" in data
        assert "circuit_trace" in data
        assert "track_id" in data
        assert "cars" in data
        assert "track_outline" in data
        assert "track_outline_saved" in data
        assert "is_track_mapped" in data


def test_track_spline_recorder_samples_and_saves_on_lap_complete(tmp_path):
    from src.server import TrackSplineRecorder

    rec = TrackSplineRecorder(tracks_dir=tmp_path, sample_distance_m=5.0)

    def make_snap(x, z, laps=0, track_id="test_circuit"):
        return TelemetrySnapshot(
            is_live=True,
            track=track_id,
            track_id=track_id,
            completed_laps=laps,
            cars=[{"car_id": 1, "is_player": True, "x": x, "z": z, "normalized_pos": 0.1}],
        )

    # Initial point recorded
    rec.update(make_snap(0.0, 0.0, laps=0))
    # Point within 5m ignored
    rec.update(make_snap(3.0, 2.0, laps=0))
    assert len(rec.get_outline_payload("test_circuit")["track_outline_live"]) == 1

    # Distinct points > 5m apart recorded
    rec.update(make_snap(10.0, 0.0, laps=0))
    rec.update(make_snap(10.0, 12.0, laps=0))
    rec.update(make_snap(0.0, 12.0, laps=0))
    info = rec.get_outline_payload("test_circuit")
    assert len(info["track_outline_live"]) == 4
    assert info["track_outline_saved"] is False
    assert not (tmp_path / "test_circuit.json").exists()

    # Complete lap -> saves closed loop JSON to tracks/test_circuit.json
    rec.update(make_snap(0.5, 0.5, laps=1))
    saved_file = tmp_path / "test_circuit.json"
    assert saved_file.exists()

    info_after = rec.get_outline_payload("test_circuit")
    assert info_after["track_outline_saved"] is True
    assert len(info_after["track_outline"]) >= 4


def test_tracks_api_endpoints(client, tmp_path):
    orig_rec = telemetry_hub.track_recorder
    from src.server import TrackSplineRecorder
    telemetry_hub.track_recorder = TrackSplineRecorder(tracks_dir=tmp_path)
    try:
        res_list = client.get("/api/tracks")
        assert res_list.status_code == 200
        assert "tracks" in res_list.json()

        res_track = client.get("/api/tracks/monza")
        assert res_track.status_code == 200
        body = res_track.json()
        assert body["track_id"] == "monza"
        assert "track_outline" in body
        assert "cars" in body
    finally:
        telemetry_hub.track_recorder = orig_rec


def test_spline_leaderboard_tracker_ranking_and_lap_wrap():
    from src.server import SplineLeaderboardTracker

    tracker = SplineLeaderboardTracker()
    # Closed 100x100 square loop starting at (0, 0)
    square = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [0.0, 0.0]]

    # Tick 1: car 10 at ~0.95 (approaching S/F), player car 20 at ~0.50, car 30 at ~0.20
    cars_t1 = [
        {"car_id": 10, "is_player": False, "x": 0.0, "z": 20.0, "race_number": 46},
        {"car_id": 20, "is_player": True, "x": 100.0, "z": 100.0, "race_number": 27},
        {"car_id": 30, "is_player": False, "x": 80.0, "z": 0.0},
    ]
    res1 = tracker.enrich_cars("test_sq", square, cars_t1, player_completed_laps=2, use_spline_ranking=True)
    by_id1 = {c["car_id"]: c for c in res1}
    assert by_id1[10]["position"] == 1
    assert by_id1[10]["race_number"] == 46
    assert by_id1[20]["position"] == 2
    assert by_id1[30]["position"] == 3

    # Tick 2: car 10 wraps S/F from 0.95 -> 0.05 (completed_laps increments 2 -> 3), staying P1!
    cars_t2 = [
        {"car_id": 10, "is_player": False, "x": 20.0, "z": 0.0, "race_number": 46},
        {"car_id": 20, "is_player": True, "x": 90.0, "z": 100.0, "race_number": 27},
        {"car_id": 30, "is_player": False, "x": 100.0, "z": 20.0},
    ]
    res2 = tracker.enrich_cars("test_sq", square, cars_t2, player_completed_laps=2, use_spline_ranking=True)
    by_id2 = {c["car_id"]: c for c in res2}
    assert tracker.completed_laps[10] == 3
    assert tracker.completed_laps[20] == 2
    assert by_id2[10]["position"] == 1
    assert by_id2[20]["position"] == 2
    assert by_id2[30]["position"] == 3


def test_websocket_cars_include_position_and_race_number(client):
    with client.websocket_connect("/ws/telemetry") as websocket:
        data = websocket.receive_json()
        assert len(data["cars"]) >= 1
        for car in data["cars"]:
            assert "position" in car
            assert "race_number" in car
            assert "is_in_pit" in car


def test_spline_pitlane_spatial_and_speed_heuristic():
    from src.server import SplineLeaderboardTracker

    tracker = SplineLeaderboardTracker()
    square = [[0.0, 0.0], [500.0, 0.0], [500.0, 500.0], [0.0, 500.0], [0.0, 0.0]]

    # Sample 1 at t=10.0
    cars_t1 = [
        {"car_id": 10, "is_player": False, "is_in_pit": False, "x": 100.0, "z": 20.0},   # In pitlane band (z=20m)
        {"car_id": 11, "is_player": False, "is_in_pit": False, "x": 100.0, "z": 20.0},   # Fast car at z=20m (not pitting)
        {"car_id": 12, "is_player": False, "is_in_pit": False, "x": 100.0, "z": 2.0},    # Slow on-track car (lateral dist 2m)
        {"car_id": 13, "is_player": False, "is_in_pit": True, "pit_source": "udp", "x": 100.0, "z": 0.0},  # UDP override
    ]
    tracker.enrich_cars("test_pit", square, cars_t1, use_spline_ranking=True, flag=7, snapshot_ts=10.0)

    # Sample 2 at t=11.0 (dt=1.0s):
    # - car 10 moves 10m -> 36.0 km/h <= 54.0 and lateral dist = 20m -> is_in_pit True!
    # - car 11 moves 30m -> 108.0 km/h > 54.0 -> is_in_pit False!
    # - car 12 moves 10m -> 36.0 km/h, lateral dist 2m < 10m -> is_in_pit False!
    # - car 13 UDP is_in_pit=True stays True!
    cars_t2 = [
        {"car_id": 10, "is_player": False, "is_in_pit": False, "x": 110.0, "z": 20.0},
        {"car_id": 11, "is_player": False, "is_in_pit": False, "x": 130.0, "z": 20.0},
        {"car_id": 12, "is_player": False, "is_in_pit": False, "x": 110.0, "z": 2.0},
        {"car_id": 13, "is_player": False, "is_in_pit": True, "pit_source": "udp", "x": 115.0, "z": 0.0},
    ]
    res2 = {
        c["car_id"]: c
        for c in tracker.enrich_cars("test_pit", square, cars_t2, use_spline_ranking=True, flag=7, snapshot_ts=11.0)
    }
    assert res2[10]["is_in_pit"] is True
    assert res2[10]["pit_source"] == "spatial_heuristic"
    assert res2[11]["is_in_pit"] is False
    assert res2[12]["is_in_pit"] is False
    assert res2[13]["is_in_pit"] is True

    # Under yellow flag (flag=2), fallback heuristic must not trigger even for slow car in lateral band
    cars_t3 = [
        {"car_id": 10, "is_player": False, "is_in_pit": False, "x": 120.0, "z": 20.0},
        {"car_id": 13, "is_player": False, "is_in_pit": True, "pit_source": "udp", "x": 120.0, "z": 0.0},
    ]
    res3 = {
        c["car_id"]: c
        for c in tracker.enrich_cars("test_pit", square, cars_t3, use_spline_ranking=True, flag=2, snapshot_ts=12.0)
    }
    assert res3[10]["is_in_pit"] is False
    assert res3[13]["is_in_pit"] is True


def test_track_spline_recorder_prebundled_cache_and_25m_closure(tmp_path):
    import json
    from src.server import TrackSplineRecorder

    # 1. Pre-bundled tracks/{track_id}.json loads immediately with is_track_mapped=True
    (tmp_path / "monza.json").write_text(
        json.dumps({"track_id": "monza", "points": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 0.0]]}),
        encoding="utf-8",
    )
    rec = TrackSplineRecorder(tracks_dir=tmp_path)
    assert rec.sample_distance_m == 4.0
    payload_cached = rec.get_outline_payload("Monza")
    assert payload_cached["is_track_mapped"] is True
    assert len(payload_cached["track_outline"]) == 4

    # 2. Unmapped track samples every 4.0m and requires start/end closure within 25m on lap completion
    def make_snap(x, z, laps=0):
        return TelemetrySnapshot(
            is_live=True,
            track="new_circuit",
            track_id="new_circuit",
            completed_laps=laps,
            cars=[{"car_id": 1, "is_player": True, "x": x, "z": z}],
        )

    assert rec.get_outline_payload("new_circuit")["is_track_mapped"] is False

    # Outlap starting in pit box 100m away from S/F -> crossing S/F (laps 0->1) must NOT save bogus unclosed loop
    rec.update(make_snap(0.0, 100.0, laps=0))
    rec.update(make_snap(50.0, 100.0, laps=0))
    rec.update(make_snap(100.0, 100.0, laps=0))
    rec.update(make_snap(100.0, 0.0, laps=1))  # 141m away from (0,100) -> > 25m
    assert rec.get_outline_payload("new_circuit")["is_track_mapped"] is False
    assert not (tmp_path / "new_circuit.json").exists()

    # Valid closed lap from (100, 0) around a circuit and back within 25m -> saves & switches is_track_mapped=True
    rec.update(make_snap(200.0, 0.0, laps=1))
    rec.update(make_snap(200.0, 80.0, laps=1))
    rec.update(make_snap(150.0, 80.0, laps=1))
    rec.update(make_snap(100.0, 80.0, laps=1))
    rec.update(make_snap(105.0, 5.0, laps=2))  # ~7m from (100, 0) <= 25m!

    assert (tmp_path / "new_circuit.json").exists()
    payload_done = rec.get_outline_payload("new_circuit")
    assert payload_done["is_track_mapped"] is True
    assert payload_done["track_outline"][0] == payload_done["track_outline"][-1]


def test_overlay_default_off_toggle_and_transparent_html(client):
    from src import server

    orig_enabled = server._overlay_state["enabled"]
    orig_widgets = list(server._overlay_state["widgets"])
    orig_cb = server._overlay_controller_cb
    orig_reload_cb = server._overlay_reload_cb
    calls = []
    reloads = []
    server.set_overlay_controller(
        lambda show: calls.append(bool(show)),
        reload_cb=lambda: reloads.append(True),
    )
    try:
        res_get = client.get("/api/overlay/config")
        assert res_get.status_code == 200
        assert res_get.json()["enabled"] is False

        custom_widgets = [{"type": "dash", "x": 10, "y": 10, "w": 20, "h": 15, "opacity": 90}]
        res_on = client.post("/api/overlay/config", json={"enabled": True, "profile": "Race", "widgets": custom_widgets})
        assert res_on.status_code == 200
        assert res_on.json()["showing"] is True
        assert calls == [True]
        assert len(reloads) == 1
        assert server.get_overlay_layout_widgets() == custom_widgets

        res_off = client.post("/api/overlay/config", json={"enabled": False, "profile": "Race", "widgets": []})
        assert res_off.status_code == 200
        assert res_off.json()["showing"] is False
        assert calls == [True, False]
        assert len(reloads) == 2
        assert server.get_overlay_layout_widgets() == []

        # Test /api/overlay/toggle and /api/overlay/status
        res_tog1 = client.post("/api/overlay/toggle")
        assert res_tog1.status_code == 200
        assert res_tog1.json()["enabled"] is True
        assert res_tog1.json()["showing"] is True
        res_stat = client.get("/api/overlay/status")
        assert res_stat.status_code == 200
        assert res_stat.json()["enabled"] is True
        res_tog2 = client.post("/api/overlay/toggle", json={"enabled": False})
        assert res_tog2.status_code == 200
        assert res_tog2.json()["enabled"] is False
        assert calls == [True, False, True, False]

        live_state = server.get_overlay_live_state()
        assert "position" in live_state and "tyres_psi" in live_state and "radio_text" in live_state
        assert "throttle_input" in live_state and "cars" in live_state and "track_outline" in live_state

        res_html = client.get("/overlay")
        assert res_html.status_code == 200
        assert "<title>RaceEngAI HUD Overlay</title>" in res_html.text
        assert "background: transparent !important" in res_html.text
        assert "rgba(0, 0, 0, 0) !important" in res_html.text
        assert "color-scheme: normal !important" in res_html.text
        assert "backdrop-filter: none !important" in res_html.text
        assert "pointer-events: none !important" in res_html.text
        assert 'id="overlay-root"' in res_html.text
        assert "let overlayEnabled = false;" in res_html.text
    finally:
        server._overlay_state["enabled"] = orig_enabled
        server._overlay_state["widgets"] = orig_widgets
        server.set_overlay_controller(orig_cb, reload_cb=orig_reload_cb)


def test_qr_svg_and_lan_ip_discovery():
    from src.qr_svg import generate_qr_svg
    from src.server import get_lan_ipv4_addresses

    svg = generate_qr_svg("http://192.168.100.25:8765")
    assert svg.startswith("<svg ")
    assert 'fill="#FFFFFF"' in svg
    assert 'fill="#000000"' in svg
    assert "</svg>" in svg

    primary, fallbacks = get_lan_ipv4_addresses()
    for ip in ([primary] if primary else []) + fallbacks:
        assert not ip.startswith("127.")
        assert not ip.startswith("169.254.")


def test_phone_companion_routes_and_toggle_lifecycle(client, monkeypatch):
    import socket
    import urllib.request
    from src import server

    # 1. /phone returns 200 with all 6 tabs
    res_phone = client.get("/phone")
    assert res_phone.status_code == 200
    for tab in ("Overview", "Dash", "Race", "Map", "Standings", "Radio"):
        assert tab in res_phone.text
    assert "navigator.wakeLock" in res_phone.text
    assert "requestFullscreen" in res_phone.text

    # 2. Avoid invoking real Windows netsh/UAC during tests
    monkeypatch.setattr(server, "is_phone_firewall_allowed", lambda port=8765: False)
    monkeypatch.setattr(
        server,
        "allow_phone_firewall",
        lambda port=8765: {"status": "ok", "firewall_allowed": True, "prompted": True},
    )

    orig_enabled = server.telemetry_hub.config.phone_companion.enabled
    orig_port = server.phone_manager.port

    # Pick an ephemeral free port for clean LAN server spin-up test
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        test_port = s.getsockname()[1]

    server.phone_manager.port = test_port
    server.telemetry_hub.config.phone_companion.port = test_port
    try:
        st0 = client.get("/api/phone/status")
        assert st0.status_code == 200
        j0 = st0.json()
        assert j0["enabled"] is False
        assert j0["port"] == test_port
        assert f":{test_port}" in j0["primary_url"]
        assert "<svg " in j0["qr_svg"]
        assert "fallback_urls" in j0
        assert j0["firewall_allowed"] is False

        # Toggle ON -> secondary LAN server binds & serves phone.html on /
        st_on = client.post("/api/phone/toggle", json={"enabled": True})
        assert st_on.status_code == 200
        jon = st_on.json()
        assert jon["enabled"] is True
        assert jon["running"] is True
        assert server.phone_manager.is_running() is True

        no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with no_proxy_opener.open(f"http://127.0.0.1:{test_port}/", timeout=3) as resp:
            html_body = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "RaceEngAI — Companion" in html_body
        with no_proxy_opener.open(f"http://127.0.0.1:{test_port}/assets/vendor/fonts.css", timeout=3) as fresp:
            assert fresp.status == 200
            assert "/assets/vendor/fonts/" in fresp.read().decode("utf-8")
        with no_proxy_opener.open(f"http://127.0.0.1:{test_port}/assets/vendor/fonts/inter-400-latin.woff2", timeout=3) as wresp:
            assert wresp.status == 200
            assert len(wresp.read()) > 1000

        # Preview settings endpoint includes Show on phone toggle
        root_html = client.get("/").text
        assert 'id="toggle-show-on-phone"' in root_html
        assert "Coming Soon" not in root_html

        # Firewall allow endpoint
        fw_res = client.post("/api/phone/allow-firewall")
        assert fw_res.status_code == 200
        assert fw_res.json()["firewall_allowed"] is True

        # Toggle OFF -> cleanly shuts down secondary server
        st_off = client.post("/api/phone/toggle", json={"enabled": False})
        assert st_off.status_code == 200
        joff = st_off.json()
        assert joff["enabled"] is False
        assert joff["running"] is False
        assert server.phone_manager.is_running() is False
    finally:
        server.phone_manager.stop()
        server.phone_manager.port = orig_port
        server.telemetry_hub.config.phone_companion.port = orig_port
        server.telemetry_hub.config.phone_companion.enabled = orig_enabled


def test_frontend_offline_first_zero_cdn_and_vendor_assets(client):
    import re

    forbidden = ("cdn.", "unpkg.com", "jsdelivr.net", "fonts.googleapis.com", "fonts.gstatic.com")
    for route in ("/", "/phone"):
        html = client.get(route).text
        for bad in forbidden:
            assert bad not in html.lower(), f"Found external CDN reference {bad!r} in {route}"
        assert "/assets/vendor/fonts.css" in html
        assert "[hidden], .hidden { display: none !important; }" in html

    preview_html = client.get("/").text
    assert "/assets/vendor/tailwind.min.css" in preview_html
    assert "Offline — koneksi internet dibutuhkan untuk AI Voice Engineer" in preview_html

    tw_res = client.get("/assets/vendor/tailwind.min.css")
    assert tw_res.status_code == 200
    assert len(tw_res.text) > 5000

    fonts_res = client.get("/assets/vendor/fonts.css")
    assert fonts_res.status_code == 200
    font_urls = sorted(set(re.findall(r"url\((/assets/vendor/fonts/[^)]+)\)", fonts_res.text)))
    assert len(font_urls) >= 8
    for url in font_urls:
        r = client.get(url)
        assert r.status_code == 200
        assert len(r.content) > 1000


def test_all_25_prebundled_acc_tracks_schema_and_limits():
    import json

    tracks_dir = _CORE_DIR.parent / "tracks"
    expected_25 = [
        "monza", "spa", "silverstone", "nurburgring", "brands_hatch",
        "misano", "paul_ricard", "zolder", "zandvoort", "barcelona",
        "hungaroring", "imola", "valencia", "red_bull_ring", "mount_panorama",
        "kyalami", "laguna_seca", "suzuka", "donington", "oulton_park",
        "snetterton", "cota", "indianapolis", "watkins_glen", "nurburgring_24h",
    ]
    assert tracks_dir.exists()
    for tid in expected_25:
        fpath = tracks_dir / f"{tid}.json"
        assert fpath.exists(), f"Missing pre-bundled track {fpath}"
        assert fpath.stat().st_size <= 16384
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        assert payload["track_id"] == tid
        assert payload["name"]
        assert payload["coord_space"] == "normalized_spline"
        pts = payload["points"]
        assert 300 <= len(pts) <= 450
        assert pts[0] == pts[-1]
        assert payload["start_finish"] == pts[0]
        # Verify rounded to 2 decimals
        for p in pts[:20]:
            assert len(p) == 2
            assert round(float(p[0]), 2) == float(p[0])
            assert round(float(p[1]), 2) == float(p[1])


def test_normalized_spline_instant_render_and_silent_acc_world_upgrade(tmp_path):
    import json
    from src.server import TrackSplineRecorder, SplineLeaderboardTracker

    prebundled_pts = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [0.0, 0.0]]
    (tmp_path / "monza.json").write_text(
        json.dumps({
            "track_id": "monza",
            "name": "Autodromo Nazionale Monza",
            "coord_space": "normalized_spline",
            "points": prebundled_pts,
            "start_finish": prebundled_pts[0],
        }),
        encoding="utf-8",
    )

    rec = TrackSplineRecorder(tracks_dir=tmp_path)
    # Alias & year suffix resolution
    info_alias = rec.get_outline_payload("monza_2020")
    assert info_alias["is_track_mapped"] is True
    assert info_alias["coord_space"] == "normalized_spline"
    assert info_alias["track_name"] == "Autodromo Nazionale Monza"

    # Mock snapshots must NOT overwrite pre-bundled real track outline
    mock_snap = TelemetrySnapshot(
        is_live=True,
        is_mock=True,
        track="monza",
        track_id="monza",
        completed_laps=13,
        cars=[{"car_id": 1, "is_player": True, "x": 50.0, "z": 50.0, "normalized_pos": 0.25}],
    )
    rec.update(mock_snap)
    assert rec.get_saved_coord_space("monza") == "normalized_spline"

    # During normalized_spline mode, cars with normalized_pos render smoothly on spline & uncalibrated raw cars hide safely
    tracker = SplineLeaderboardTracker()
    cars_mapped = tracker.enrich_cars(
        track_id="monza",
        outline_points=prebundled_pts,
        cars=[
            {"car_id": 1, "is_player": True, "x": 5000.0, "z": -9000.0, "normalized_pos": 0.25},
            {"car_id": 2, "is_player": False, "x": 5100.0, "z": -9000.0, "normalized_pos": 0.50},
            {"car_id": 3, "is_player": False, "x": 5200.0, "z": -9000.0, "position": 3},
        ],
        player_completed_laps=0,
        use_spline_ranking=True,
        coord_space="normalized_spline",
    )
    by_id = {c["car_id"]: c for c in cars_mapped}
    assert by_id[1]["x"] == pytest.approx(100.0, abs=0.1)
    assert by_id[1]["z"] == pytest.approx(0.0, abs=0.1)
    assert by_id[2]["x"] == pytest.approx(100.0, abs=0.1)
    assert by_id[2]["z"] == pytest.approx(100.0, abs=0.1)
    assert by_id[3]["x"] is None and by_id[3]["z"] is None

    # Live non-mock ACC driving silently records native (X, Z) loop and upgrades file to acc_world on lap completion
    def make_live_snap(x, z, laps, norm):
        return TelemetrySnapshot(
            is_live=True,
            is_mock=False,
            track="monza",
            track_id="monza",
            completed_laps=laps,
            normalized_car_position=norm,
            cars=[{"car_id": 1, "is_player": True, "x": x, "z": z, "normalized_pos": norm}],
        )

    rec.reset_recording()
    acc_loop = [
        (500.0, 200.0, 0.00),
        (560.0, 200.0, 0.12),
        (620.0, 200.0, 0.25),
        (620.0, 260.0, 0.37),
        (620.0, 320.0, 0.50),
        (560.0, 320.0, 0.62),
        (500.0, 320.0, 0.75),
        (500.0, 260.0, 0.87),
    ]
    for wx, wz, np_v in acc_loop:
        rec.update(make_live_snap(wx, wz, laps=0, norm=np_v))
    assert rec.get_saved_coord_space("monza") == "normalized_spline"

    # Cross S/F within 25m -> silent background upgrade!
    rec.update(make_live_snap(503.0, 204.0, laps=1, norm=0.01))
    upgraded_info = rec.get_outline_payload("monza")
    assert upgraded_info["coord_space"] == "acc_world"
    assert upgraded_info["track_name"] == "Autodromo Nazionale Monza"
    assert upgraded_info["is_track_mapped"] is True
    saved_disk = json.loads((tmp_path / "monza.json").read_text(encoding="utf-8"))
    assert saved_disk["coord_space"] == "acc_world"
    assert saved_disk["points"][0] == saved_disk["points"][-1]
    assert saved_disk["points"][0][0] >= 490.0


def test_session_history_api_endpoints_and_ui_wiring(client, tmp_path):
    from src import server
    from src.session_recorder import SessionRecorder
    from src.telemetry import TelemetrySnapshot

    orig_recorder = server.telemetry_hub.session_recorder
    rec = SessionRecorder(output_dir=tmp_path)
    server.telemetry_hub.session_recorder = rec
    try:
        # 1. Empty directory returns available=False & empty list
        res_empty = client.get("/api/sessions/latest")
        assert res_empty.status_code == 200
        assert res_empty.json()["available"] is False

        # 2. Save a completed session into isolated tmp_path (Lap 1 is outlap from pits)
        rec.start_session("spa_qual_test", "Spa", "Porsche 992 GT3 R", "QUALIFYING", start_position=6)
        rec.record_lap(1, "2:21.100", 141.1, s1=42.5, s2=63.0, s3=35.6, is_pit_lap=True)
        rec.record_lap(2, "2:18.500", 138.5, s1=41.2, s2=62.1, s3=35.2)
        rec.record_lap(3, "2:17.200", 137.2, s1=40.8, s2=61.4, s3=35.0)
        rec.check_and_auto_save(TelemetrySnapshot(
            speed_kmh=264.0, fuel_liters=32.0, fuel_per_lap=3.5,
            completed_laps=3, total_laps=3, flag=5, position=2,
            track="Spa", track_id="spa", track_length_m=7004.0, car_model="Porsche 992 GT3 R",
        ))

        res_list = client.get("/api/sessions")
        assert res_list.status_code == 200
        items = res_list.json()["sessions"]
        assert len(items) == 1
        fname = items[0]["filename"]
        assert items[0]["track"] == "SPA"
        assert items[0]["bestLap"] == "2:17.200"

        res_latest = client.get("/api/sessions/latest")
        assert res_latest.status_code == 200
        jlatest = res_latest.json()
        assert jlatest["available"] is True
        assert jlatest["filename"] == fname
        assert jlatest["session_data"]["kpis"]["avgLapPace"] == "2:17.850"
        assert len(jlatest["session_data"]["slowestLap"]["insights"]) == 3

        res_file = client.get(f"/api/sessions/{fname}")
        assert res_file.status_code == 200
        assert res_file.json()["session_data"]["session"]["filename"] == fname

        # Path traversal & missing file guards
        assert client.get("/api/sessions/..secret.json").status_code == 400
        assert client.get("/api/sessions/nonexistent_session.json").status_code == 404

        # Verify preview.html wires Dashboard history + Analysis dynamic loaders
        root_html = client.get("/").text
        for marker in (
            "renderDashboardHistory",
            "loadSessionHistory",
            "renderLaptimeChart",
            "renderTelemetryChart",
            "sanitizeLapTime",
            'id="current-lap-hud"',
            'id="last-lap-hud"',
            'id="best-lap-hud"',
            'id="session-history-select"',
        ):
            assert marker in root_html
    finally:
        server.telemetry_hub.session_recorder = orig_recorder


def test_firewall_rule_accepts_raceengai_and_legacy_pitvoice_rule(monkeypatch):
    from types import SimpleNamespace
    from src import server

    assert server.FIREWALL_RULE_NAME == "RaceEngAI Phone Companion"
    assert server.LEGACY_FIREWALL_RULE_NAME == "PitVoice Phone Companion"

    if server.os.name != "nt":
        return

    seen_args = []

    def _fake_run(cmd, **kw):
        seen_args.append(cmd[-1])
        if cmd[-1] == "name=PitVoice Phone Companion":
            return SimpleNamespace(returncode=0, stdout="LocalPort: 8765")
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(server.subprocess, "run", _fake_run)
    assert server.is_phone_firewall_allowed(8765) is True
    assert "name=RaceEngAI Phone Companion" in seen_args
    assert "name=PitVoice Phone Companion" in seen_args
