"""
Standalone Track Dataset Builder for all 25 Official Assetto Corsa Competizione Circuits.

Sources:
  1. bacinger/f1-circuits (MIT GeoJSON): 15 GP / endurance circuits
  2. OpenStreetMap Overpass API + OSM v0.6 Map API: 10 GT circuits

Outputs standardized lightweight files to `<repo>/tracks/{track_id}.json`:
  {
    "track_id": "monza",
    "name": "Autodromo Nazionale Monza",
    "coord_space": "normalized_spline",
    "points": [[x1, z1], ...],
    "start_finish": [x0, z0]
  }
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Tuple
import urllib.request
import xml.etree.ElementTree as ET


F1_CIRCUITS_URL = (
    "https://raw.githubusercontent.com/bacinger/f1-circuits/master/f1-circuits.geojson"
)
OVERPASS_ENDPOINTS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
USER_AGENT = "RaceEngAI-TrackBuilder/1.0"

# Canonical 25 official ACC circuits
F1_CIRCUIT_SPECS: Dict[str, dict] = {
    "monza": {
        "fid": "it-1922",
        "name": "Autodromo Nazionale Monza",
        "target_pts": 360,
        "reverse": False,
    },
    "spa": {
        "fid": "be-1925",
        "name": "Circuit de Spa-Francorchamps",
        "target_pts": 400,
        "reverse": False,
    },
    "silverstone": {
        "fid": "gb-1948",
        "name": "Silverstone Circuit",
        "target_pts": 360,
        "reverse": False,
    },
    "nurburgring": {
        "fid": "de-1927",
        "name": "Nurburgring GP",
        "target_pts": 360,
        "reverse": False,
    },
    "paul_ricard": {
        # Note: fr-1969 in f1-circuits is ordered CCW; reverse so it matches ACC CW direction.
        "fid": "fr-1969",
        "name": "Circuit Paul Ricard",
        "target_pts": 380,
        "reverse": True,
    },
    "zandvoort": {
        "fid": "nl-1948",
        "name": "Circuit Zandvoort",
        "target_pts": 340,
        "reverse": False,
    },
    "barcelona": {
        "fid": "es-1991",
        "name": "Circuit de Barcelona-Catalunya",
        "target_pts": 360,
        "reverse": False,
    },
    "hungaroring": {
        "fid": "hu-1986",
        "name": "Hungaroring",
        "target_pts": 340,
        "reverse": False,
    },
    "imola": {
        "fid": "it-1953",
        "name": "Autodromo Enzo e Dino Ferrari",
        "target_pts": 350,
        "reverse": False,
    },
    "red_bull_ring": {
        "fid": "at-1969",
        "name": "Red Bull Ring",
        "target_pts": 330,
        "reverse": False,
    },
    "kyalami": {
        "fid": "za-1961",
        "name": "Kyalami Grand Prix Circuit",
        "target_pts": 340,
        "reverse": False,
    },
    "suzuka": {
        "fid": "jp-1962",
        "name": "Suzuka International Racing Course",
        "target_pts": 380,
        "reverse": False,
    },
    "cota": {
        "fid": "us-2012",
        "name": "Circuit of the Americas",
        "target_pts": 380,
        "reverse": False,
    },
    "indianapolis": {
        "fid": "us-1909",
        "name": "Indianapolis Motor Speedway",
        "target_pts": 340,
        "reverse": False,
    },
    "watkins_glen": {
        "fid": "us-1956",
        "name": "Watkins Glen International",
        "target_pts": 350,
        "reverse": False,
    },
}

OSM_CIRCUIT_SPECS: Dict[str, dict] = {
    "brands_hatch": {
        "name": "Brands Hatch Circuit",
        "bbox": (51.348, 0.250, 51.366, 0.275),
        "target_len_m": 3916.0,
        "target_pts": 340,
        "start_names": ["Brabham"],
        "alt_name": None,
        "expected_dir": "CW",
    },
    "misano": {
        "name": "Misano World Circuit Marco Simoncelli",
        "bbox": (43.954, 12.676, 43.970, 12.696),
        "target_len_m": 4226.0,
        "target_pts": 350,
        "start_names": ["Traguardo", "Partenza", "Rettilineo"],
        "alt_name": None,
        "expected_dir": "CW",
    },
    "zolder": {
        "name": "Circuit Zolder",
        "bbox": (50.982, 5.248, 50.998, 5.271),
        "target_len_m": 4011.0,
        "target_pts": 340,
        "start_names": ["Start", "Grid"],
        "alt_name": None,
        "expected_dir": "CW",
    },
    "valencia": {
        "name": "Circuit Ricardo Tormo Valencia",
        "bbox": (39.478, -0.640, 39.493, -0.618),
        "target_len_m": 4005.0,
        "target_pts": 340,
        "start_names": ["Recta"],
        "alt_name": None,
        "expected_dir": "CCW",
    },
    "mount_panorama": {
        "name": "Mount Panorama Circuit",
        "bbox": (-33.462, 149.546, -33.437, 149.567),
        "target_len_m": 6213.0,
        "target_pts": 380,
        "start_names": ["Pit Straight"],
        "alt_name": "Mount Panorama Scenic Road",
        "expected_dir": "CCW",
        "use_osm_map_api": True,
    },
    "laguna_seca": {
        "name": "WeatherTech Raceway Laguna Seca",
        "bbox": (36.578, -121.762, 36.592, -121.744),
        "target_len_m": 3602.0,
        "target_pts": 330,
        "start_names": ["Andretti"],
        "alt_name": None,
        "expected_dir": "CCW",
    },
    "donington": {
        "name": "Donington Park",
        "bbox": (52.824, -1.386, 52.838, -1.362),
        "target_len_m": 4020.0,
        "target_pts": 340,
        "start_names": ["Wheatcroft", "Start"],
        "alt_name": None,
        "expected_dir": "CW",
    },
    "oulton_park": {
        "name": "Oulton Park",
        "bbox": (53.168, -2.624, 53.187, -2.604),
        "target_len_m": 4307.0,
        "target_pts": 350,
        "start_names": ["Start", "Grid", "Old Hall"],
        "alt_name": None,
        "expected_dir": "CW",
    },
    "snetterton": {
        "name": "Snetterton Circuit",
        "bbox": (52.456, 0.935, 52.473, 0.960),
        "target_len_m": 4779.0,
        "target_pts": 360,
        "start_names": ["Senna Straight"],
        "alt_name": None,
        "expected_dir": "CW",
    },
    "nurburgring_24h": {
        "name": "Nurburgring 24h",
        "bbox": (50.320, 6.915, 50.382, 7.015),
        "target_len_m": 25378.0,
        "target_pts": 440,
        "start_names": ["Zielgerade", "Sprintstrecke"],
        "alt_name": None,
        "expected_dir": "CW",
    },
}


def _http_get_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _query_overpass(query: str, timeout: int = 40) -> dict:
    last_exc: Optional[Exception] = None
    for ep in OVERPASS_ENDPOINTS:
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    ep,
                    data=query.encode("utf-8"),
                    headers={"User-Agent": USER_AGENT},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_exc = exc
                time.sleep(1.0 + attempt)
    raise RuntimeError(f"All Overpass endpoints failed: {last_exc}")


def _fetch_osm_map_ways(bbox: Tuple[float, float, float, float]) -> List[dict]:
    s, w, n, e = bbox
    url = f"https://api.openstreetmap.org/api/0.6/map?bbox={w},{s},{e},{n}"
    xml_bytes = _http_get_bytes(url, timeout=35)
    root = ET.fromstring(xml_bytes)
    nodes = {
        int(el.attrib["id"]): {
            "lat": float(el.attrib["lat"]),
            "lon": float(el.attrib["lon"]),
        }
        for el in root.findall("node")
    }
    ways: List[dict] = []
    for way in root.findall("way"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in way.findall("tag")}
        if "highway" not in tags:
            continue
        nds = [int(nd.attrib["ref"]) for nd in way.findall("nd")]
        geom = [nodes[nid] for nid in nds if nid in nodes]
        if len(geom) >= 2:
            ways.append(
                {
                    "type": "way",
                    "id": int(way.attrib["id"]),
                    "nodes": nds,
                    "geometry": geom,
                    "tags": tags,
                }
            )
    return ways


def _seg_len_m(geom: List[dict]) -> float:
    if len(geom) < 2:
        return 0.0
    lat0 = geom[0]["lat"]
    cos_lat = math.cos(math.radians(lat0))
    total = 0.0
    for i in range(1, len(geom)):
        dx = (geom[i]["lon"] - geom[i - 1]["lon"]) * cos_lat * 111320.0
        dy = (geom[i]["lat"] - geom[i - 1]["lat"]) * 111320.0
        total += math.hypot(dx, dy)
    return total


def _is_pitlane_way(el: dict) -> bool:
    tags = el.get("tags", {})
    if tags.get("raceway") == "pitlane":
        return True
    nm = (tags.get("name") or "").lower()
    return bool(re.search(r"\b(pit\s*lane|pitlane|boxengasse)\b", nm))


def _should_exclude_way(el: dict, use_alt_name: Optional[str] = None) -> bool:
    tags = el.get("tags", {})
    if use_alt_name:
        return tags.get("alt_name") != use_alt_name
    if tags.get("sport") == "karting" or tags.get("raceway") in ("pitlane", "karting"):
        return True
    nm = (tags.get("name") or "").lower()
    if re.search(
        r"\b(pit\s*lane|pitlane|boxengasse|go\s*kart|karting|kart|rally\s*stage|long\s*lap|penalty)\b",
        nm,
    ):
        return True
    return False


def _tarjan_sccs(nodes: List[int], adj: Dict[int, list]) -> List[List[int]]:
    sys.setrecursionlimit(max(sys.getrecursionlimit(), len(nodes) + 500))
    idx_counter = 0
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    stack: List[int] = []
    on_stack = set()
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal idx_counter
        indices[v] = lowlink[v] = idx_counter
        idx_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w, *_ in adj.get(v, []):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            sccs.append(scc)

    for v in nodes:
        if v not in indices:
            strongconnect(v)
    return sccs


def _extract_osm_loop(
    sub_ways: List[dict],
    target_len_m: float,
    start_names: Optional[List[str]] = None,
    alt_name: Optional[str] = None,
) -> List[Tuple[float, float]]:
    pit_midpoints = []
    for el in sub_ways:
        if _is_pitlane_way(el) and el.get("geometry"):
            g = el["geometry"]
            mid = g[len(g) // 2]
            pit_midpoints.append((mid["lon"], mid["lat"]))

    kept = [
        el
        for el in sub_ways
        if not _should_exclude_way(el, alt_name) and len(el.get("nodes", [])) >= 2
    ]
    ref_cnt: Dict[int, int] = defaultdict(int)
    for el in kept:
        for nid in set(el["nodes"]):
            ref_cnt[nid] += 1

    edges = []
    for el in kept:
        nds = el["nodes"]
        geom = el["geometry"]
        tags = el.get("tags", {})
        is_oneway = (tags.get("oneway") == "yes") or (
            tags.get("highway") == "raceway" and tags.get("oneway") != "no"
        )
        cuts = [0] + [i for i in range(1, len(nds) - 1) if ref_cnt[nds[i]] > 1] + [len(nds) - 1]
        for a, b in zip(cuts, cuts[1:]):
            if b <= a or nds[a] == nds[b]:
                continue
            sg = geom[a : b + 1]
            wl = _seg_len_m(sg)
            nm = tags.get("name", "")
            edges.append((nds[a], nds[b], wl, sg, nm))
            if not is_oneway:
                edges.append((nds[b], nds[a], wl, list(reversed(sg)), nm))

    adj: Dict[int, list] = defaultdict(list)
    for eid, (u, v, wl, _sg, nm) in enumerate(edges):
        adj[u].append((v, wl, eid, nm))

    all_nodes = sorted(set(adj.keys()) | {v for vs in adj.values() for v, *_ in vs})
    sccs = _tarjan_sccs(all_nodes, adj)

    best_overall = None
    for scc in sccs:
        if len(scc) < 3:
            continue
        scc_set = set(scc)
        s_adj: Dict[int, list] = defaultdict(list)
        s_in: Dict[int, int] = defaultdict(int)
        total_scc_len = 0.0
        s_edges = []
        for u in scc:
            for v, wl, eid, nm in adj[u]:
                if v in scc_set:
                    s_adj[u].append((v, wl, eid, nm))
                    s_in[v] += 1
                    total_scc_len += wl
                    s_edges.append(eid)
        if total_scc_len < target_len_m * 0.5 or not s_edges:
            continue

        anchor_eid = max(s_edges, key=lambda i: edges[i][2])
        sn = edges[anchor_eid][0]
        chains: Dict[int, list] = defaultdict(list)
        for u in scc:
            if len(s_adj[u]) == 1 and s_in[u] == 1 and u != sn:
                continue
            for v, wl, eid, _nm in s_adj[u]:
                tot_w = wl
                eids = [eid]
                cur = v
                seen_c = {u, cur}
                while cur != sn and len(s_adj[cur]) == 1 and s_in[cur] == 1:
                    nv, nwl, neid, _ = s_adj[cur][0]
                    if nv in seen_c and nv != sn:
                        break
                    tot_w += nwl
                    eids.append(neid)
                    cur = nv
                    if cur == sn:
                        break
                    seen_c.add(cur)
                chains[u].append((cur, tot_w, eids))

        seen_cycles = []

        def dfs(u: int, plen: float, vn: set, ce: List[int]) -> None:
            if len(seen_cycles) > 150:
                return
            for v, wl, eids in chains.get(u, []):
                if v == sn:
                    seen_cycles.append((plen + wl, ce + eids))
                elif v not in vn:
                    vn.add(v)
                    dfs(v, plen + wl, vn, ce + eids)
                    vn.remove(v)

        dfs(sn, 0.0, {sn}, [])
        for clen, ceids in seen_cycles:
            cand = (abs(clen - target_len_m), clen, ceids)
            if best_overall is None or cand[0] < best_overall[0]:
                best_overall = cand

    if best_overall is None:
        raise RuntimeError("Failed to find closed raceway cycle")

    _, _tot_len, chosen_eids = best_overall
    raw_coords: List[Tuple[float, float]] = []
    edge_start_indices: List[Tuple[int, str]] = []
    for eid in chosen_eids:
        g = edges[eid][3]
        nm = edges[eid][4] or ""
        if not raw_coords:
            edge_start_indices.append((0, nm))
            raw_coords.extend((pt["lon"], pt["lat"]) for pt in g)
        else:
            edge_start_indices.append((len(raw_coords) - 1, nm))
            raw_coords.extend((pt["lon"], pt["lat"]) for pt in g[1:])

    if len(raw_coords) > 2 and raw_coords[0] == raw_coords[-1]:
        open_coords = raw_coords[:-1]
    else:
        open_coords = list(raw_coords)

    # Rotate Start/Finish to named main straight or closest vertex to pitlane midpoint
    start_idx: Optional[int] = None
    if start_names:
        for idx_pt, nm in edge_start_indices:
            if any(sn_kw.lower() in nm.lower() for sn_kw in start_names):
                start_idx = idx_pt
                break
    if start_idx is None and pit_midpoints:
        pm_lon, pm_lat = pit_midpoints[0]
        cos_lat = math.cos(math.radians(pm_lat))
        start_idx = min(
            range(len(open_coords)),
            key=lambda i: math.hypot(
                (open_coords[i][0] - pm_lon) * cos_lat * 111320.0,
                (open_coords[i][1] - pm_lat) * 111320.0,
            ),
        )

    if start_idx:
        open_coords = open_coords[start_idx:] + open_coords[:start_idx]

    open_coords.append(open_coords[0])
    return open_coords


def _project_and_resample(
    lonlat_pts: List[Tuple[float, float]],
    target_pts: int,
    reverse: bool = False,
) -> List[List[float]]:
    coords = list(lonlat_pts)
    if reverse:
        coords.reverse()
    if len(coords) < 4:
        raise ValueError("Insufficient track vertices")

    lon0 = sum(c[0] for c in coords) / len(coords)
    lat0 = sum(c[1] for c in coords) / len(coords)
    cos_lat = math.cos(math.radians(lat0))
    meters = [
        ((c[0] - lon0) * cos_lat * 111320.0, -(c[1] - lat0) * 111320.0)
        for c in coords
    ]
    if math.hypot(meters[0][0] - meters[-1][0], meters[0][1] - meters[-1][1]) > 1.0:
        meters.append(meters[0])

    cum = [0.0]
    for i in range(1, len(meters)):
        cum.append(cum[-1] + math.hypot(meters[i][0] - meters[i - 1][0], meters[i][1] - meters[i - 1][1]))
    total_len = cum[-1]
    if total_len <= 10.0:
        raise ValueError("Degenerate track geometry")

    n_seg = max(299, int(target_pts) - 1)
    sampled: List[List[float]] = []
    seg_idx = 0
    for k in range(n_seg):
        target_d = (k / n_seg) * total_len
        while seg_idx + 1 < len(cum) and cum[seg_idx + 1] < target_d:
            seg_idx += 1
        d0 = cum[seg_idx]
        d1 = cum[min(seg_idx + 1, len(cum) - 1)]
        p0 = meters[seg_idx]
        p1 = meters[min(seg_idx + 1, len(meters) - 1)]
        t = (target_d - d0) / max(1e-9, d1 - d0)
        x = p0[0] + t * (p1[0] - p0[0])
        z = p0[1] + t * (p1[1] - p0[1])
        sampled.append([x, z])

    # Center bounding box smoothly at (0, 0) while preserving relative orientation & direction
    cx = (min(p[0] for p in sampled) + max(p[0] for p in sampled)) / 2.0
    cz = (min(p[1] for p in sampled) + max(p[1] for p in sampled)) / 2.0
    rounded = [[round(p[0] - cx, 2), round(p[1] - cz, 2)] for p in sampled]
    rounded.append(list(rounded[0]))
    return rounded


def _polygon_direction(points: List[List[float]]) -> str:
    area = 0.0
    for i in range(len(points) - 1):
        area += points[i][0] * points[i + 1][1] - points[i + 1][0] * points[i][1]
    return "CW" if area > 0 else "CCW"


def build_all_tracks(output_dir: Path) -> Dict[str, dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    built: Dict[str, dict] = {}

    # 1. Source 1: bacinger/f1-circuits GeoJSON (15 circuits)
    print("Fetching f1-circuits GeoJSON...")
    f1_geojson = json.loads(_http_get_bytes(F1_CIRCUITS_URL, timeout=30).decode("utf-8"))
    f1_by_id = {
        feat.get("properties", {}).get("id"): feat
        for feat in f1_geojson.get("features", [])
    }

    for tid, spec in F1_CIRCUIT_SPECS.items():
        feat = f1_by_id.get(spec["fid"])
        if not feat:
            raise RuntimeError(f"Missing f1-circuits feature {spec['fid']} for {tid}")
        raw_coords = [(float(c[0]), float(c[1])) for c in feat["geometry"]["coordinates"]]
        pts = _project_and_resample(raw_coords, spec["target_pts"], reverse=bool(spec.get("reverse")))
        payload = {
            "track_id": tid,
            "name": spec["name"],
            "coord_space": "normalized_spline",
            "points": pts,
            "start_finish": list(pts[0]),
        }
        out_path = output_dir / f"{tid}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        built[tid] = payload
        print(
            f"  [F1]  {tid:16s} -> pts={len(pts):3d} size={out_path.stat().st_size:5d}B dir={_polygon_direction(pts)}"
        )

    # 2. Source 2: OpenStreetMap Overpass API batch + OSM v0.6 Map API (10 GT circuits)
    overpass_specs = {
        k: v for k, v in OSM_CIRCUIT_SPECS.items() if not v.get("use_osm_map_api")
    }
    print("Fetching 9 GT circuits via Overpass API batch query...")
    parts = [
        f'way["highway"="raceway"]({s},{w},{n},{e});'
        for spec in overpass_specs.values()
        for (s, w, n, e) in [spec["bbox"]]
    ]
    overpass_data = _query_overpass("[out:json][timeout:45];(\n" + "\n".join(parts) + "\n);out geom;")
    overpass_ways = [el for el in overpass_data.get("elements", []) if el.get("type") == "way"]

    for tid, spec in OSM_CIRCUIT_SPECS.items():
        s, w, n, e = spec["bbox"]
        if spec.get("use_osm_map_api"):
            print(f"Fetching {tid} via OSM Map API...")
            sub_ways = _fetch_osm_map_ways(spec["bbox"])
        else:
            sub_ways = [
                el
                for el in overpass_ways
                if el.get("geometry")
                and any(s <= pt["lat"] <= n and w <= pt["lon"] <= e for pt in el["geometry"])
            ]

        raw_loop = _extract_osm_loop(
            sub_ways,
            target_len_m=spec["target_len_m"],
            start_names=spec.get("start_names"),
            alt_name=spec.get("alt_name"),
        )
        pts = _project_and_resample(raw_loop, spec["target_pts"], reverse=False)
        # Ensure travel direction matches real racing direction if OSM way lacked oneway
        if spec.get("expected_dir") and _polygon_direction(pts) != spec["expected_dir"]:
            pts = _project_and_resample(raw_loop, spec["target_pts"], reverse=True)

        payload = {
            "track_id": tid,
            "name": spec["name"],
            "coord_space": "normalized_spline",
            "points": pts,
            "start_finish": list(pts[0]),
        }
        out_path = output_dir / f"{tid}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        built[tid] = payload
        print(
            f"  [OSM] {tid:16s} -> pts={len(pts):3d} size={out_path.stat().st_size:5d}B dir={_polygon_direction(pts)}"
        )

    return built


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent.parent
    tracks_dir = repo_root / "tracks"
    built = build_all_tracks(tracks_dir)
    print(f"\nBuilt {len(built)}/25 ACC circuits in {tracks_dir}")
    assert len(built) == 25, f"Expected 25 tracks, built {len(built)}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
