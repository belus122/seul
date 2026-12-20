"""Validate the building database and the exported tiles.

Run: python -I scripts/validate_buildings.py [--site station]

  Data QA      missing values, impossible heights, invalid or out-of-district footprints, duplicates
  Spatial QA   footprint against the road model (carriageway, sidewalk, elevated decks: a building under a deck is
               a conflict only if it reaches the deck), building against building, steep sites
  Geometry QA  every GLB: finite positions, unit normals, valid indices, no degenerate triangles, feature ids,
               extents inside the tile, building tops and bases against the database
  Visual QA    automated proxies only: share of one facade style per tile, storey-height outliers

Every finding gets an id and a position in the qa_issues table; collision_status of each building and the
per-tile counts are updated. Report: output/buildings/reports/validation.json. Exit code 1 if an ERROR remains.
"""
import argparse
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbg import db, roads, sources  # noqa: E402
from sbg.config import B, OUT, TILE, add_district_argument  # noqa: E402
from stg.config import E0, N0  # noqa: E402

ROAD_ERROR_M2, ROAD_ERROR_DEPTH = 4.0, 1.5      # deeper than this into a modelled carriageway is an error
SIDEWALK_WARN_M2 = 3.0
OVERLAP_M2, OVERLAP_SHARE = 4.0, 0.08


def read_glb(path):
    """(json document, binary chunk) of a GLB file."""
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or total != len(data):
        raise ValueError("not a complete GLB")
    n, _ = struct.unpack_from("<I4s", data, 12)
    doc = json.loads(data[20:20 + n])
    m, _ = struct.unpack_from("<I4s", data, 20 + n)
    return doc, memoryview(data)[28 + n:28 + n + m]


_TYPES = {5120: np.int8, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def accessor(doc, binary, index):
    a = doc["accessors"][index]
    v = doc["bufferViews"][a["bufferView"]]
    dt, k = np.dtype(_TYPES[a["componentType"]]), _COUNT[a["type"]]
    stride = v.get("byteStride", dt.itemsize * k)
    raw = np.frombuffer(binary, np.uint8, v["byteLength"], v["byteOffset"])
    rows = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * k), (stride, 1))
    return np.ascontiguousarray(rows).view(dt).reshape(a["count"], k)


def check_glb(path, tile_bounds, expect):
    """Problems of one tile file. expect: {feature index: (base, top)} from the database (None for far tiles)."""
    problems = []
    doc, binary = read_glb(path)
    node = doc["nodes"][0]
    off = np.array(node["translation"])
    features = node["extras"].get("features")
    tops, bases = defaultdict(lambda: -1e9), defaultdict(lambda: 1e9)
    tri_total = 0
    for prim in doc["meshes"][0]["primitives"]:
        p = accessor(doc, binary, prim["attributes"]["POSITION"]).astype(np.float64)
        n = accessor(doc, binary, prim["attributes"]["NORMAL"]).astype(np.float64) / 127.0
        idx = accessor(doc, binary, prim["indices"]).ravel().astype(np.int64)
        fid = accessor(doc, binary, prim["attributes"]["_FEATURE_ID"]).ravel()
        mat = doc["materials"][prim["material"]]["name"]
        if not np.isfinite(p).all():
            problems.append(("ERROR", f"{mat}: non-finite positions"))
            continue
        if idx.max() >= len(p):
            problems.append(("ERROR", f"{mat}: index out of range"))
            continue
        ln = np.linalg.norm(n, axis=1)
        if (np.abs(ln - 1) > 0.03).any():
            problems.append(("ERROR", f"{mat}: {(np.abs(ln - 1) > 0.03).sum()} normals not unit length"))
        t = idx.reshape(-1, 3)
        tri_total += len(t)
        fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        area = np.linalg.norm(fn, axis=1) / 2
        if (area < 1e-7).any():
            problems.append(("WARN", f"{mat}: {(area < 1e-7).sum()} degenerate triangles"))
        ok = area > 1e-7
        flipped = (np.einsum("ij,ij->i", fn[ok], n[t[ok, 0]]) < 0).sum()
        if flipped:
            problems.append(("ERROR", f"{mat}: {flipped} triangles wound against their normal"))
        if "TEXCOORD_0" in prim["attributes"]:
            uv = accessor(doc, binary, prim["attributes"]["TEXCOORD_0"])
            if not np.isfinite(uv).all():
                problems.append(("ERROR", f"{mat}: non-finite UVs"))
        world = p + off
        x, z = world[:, 0] + E0, N0 - world[:, 2]
        e0, n0, e1, n1 = tile_bounds
        out = (x < e0 - 150) | (x > e1 + 150) | (z < n0 - 150) | (z > n1 + 150)
        if out.any():
            problems.append(("ERROR", f"{mat}: {out.sum()} vertices more than 150 m outside the tile"))
        if features is not None:
            if fid.max() >= len(features):
                problems.append(("ERROR", f"{mat}: feature id beyond the building list"))
            else:
                np.maximum.at(tops_arr := np.full(len(features), -1e9), fid, world[:, 1])
                np.minimum.at(base_arr := np.full(len(features), 1e9), fid, world[:, 1])
                for k in np.flatnonzero(tops_arr > -1e8):
                    tops[k] = max(tops[k], tops_arr[k])
                    bases[k] = min(bases[k], base_arr[k])
    if expect is not None and features is not None:
        missing = [features[k] for k in range(len(features)) if k not in tops]
        if missing:
            problems.append(("ERROR", f"{len(missing)} buildings have no geometry, e.g. {missing[:3]}"))
        low = [features[k] for k, (base, top) in expect.items() if k in tops and tops[k] < top - 0.05]
        high = [features[k] for k, (base, top) in expect.items() if k in tops and tops[k] > top + 12.0]
        floating = [features[k] for k, (base, top) in expect.items() if k in bases and bases[k] > base + 0.05]
        if low:
            problems.append(("ERROR", f"{len(low)} buildings lower than their database height, e.g. {low[:3]}"))
        if high:
            problems.append(("WARN", f"{len(high)} buildings rise more than 12 m above their database height, e.g. {high[:3]}"))
        if floating:
            problems.append(("ERROR", f"{len(floating)} buildings do not reach the lowest ground under them, e.g. {floating[:3]}"))
    return problems, tri_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    add_district_argument(ap)
    args = ap.parse_args()
    con = db.connect()
    builds = db.buildings(con)
    if args.site:
        x0, y0, x1, y1 = B["sites"][args.site]["bounds"]
        builds = [b for b in builds if x0 <= b["x"] < x1 and y0 <= b["y"] < y1]
    district = sources.district_polygon()
    shapely.prepare(district)
    issues = []                                    # (id, building, tile, kind, severity, x, y, detail)

    def issue(kind, severity, b, detail, key=""):
        issues.append((f"{kind.upper()}-{b['building_id']}{key}", b["building_id"], b["tile_id"], kind, severity, b["x"], b["y"], detail))

    # ------------------------------------------------------------------ data QA
    for b in builds:
        poly = b["poly"]
        if not poly.is_valid or poly.area < 10:
            issue("bad_footprint", "ERROR", b, f"valid={poly.is_valid} area={poly.area:.1f}")
        if not district.contains(poly.representative_point()):
            if b["source_id"].split("-")[0] in (B["osm"].get("include") or ()):     # a border landmark taken in on purpose (config osm.include; split pieces '-k')
                issue("outside_district", "INFO", b, "border landmark listed in osm.include: stands outside the district outline")
            else:
                issue("outside_district", "ERROR", b, "inside point lies outside the district outline")
        f, h = b["above_ground_floors"], b["building_height"]
        if not f or not h or b["ground_elevation"] is None:
            issue("missing_value", "ERROR", b, f"floors={f} height={h} ground={b['ground_elevation']}")
            continue
        per = h / f
        if per < 2.2 or per > 9.0:
            issue("storey_height", "WARN" if b["height_source"] == "register" else "INFO", b,
                  f"{h} m over {f} floors = {per:.1f} m per storey (sources: {b['height_source']}, {b['floors_source']})")
        if h > 300 and not (b["landmark"] and b["height_source"] == "register"):     # a registered supertall is not a slip
            issue("height_range", "ERROR", b, f"height {h} m")
        if b["ground_max"] - b["ground_min"] > 8.0:
            issue("steep_site", "INFO", b, f"ground varies {b['ground_max'] - b['ground_min']:.1f} m under the footprint")

    # ------------------------------------------------------------------ spatial QA: buildings against buildings
    polys = np.array([b["poly"] for b in builds], dtype=object)
    tree = shapely.STRtree(polys)
    a, c = tree.query(polys, predicate="intersects")
    overlapping = set()
    for i, j in zip(a, c):
        if i >= j:
            continue
        inter = polys[i].intersection(polys[j]).area
        small = min(polys[i].area, polys[j].area)
        if inter > OVERLAP_M2 and inter > OVERLAP_SHARE * small:
            sev = "ERROR" if inter > 0.5 * small else "WARN"
            issue("building_overlap", sev, builds[i], f"overlaps {builds[j]['building_id']} by {inter:.1f} m2", f"-{builds[j]['building_id']}")
            overlapping |= {i, j}

    # ------------------------------------------------------------------ spatial QA: water
    # the mapped river and lake outlines the terrain uses (islands are holes in them). A footprint in the water
    # is a floating or pier structure or a mapping error; it cannot be told which, so it is a warning.
    from stg import vector
    region = shapely.box(*district.bounds).buffer(200.0)
    water = [w for w in vector.water_polygons(400.0) if w[0].intersects(region)]
    in_water = {}
    if water and len(polys):
        wa, wc = shapely.STRtree([w[0] for w in water]).query(polys, predicate="intersects")
        for i, j in zip(wa, wc):
            inter = polys[i].intersection(water[j][0]).area
            if inter > 2.0:
                share = inter / polys[i].area
                detail = f"{inter:.1f} m2 of the footprint ({share:.0%}) lies in {water[j][1] or 'unnamed water'} ({water[j][2]})"
                issue("in_water" if share > 0.5 else "water_overlap", "WARN", builds[i], detail, f"-{water[j][2].replace('/', '')}")
                in_water[int(i)] = detail

    # ------------------------------------------------------------------ spatial QA: roads
    occ = roads.Occupancy()
    status = {}
    order = np.argsort([(b["x"] // 2000) * 1e4 + b["y"] // 2000 for b in builds])     # road tile by road tile
    for i in order:
        b = builds[i]
        o = occ.overlap(b["poly"])
        st, detail = "clear", None
        top = b["ground_elevation"] + b["building_height"]
        if o["deck_m2"] > 2.0:
            if top > o["deck_min_z"] - 1.5:
                st, detail = "deck_conflict", f"{o['deck_m2']:.0f} m2 under an elevated road at {o['deck_min_z']:.1f} m, building top {top:.1f} m"
                issue("deck_conflict", "ERROR", b, detail)
            else:
                st, detail = "under_deck", f"{o['deck_m2']:.0f} m2 under an elevated road, {o['deck_min_z'] - top:.1f} m clear"
        if o["carriageway_m2"] > ROAD_ERROR_M2 and o["depth_m"] > ROAD_ERROR_DEPTH:
            st, detail = "road_overlap", f"{o['carriageway_m2']:.1f} m2 on the modelled carriageway, up to {o['depth_m']:.1f} m deep"
            issue("road_overlap", "ERROR", b, detail)
        elif o["carriageway_m2"] > 1.0:
            st, detail = "road_touch", f"{o['carriageway_m2']:.1f} m2 on the modelled carriageway, up to {o['depth_m']:.1f} m deep"
            issue("road_touch", "WARN", b, detail)
        elif o["sidewalk_m2"] > SIDEWALK_WARN_M2 and st == "clear":
            st, detail = "sidewalk_overlap", f"{o['sidewalk_m2']:.1f} m2 on a modelled sidewalk"
            issue("sidewalk_overlap", "WARN", b, detail)
        if i in overlapping and st == "clear":
            st = "building_overlap"
        if int(i) in in_water and st == "clear":
            st, detail = "water_overlap", in_water[int(i)]
        status[b["building_id"]] = (st, detail)

    # ------------------------------------------------------------------ geometry QA
    geometry = {"files": 0, "triangles": 0, "problems": 0}
    by_tile = defaultdict(list)
    for b in builds:
        by_tile[b["tile_id"]].append(b)
    for tid, bs in sorted(by_tile.items()):
        e, n = int(tid[1:5]) * 100.0, int(tid[7:11]) * 100.0
        bs = sorted(bs, key=lambda r: r["building_id"])
        # a canopy (a roof on posts) is a slab in the air by design: its base is not checked
        expect = {k: (1e9 if b["building_category"] == "canopy" else b["ground_min"] - 0.6,
                      b["ground_elevation"] + b["building_height"]) for k, b in enumerate(bs)}
        for lod in (0, 1):
            path = OUT / "tiles" / f"lod{lod}" / f"{tid}.glb"
            if not path.exists():
                issues.append((f"NOFILE-{tid}-lod{lod}", None, tid, "missing_file", "ERROR", e + TILE / 2, n + TILE / 2, str(path.name)))
                continue
            problems, tris = check_glb(path, (e, n, e + TILE, n + TILE), expect if not args.site or len(bs) == len(db.buildings(con, tile=tid)) else None)
            geometry["files"] += 1
            geometry["triangles"] += tris
            for sev, text in problems:
                geometry["problems"] += 1
                issues.append((f"GLB-{tid}-lod{lod}-{len(issues)}", None, tid, "geometry", sev, e + TILE / 2, n + TILE / 2, text))
    if not args.site:
        for path in sorted((OUT / "tiles" / "far").glob("*.glb")):
            problems, tris = check_glb(path, (0, 0, 1e9, 1e9), None)
            geometry["files"] += 1
            geometry["triangles"] += tris
            for sev, text in problems:
                geometry["problems"] += 1
                issues.append((f"GLB-{path.stem}-{len(issues)}", None, path.stem, "geometry", sev, None, None, text))

    # ------------------------------------------------------------------ visual QA proxies
    repetition = {}
    for tid, bs in by_tile.items():
        if len(bs) >= 30:
            style, count = Counter(b["model_type"] for b in bs).most_common(1)[0]
            repetition[tid] = (style, round(count / len(bs), 2))
    worst = sorted(repetition.items(), key=lambda kv: -kv[1][1])[:5]

    # ------------------------------------------------------------------ write back
    ids = [b["building_id"] for b in builds]
    con.execute("DELETE FROM qa_issues WHERE kind != 'duplicate_footprint'" if not args.site else
                f"DELETE FROM qa_issues WHERE building_id IN ({','.join('?' * len(ids))})", [] if not args.site else ids)
    con.executemany("INSERT OR REPLACE INTO qa_issues VALUES (?,?,?,?,?,?,?,?)", issues)
    con.executemany("UPDATE buildings SET collision_status = ?, collision_detail = ? WHERE building_id = ?",
                    [(s, d, k) for k, (s, d) in status.items()])
    bad = Counter()
    errors_of = defaultdict(int)
    for it in issues:
        if it[4] == "ERROR" and it[1]:
            errors_of[it[1]] += 1
    for b in builds:
        if status[b["building_id"]][0] in ("road_overlap", "deck_conflict"):
            bad[b["tile_id"]] += 1
    for tid, bs in by_tile.items():
        verified = sum(1 for b in bs if errors_of[b["building_id"]] == 0)
        con.execute("UPDATE tiles SET collision_count = ?, verified_count = ? WHERE tile_id = ?", (bad[tid], verified, tid))
    con.commit()
    # the per-tile attribute files the viewer shows were written before this check ran: put the result in them
    for tid, bs in by_tile.items():
        path = OUT / "tiles" / "info" / f"{tid}.json"
        if path.exists():
            table = json.loads(path.read_text(encoding="utf-8"))
            for b in bs:
                if b["building_id"] in table:
                    table[b["building_id"]]["collision"] = status[b["building_id"]][0]
            path.write_text(json.dumps(table, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    kinds = Counter((it[3], it[4]) for it in issues)
    report = {
        "scope": args.site or "all", "buildings": len(builds),
        "issues": {f"{k} [{s}]": v for (k, s), v in sorted(kinds.items())},
        "errors": sum(v for (k, s), v in kinds.items() if s == "ERROR"),
        "collision_status": dict(Counter(s for s, _ in status.values()).most_common()),
        "geometry": geometry,
        "water": {"outlines_checked": len(water), "buildings_touching_water": len(in_water),
                  "note": "Mapped water outlines (data/raw/osm/seoul_water.json, the terrain's source). Footprints are not moved."},
        "road_thresholds": {"error_m2": ROAD_ERROR_M2, "error_depth_m": ROAD_ERROR_DEPTH, "sidewalk_warn_m2": SIDEWALK_WARN_M2,
                            "note": "Road widths are the road model's assumptions by road class; building footprints are mapped data. "
                                    "An overlap is reported, the building is not moved."},
        "style_repetition_worst_tiles": [{"tile": t, "style": s, "share": f} for t, (s, f) in worst],
        "buildings_without_error": sum(1 for b in builds if errors_of[b["building_id"]] == 0),
    }
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    name = "validation.json" if not args.site else f"validation_{args.site}.json"
    (OUT / "reports" / name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(1 if report["errors"] else 0)


if __name__ == "__main__":
    main()
