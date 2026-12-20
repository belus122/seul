"""구로구 철도 레이어 검증: 건물·도로·지형·승강장과의 충돌, 선로 높이의 끊김.

Run: python -I scripts/validate_guro_rail.py      (after scripts/build_guro_rail.py and the building DB)
Out: output/rail_guro/reports/validation.json     Exit code 1 when an ERROR remains.

Checks (2D footprint and 3D height separately):
    building_on_track      a building footprint covers more than 2 m2 of an at-grade ballast bed        ERROR
                           (station buildings are listed as INFO: the mapped station building can stand
                           over the tracks)
    building_through_deck  a building reaches through a viaduct / bridge deck (2D overlap and its top above
                           the deck soffit)                                                              ERROR
    road_at_grade          the road model's carriageway crosses an at-grade track: a level crossing or a road
                           that should pass under / over the line                                        WARN
    road_deck_clash        an elevated road deck within 4.5 m of a rail deck where they cross            ERROR
    deck_clearance         a viaduct soffit less than 2.5 m above the terrain outside its ramps        WARN
                           (bridges: INFO - long OSM bridge ways include approach sections at ground level)
    track_in_depot_building  a yard track running into a depot shed (expected)                         INFO
    platform_on_track      a platform outline over a track centre line                                   WARN
    height_step            rail tops of ways that meet differ by more than 0.5 m                         WARN
"""
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

os.environ["SBG_DISTRICT"] = "guro"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import shapely  # noqa: E402

from sbg import rail_guro, roads  # noqa: E402
from sbg.config import DB_PATH  # noqa: E402


def main():
    net = rail_guro.Network()
    issues = []

    def add(kind, severity, x, y, detail, **more):
        issues.append(dict(kind=kind, severity=severity, x=round(float(x), 1), y=round(float(y), 1), detail=detail, **more))

    # ---- buildings
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT building_id, building_name, building_usage, footprint, ground_elevation, building_height "
                       "FROM buildings").fetchall()
    polys = [shapely.from_wkb(r[3]) for r in rows]
    btree = shapely.STRtree(polys)
    for tr in net.tracks:
        half = rail_guro.BED_HALF if tr["kind"] == "ground" else rail_guro.DECK_HALF
        strip = tr["full"].buffer(half, cap_style="flat").intersection(tr["area"])
        if strip.is_empty:
            continue
        for j in btree.query(strip, predicate="intersects"):
            bid, name, usage, _, zg, h = rows[int(j)]
            inter = polys[int(j)].intersection(strip)
            if inter.area < 2.0:
                continue
            c = inter.centroid
            station = any(w in f"{name or ''} {usage or ''}" for w in ("역", "train_station", "운수시설"))
            depot = tr["service"] in rail_guro.SERVICE and any(w in (name or "") for w in ("차량기지", "차량사업소", "전동차", "검수", "기지"))
            if tr["kind"] == "ground" and depot:
                add("track_in_depot_building", "INFO", c.x, c.y,
                    f"yard track {tr['osm']} runs into the depot building {bid} ({name})", building_id=bid, track=tr["osm"])
            elif tr["kind"] == "ground":
                shed = tr["service"] in rail_guro.SERVICE and bid.split("-", 1)[1].startswith(("W", "R"))   # a mapped building in a yard
                sliver = inter.area < 20.0 and inter.area < 0.25 * polys[int(j)].area   # the edge of an outline
                add("building_on_track", "INFO" if station or shed else ("WARN" if sliver else "ERROR"), c.x, c.y,
                    f"{bid} ({name or usage}) covers {inter.area:.1f} m2 of the ballast bed of {tr['osm']}", building_id=bid, track=tr["osm"])
            else:
                zr = float(net.z_on(tr, [(c.x, c.y)])[0])
                soffit = zr - 0.25 - rail_guro.DECK_DEPTH[tr["kind"]]
                top = (zg or 0.0) + (h or 0.0)
                if top > soffit and (zg or 0.0) < zr:
                    # a mapped building or a sliver of an estimated outline under a deck whose height is a model value: WARN
                    sliver = bid.split("-", 1)[1].startswith(("W", "R")) or inter.area < 0.08 * polys[int(j)].area
                    add("building_through_deck", "INFO" if station else ("WARN" if sliver else "ERROR"), c.x, c.y,
                        f"{bid} ({name or usage}) top {top:.1f} m reaches the {tr['kind']} soffit {soffit:.1f} m of {tr['osm']} "
                        f"over {inter.area:.1f} m2", building_id=bid, track=tr["osm"])
    # ---- roads (the road model's carriageway and decks, 0.5 m rasters)
    occ = roads.Occupancy()
    for tr in net.tracks:
        line = tr["full"].intersection(tr["area"])
        for part in shapely.get_parts(line):
            if part.geom_type != "LineString":
                continue
            for d in np.arange(0.0, part.length, 20.0):
                seg = shapely.ops.substring(part, d, min(d + 20.0, part.length)) if hasattr(shapely, "ops") else None
                if seg is None or seg.length < 1.0:
                    continue
                strip = seg.buffer(1.6, cap_style="flat")
                ov = occ.overlap(strip)
                c = seg.interpolate(0.5, normalized=True)
                zr = float(net.z_on(tr, [(c.x, c.y)])[0])
                if tr["kind"] == "ground" and ov["carriageway_m2"] > 6.0:
                    add("road_at_grade", "WARN", c.x, c.y, f"{tr['osm']}: {ov['carriageway_m2']:.0f} m2 of road carriageway on the track",
                        track=tr["osm"])
                if ov["deck_m2"] > 4.0 and ov["deck_min_z"] is not None:
                    dz = float(ov["deck_min_z"])                                   # road surface on the deck
                    soffit = zr - 0.25 - rail_guro.DECK_DEPTH.get(tr["kind"], 0.0)
                    if dz >= zr and dz - zr < 6.4:                                 # road over rail: 5.0 m + road deck 1.4 m
                        add("road_deck_clash", "ERROR", c.x, c.y,
                            f"{tr['osm']} rail top {zr:.1f} m under a road deck at {dz:.1f} m ({dz - zr:.1f} m, needs 6.4)", track=tr["osm"])
                    elif dz < zr and soffit - dz < 4.7:                            # rail over road: 4.7 m headroom
                        add("road_deck_clash", "ERROR", c.x, c.y,
                            f"{tr['osm']} rail soffit {soffit:.1f} m over a road deck at {dz:.1f} m ({soffit - dz:.1f} m, needs 4.7)", track=tr["osm"])
    # ---- terrain under decks
    for tr in net.tracks:
        if tr["kind"] == "ground":
            continue
        xy = tr["xy"]
        inside = shapely.contains_xy(tr["area"], xy[:, 0], xy[:, 1])
        if not inside.any():
            continue
        soffit = tr["zr"] - 0.25 - rail_guro.DECK_DEPTH[tr["kind"]]
        gap = soffit - net.ground.at(xy[:, 0], xy[:, 1])
        ramp = float(rail_guro.CFG.get("viaduct_ramp_m", 330.0))
        far = np.minimum(tr["s"], tr["s"][-1] - tr["s"]) > (ramp if tr["kind"] == "viaduct" else 40.0)
        bad = inside & far & (gap < 2.5)
        if bad.any():
            k = int(np.argmin(np.where(bad, gap, np.inf)))
            add("deck_clearance", "WARN" if tr["kind"] == "viaduct" else "INFO", xy[k, 0], xy[k, 1], f"{tr['osm']} ({tr['kind']}): soffit {gap[k]:.1f} m above the terrain "
                f"over {int(bad.sum()) * 5} m", track=tr["osm"])
    # ---- platforms
    for p in net.platforms:
        for j in net.tree.query(p["poly"], predicate="intersects"):
            tr = net.tracks[int(j)]
            inter = tr["full"].intersection(p["poly"])
            if inter.length > 3.0:
                c = inter.interpolate(0.5, normalized=True)
                add("platform_on_track", "WARN", c.x, c.y, f"platform {p['osm']} lies over {inter.length:.0f} m of {tr['osm']}",
                    platform=p["osm"], track=tr["osm"])
    for d in net.discontinuities:
        add("height_step", "WARN", d["node"][0], d["node"][1], f"rail tops differ by {d['dz_m']} m where {', '.join(d['ways'])} meet")
    counts = Counter(f"{i['kind']} [{i['severity']}]" for i in issues)
    report = {"tracks": len(net.tracks), "platforms": len(net.platforms), "issues": dict(sorted(counts.items())),
              "errors": sum(1 for i in issues if i["severity"] == "ERROR"), "list": issues}
    out = rail_guro.OUT / "reports" / "validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "list"}, ensure_ascii=False, indent=1))
    sys.exit(1 if report["errors"] else 0)


if __name__ == "__main__":
    import shapely.ops  # noqa: F401  (substring)
    main()
