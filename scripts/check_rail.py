"""Buildings against surface railway tracks (a district whose downloads include 'osm_rail').

Run: python -I scripts/check_rail.py --district yongsan
  <out>/reports/rail_conflicts.json

A surface track is an OSM railway=rail / light_rail way that is not in a tunnel and not on a bridge (bridges
pass over buildings' ground level; the 2D test would be wrong there and they are listed apart). Each track is
buffered by 'half_width_m' (1.8 m: half a loading gauge). A building whose footprint overlaps the buffered
track by more than 'min_overlap_m2' is a conflict, unless it is a station built over its tracks (a landmark
with the 'station' model) or an OSM footprint that is itself tagged as a station or platform roof.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbg import db  # noqa: E402
from sbg.config import B, OUT, add_district_argument  # noqa: E402
from stg.config import ROOT  # noqa: E402
from stg.coords import lonlat_to_tm  # noqa: E402

HALF_WIDTH = 1.8
MIN_OVERLAP = 4.0


def tracks():
    item = next((d for d in B["downloads"] if d["source"] == "osm_rail"), None)
    if item is None:
        raise SystemExit("this district has no 'osm_rail' download")
    data = json.loads((ROOT / item["file"]).read_text(encoding="utf-8"))
    surface, bridge = [], []
    for el in data["elements"]:
        t = el.get("tags", {})
        if el["type"] != "way" or t.get("railway") not in ("rail", "light_rail") or len(el.get("geometry", [])) < 2:
            continue
        if t.get("tunnel") in ("yes", "building_passage") or t.get("covered") == "yes":
            continue
        try:
            layer = int(t.get("layer", "0"))
        except ValueError:
            layer = 0
        if layer < 0:
            continue
        a = np.array([(q["lon"], q["lat"]) for q in el["geometry"]])
        e, n = lonlat_to_tm(a[:, 0], a[:, 1])
        line = shapely.LineString(np.column_stack([e, n]))
        (bridge if t.get("bridge") not in (None, "no") or layer > 0 else surface).append((el["id"], t.get("name", ""), line))
    return surface, bridge


def main():
    ap = argparse.ArgumentParser()
    add_district_argument(ap)
    ap.parse_args()
    surface, bridge = tracks()
    con = db.connect()
    rows = db.buildings(con)
    polys = np.array([r["poly"] for r in rows], dtype=object)
    tree = shapely.STRtree(polys)

    def hits(lines):
        found = {}
        for wid, name, line in lines:
            band = line.buffer(HALF_WIDTH, cap_style="flat")
            for i in tree.query(band, predicate="intersects"):
                area = polys[i].intersection(band).area
                if area > MIN_OVERLAP:
                    r = rows[int(i)]
                    f = found.setdefault(r["building_id"], {
                        "building_id": r["building_id"], "name": r["building_name"], "source_type": r["source_type"],
                        "geometry_type": r["geometry_type"], "x": round(r["x"], 1), "y": round(r["y"], 1),
                        "floors": r["above_ground_floors"], "overlap_m2": 0.0, "tracks": []})
                    f["overlap_m2"] = round(f["overlap_m2"] + area, 1)
                    f["tracks"].append(f"way/{wid}")
        return list(found.values())

    on_surface = hits(surface)
    station = [f for f in on_surface if str(f["geometry_type"]).endswith(":station")]
    conflicts = sorted((f for f in on_surface if f not in station), key=lambda f: -f["overlap_m2"])
    under_bridge = hits(bridge)
    report = {"district": B["district"]["name"], "surface_track_ways": len(surface), "bridge_track_ways": len(bridge),
              "surface_track_km": round(sum(l.length for _, _, l in surface) / 1000, 2),
              "half_width_m": HALF_WIDTH, "min_overlap_m2": MIN_OVERLAP,
              "station_over_tracks": [f["building_id"] for f in station],
              "conflicts": conflicts, "under_rail_bridges": under_bridge}
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "reports" / "rail_conflicts.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}, ensure_ascii=False))
    for f in conflicts[:25]:
        print(" ", f["building_id"], f["name"], f["source_type"], f["floors"], f["overlap_m2"])


if __name__ == "__main__":
    main()
