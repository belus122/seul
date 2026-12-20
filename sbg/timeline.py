"""Time layers: what stands today, what is being built, what is only planned.

Optional: only a district whose configuration has 'time_layers' uses this module (용산구).

The building layer is the CURRENT city. Its sources are older than today in places (OSM footprints of blocks
that have since been torn down, register rows of demolished houses), and large sites are in between states.
Each zone of config time_layers.zones names an OSM outline (a way of the district's grounds file) and says
what the zone is on the reference date and what happens to the buildings inside it:

    buildings = "remove"   the zone was cleared (한남3구역: demolition 99 % by 2026-09, ground broken 2026-11-26).
                           Buildings whose centre lies inside are not in the current city; they are listed in the
                           report with the zone that removed them.
    buildings = "flag"     the buildings stand or are going up (더 파크사이드 서울: under construction). They are
                           kept and carry source_reference.development = {status, zone, reference, date}.
    buildings = "none"     nothing is done to buildings; the zone is recorded only (a planned district, a returned
                           base). Planned buildings are never generated: there is no building-level data for them.

Every zone goes to <out>/reports/time_layers.json with its outline (lon/lat), layer (current / under_construction /
future / historical), status, source and date, so a viewer can draw it apart from the current city.
"""
import json

import numpy as np
import shapely

from stg.config import ROOT
from stg.coords import lonlat_to_tm

from .config import B


def _outlines(ids):
    data = json.loads((ROOT / B["grounds"]["file"]).read_text(encoding="utf-8"))
    out = {}
    for el in data["elements"]:
        if el["type"] == "way" and el["id"] in ids and len(el.get("geometry", [])) > 3:
            a = np.array([(q["lon"], q["lat"]) for q in el["geometry"]])
            e, n = lonlat_to_tm(a[:, 0], a[:, 1])
            out[el["id"]] = (shapely.Polygon(np.column_stack([e, n])).buffer(0), a.round(7).tolist())
    return out


def apply(records):
    """(records kept, report). Removes or flags the buildings of each zone as its entry says."""
    cfg = B["time_layers"]
    zones = cfg.get("zones", [])
    shapes = _outlines({z["osm_way"] for z in zones if z.get("osm_way")})
    centres = shapely.points([r["footprint"].centroid.coords[0] for r in records])
    drop, report = set(), []
    for z in zones:
        entry = {k: v for k, v in z.items() if k != "osm_way"}
        entry.update(osm=f"way/{z['osm_way']}" if z.get("osm_way") else None, buildings_removed=[], buildings_flagged=[])
        shape = shapes.get(z.get("osm_way"))
        if shape is None:
            entry["outline"] = None                      # recorded without an outline: no public polygon found
            report.append(entry)
            continue
        poly, ring = shape
        entry.update(outline_lonlat=ring, area_m2=round(poly.area))
        if z.get("buildings") in ("remove", "flag"):
            for i in np.flatnonzero(shapely.contains(poly, centres)):
                rec = records[int(i)]
                if z["buildings"] == "remove":
                    drop.add(int(i))
                    entry["buildings_removed"].append({"building_id": rec["building_id"], "source_type": rec["source_type"],
                                                       "name": rec.get("building_name")})
                else:
                    rec["_ref"]["development"] = {"status": z["status"], "layer": z["layer"], "zone": z["name"],
                                                  "reference": z.get("reference"), "status_reference_date": z.get("date")}
                    entry["buildings_flagged"].append(rec["building_id"])
        report.append(entry)
    kept = [r for i, r in enumerate(records) if i not in drop]
    return kept, {"reference_date": cfg.get("reference_date"), "note": cfg.get("note"), "zones": report,
                  "removed": len(drop), "flagged": sum(len(e["buildings_flagged"]) for e in report)}
