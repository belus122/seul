"""Buildings the heritage layer already models are kept out of the building layer.

The heritage layer (shg/, scripts/build_heritage.py) builds palace halls, shrines, gates and listed modern
buildings from the same OSM footprints this pipeline reads, and it fills every heritage site boundary (사적 경복궁,
종묘 ...) with all the buildings drawn inside it. A district full of heritage (종로구) would otherwise get each palace
hall twice: a timber model from the heritage layer and an extruded box from here.

Optional: only a district whose configuration has 'heritage_exclusion' uses this module.

    heritage_exclusion.min_overlap   a building is left to the heritage layer when a modelled heritage building
                                     covers this share of its footprint (output/heritage/footprints.json)
    heritage_exclusion.site_rule     "centroid": any building whose centroid lies inside a heritage site boundary
                                     that the heritage layer filled with buildings (output/heritage/registry.json,
                                     items with a boundary and model.counts.buildings > 0, synthetic ones excluded)

The heritage layer has to be built first (H2). The dropped buildings are listed with the heritage item that owns
them in <out>/reports/heritage_excluded.json; the database does not hold them.
"""
import json

import numpy as np
import shapely

from stg.config import ROOT
from stg.coords import lonlat_to_tm

FOOTPRINTS = ROOT / "output" / "heritage" / "footprints.json"
REGISTRY = ROOT / "output" / "heritage" / "registry.json"


def _rings(lonlat):
    """Boundary lon/lat list -> list of EPSG:5186 polygons (a flat ring, or a list of rings)."""
    arr = lonlat
    if arr and isinstance(arr[0][0], (int, float)):
        arr = [arr]
    out = []
    for ring in arr:
        a = np.asarray(ring, float)
        e, n = lonlat_to_tm(a[:, 0], a[:, 1])
        p = shapely.make_valid(shapely.Polygon(np.column_stack([e, n])))
        out += [g for g in shapely.get_parts(p) if g.geom_type == "Polygon" and g.area > 1.0]
    return out


def load():
    """(heritage buildings [(key, item, polygon)], heritage sites [(item id, name, polygon)])."""
    if not FOOTPRINTS.exists() or not REGISTRY.exists():
        raise SystemExit("heritage_exclusion is set but the heritage layer has not been built "
                         "(output/heritage/footprints.json, registry.json): run scripts/build_heritage.py first")
    fp = json.loads(FOOTPRINTS.read_text(encoding="utf-8"))
    buildings = []
    for b in fp["buildings"]:
        poly = shapely.make_valid(shapely.Polygon(b["ring"], b.get("holes") or []))
        for g in shapely.get_parts(poly):
            if g.geom_type == "Polygon" and g.area > 0.5:
                buildings.append((b["key"], b["item"], g))
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    sites = []
    for it in reg["items"]:
        bnd = it.get("boundary") or {}
        if not bnd.get("lonlat") or bnd.get("synthetic") or not (it.get("model") or {}).get("counts", {}).get("buildings"):
            continue
        for g in _rings(bnd["lonlat"]):
            sites.append((it["id"], it["name"], g))
    return buildings, sites


def split(records, cfg):
    """(kept records, dropped [{building_id, source_id, reason, heritage_id, heritage_key, x, y}])."""
    buildings, sites = load()
    min_overlap = float(cfg.get("min_overlap", 0.3))
    b_tree = shapely.STRtree([g for _, _, g in buildings])
    s_tree = shapely.STRtree([g for _, _, g in sites])
    kept, dropped = [], []
    for rec in records:
        poly = rec["footprint"]
        c = poly.centroid
        hit = None
        cand = b_tree.query(poly, predicate="intersects")
        if len(cand):
            shares = [(poly.intersection(buildings[int(k)][2]).area, int(k)) for k in cand]
            total = sum(a for a, _ in shares) / max(poly.area, 1e-9)
            if total >= min_overlap:
                k = max(shares)[1]
                hit = dict(reason=f"heritage layer models this building ({total:.0%} of the footprint)",
                           heritage_id=buildings[k][1], heritage_key=buildings[k][0])
        if hit is None and cfg.get("site_rule", "centroid") == "centroid":
            inside = s_tree.query(c, predicate="within")
            if len(inside):
                k = int(inside[0])
                hit = dict(reason=f"inside the heritage site boundary of {sites[k][1]}, which the heritage layer fills",
                           heritage_id=sites[k][0], heritage_key=None)
        if hit is None:
            kept.append(rec)
        else:
            dropped.append(dict(building_id=rec["building_id"], source_id=rec["source_id"],
                                source_type=rec["source_type"], name=rec.get("building_name"),
                                x=round(c.x, 1), y=round(c.y, 1), area_m2=round(poly.area, 1), **hit))
    return kept, dropped
