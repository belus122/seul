"""Build the building database from the raw sources.

Run: python -I scripts/build_building_db.py [--district seocho]
  raw OSM footprints + register title sheets + store list  ->  data/buildings/buildings.sqlite
  summary                                                  ->  output/buildings/reports/database.json

Re-running updates rows in place: unchanged buildings keep their revision, changed fields are written to the
'history' table. Manual corrections live in config/building_overrides.json (per district: sbg.config.OVERRIDES)
and are applied last.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbg import classify, clearance, db, extra, match, roads, sources, style  # noqa: E402
from sbg.config import B, ID_PREFIX, OUT, OVERRIDES, TILE, tile_id, tile_of  # noqa: E402
from sbg.terrain import Ground  # noqa: E402
from stg.config import ROOT  # noqa: E402

DEFAULT_FLOORS = {"apartment": 15, "officetel": 12, "villa": 4, "house": 2, "office_tower": 15, "office": 6,
                  "commercial": 4, "retail": 5, "hotel": 8, "school": 4, "hospital": 6, "religious": 2,
                  "cultural": 3, "public": 3, "industrial": 2, "parking": 3, "gas_station": 1, "greenhouse": 1,
                  "canopy": 1, "shed": 1}


def dong_polygons():
    data = json.loads((ROOT / B["dongs"]["file"]).read_text(encoding="utf-8"))
    out = []
    for el in data["elements"]:
        lines = [LineString(sources._ring(m["geometry"])) for m in el["members"]
                 if m["type"] == "way" and m.get("role") == "outer" and len(m.get("geometry", [])) > 1]
        poly = unary_union(list(polygonize(unary_union(lines))))
        name = el["tags"]["name"]
        out.append((B["dongs"].get("rename", {}).get(name, name), poly))
    return out


def orientation(poly):
    """Direction of the long side of the minimum rotated rectangle, degrees from east, in [0, 180)."""
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    e = c[1:3] - c[0:2]
    v = e[0] if np.hypot(*e[0]) >= np.hypot(*e[1]) else e[1]
    return float(np.degrees(np.arctan2(v[1], v[0])) % 180.0)


def drop_duplicates(fp):
    """Remove footprints that lie (>= 70 % of their area) inside a larger one. Returns (kept, dropped pairs)."""
    polys = np.array([f["poly"] for f in fp], dtype=object)
    tree = shapely.STRtree(polys)
    a, b = tree.query(polys, predicate="intersects")
    area = shapely.area(polys)
    drop = {}
    for i, j in zip(a, b):
        if i >= j:
            continue
        small, big = (i, j) if area[i] <= area[j] else (j, i)
        if small in drop:
            continue
        inter = polys[small].intersection(polys[big]).area
        if inter > 0.7 * area[small]:
            drop[small] = big
    kept = [f for i, f in enumerate(fp) if i not in drop]
    return kept, [(fp[s]["osm"], fp[g]["osm"]) for s, g in drop.items()], [fp[s] for s in drop]


def retail_floors(stores):
    """Floors with stores on them, e.g. 'B1,1,2', from the store list's floor text."""
    floors = set()
    for s in stores:
        t = s["floor"].replace("층", "").strip()
        if not t:
            continue
        if t.startswith("지하") or t.startswith("B") or t.startswith("-"):
            digits = "".join(ch for ch in t if ch.isdigit())
            floors.add(-int(digits or 1))
        elif t.isdigit():
            floors.add(int(t))
    return ",".join(f"B{-f}" if f < 0 else str(f) for f in sorted(floors))


def main():
    osm, skipped, osm_time = sources.osm_buildings()
    footprints = [o for o in osm if not o["part"]]
    part_list = [o for o in osm if o["part"]]
    footprints, duplicates, dropped = drop_duplicates(footprints)
    if B["osm"].get("duplicate_parts"):
        # a footprint drawn inside a larger one AND tagged building:part is a volume of that building (a hotel
        # tower on a mall podium), not a duplicate: it joins the part list instead of being discarded
        part_list += [f for f in dropped if "building:part" in f["tags"]]
    inner_stats = None
    if B["osm"].get("inner_volumes"):     # towers drawn inside a podium outline, building=no containers (sbg/podium.py)
        from sbg import podium
        footprints, inner_parts, inner_stats = podium.resolve(footprints, duplicates, dropped)
        part_list += inner_parts
        print("inner volumes:", json.dumps(inner_stats), flush=True)
    rows = sources.ledger()
    stores = sources.shops()
    print(f"OSM footprints {len(footprints)} (+{len(part_list)} parts, {len(duplicates)} duplicates dropped), "
          f"register rows {len(rows)}, stores {len(stores)}", flush=True)
    extra_stats = {}
    if extra.enabled():        # districts whose configuration names more footprint sources (sbg/extra.py)
        stores = stores + extra.elevator_anchors()
        footprints, extra_stats = extra.extend(footprints, rows, stores)
        print("extra footprints:", json.dumps(extra_stats, ensure_ascii=False), flush=True)
    m = match.Matcher(footprints, rows, stores).run()
    ground = Ground()
    dongs = dong_polygons()
    dong_tree = shapely.STRtree([p for _, p in dongs])
    occupancy = roads.Occupancy()

    def district_of(pt):
        hit = dong_tree.query(pt, predicate="intersects")
        return dongs[int(hit[0])][0] if len(hit) else dongs[int(dong_tree.nearest(pt))][0]

    records = []
    for i, f in enumerate(footprints):
        tags, poly = f["tags"], f["poly"]
        kind, num = f["osm"].split("/")
        bid = f"{ID_PREFIX}-{extra.ID_LETTER[kind]}{num}"
        pr = m.primary(i)
        ref = {"osm": f["osm"], "osm_timestamp": osm_time}
        rec = {"building_id": bid, "source_id": f["osm"], "source_type": "osm_footprint", "footprint": poly,
               "footprint_area": round(poly.area, 1), "geometry_type": "extruded_footprint", "lod_level": "0-2",
               "landmark": None, "generation_status": "pending", "collision_status": "unchecked",
               "collision_detail": None, "underground_floors": None, "approved_year": None, "structure": None,
               "gfa_m2": None, "households": None, "legal_dong": None}
        floors = height = 0
        if pr is not None:
            row = rows[pr[0]]
            cat = classify.from_register(row)
            rec.update(building_usage=row["usage"] + (f" ({row['usage_detail']})" if row["usage_detail"] else ""),
                       usage_source="register", legal_dong=row["dong"], underground_floors=row["basements"],
                       approved_year=int(row["approved"][:4]) if row["approved"][:4].isdigit() else None,
                       structure=row["structure"], gfa_m2=row["gfa_m2"], households=row["households"],
                       roof_type=classify.roof_from_register(row), roof_source="register")
            ref.update(register=[rows[r]["serial"] for r, _, _ in m.rows_of[i]], register_primary=row["serial"],
                       register_address=row["address"], match=pr[1], match_detail=pr[2],
                       register_footprint_m2=row["footprint_m2"], register_collected=row["collected"])
            floors, fsrc = row["floors"], "register"
            if classify.plausible(row["height_m"], row["floors"]):
                height, hsrc = row["height_m"], "register"
        else:
            cat, usrc = classify.from_osm(tags, poly.area)
            rec.update(building_usage=tags.get("building", "yes"), usage_source=usrc, roof_type="flat", roof_source="default")
        if not floors and classify.osm_levels(tags):
            floors, fsrc = classify.osm_levels(tags), "osm_tag"
        if not height and classify.osm_height(tags) and (not floors or classify.plausible(classify.osm_height(tags), floors)):
            height, hsrc = classify.osm_height(tags), "osm_tag"
        if floors and not height:
            height, hsrc = classify.height_from(cat, floors), "from_floors"
        if height and not floors:
            floors, fsrc = max(1, int(round((height - 0.9) / classify.storey_height(cat)))), "from_height"
        if floors and height and not classify.plausible(height, floors) and hsrc != fsrc:
            height, hsrc = classify.height_from(cat, floors), "from_floors"     # height and floors from different sources disagree
        if pr is not None and cat == "office" and floors >= 12:
            cat = "office_tower"
        names = Counter(s["name"] for s in m.store_fp.get(i, []) if s["name"])
        name = tags.get("name") or (names.most_common(1)[0][0] if names else "") or (rows[pr[0]]["name"] if pr else "")
        rec.update(building_name=name or None, building_category=cat, above_ground_floors=floors or None,
                   floors_source=fsrc if floors else None, building_height=height or None,
                   height_source=hsrc if height else None, retail_floors=retail_floors(m.store_fp.get(i, [])) or None)
        if pr is not None and pr[1] == "address" and rec["floors_source"] == "register":
            conf = "A"
        elif pr is not None or rec["floors_source"] == "osm_tag" or rec["height_source"] == "osm_tag":
            conf = "B"
        else:
            conf = "C"
        rec["data_confidence"] = conf
        rec["_ref"], rec["_tags"] = ref, tags
        records.append(rec)

    if extra.enabled():        # labels of the extra footprints, floors and names from the 2018 survey
        extra_stats["applied"] = extra.apply(records, footprints, rows, m)

    # ---- floors for footprints with no register row and no OSM tag: the median of comparable neighbours
    known = [r for r in records if r["above_ground_floors"]]
    tree = cKDTree([[r["footprint"].centroid.x, r["footprint"].centroid.y] for r in known])
    for rec in records:
        if rec["above_ground_floors"]:
            continue
        cat = rec["building_category"]
        c = rec["footprint"].centroid
        floors, src = DEFAULT_FLOORS.get(cat, 3), "default"
        if cat not in ("shed", "greenhouse", "canopy", "gas_station"):
            _, idx = tree.query([c.x, c.y], k=12, distance_upper_bound=90.0)
            near = [known[j] for j in idx if j < len(known)]
            alike = [n["above_ground_floors"] for n in near
                     if 0.5 <= n["footprint_area"] / rec["footprint_area"] <= 2.0
                     and classify.GROUP[n["building_category"]] == classify.GROUP[cat]]
            if len(alike) >= 3:
                floors, src = int(np.median(alike)), "neighbours"
        rec.update(above_ground_floors=floors, floors_source=src,
                   building_height=classify.height_from(cat, floors), height_source="from_floors")

    # ---- building:part volumes
    by_id = {r["source_id"]: r for r in records}
    polys = np.array([r["footprint"] for r in records], dtype=object)
    ptree = shapely.STRtree(polys)
    part_rows = defaultdict(list)
    for p in part_list:
        cand = ptree.query(p["poly"], predicate="intersects")
        if not len(cand):
            continue
        j = int(max(cand, key=lambda k: polys[k].intersection(p["poly"]).area))
        if polys[j].intersection(p["poly"]).area < 0.5 * p["poly"].area:
            continue
        parent = records[j]
        t = p["tags"]
        h, src = classify.osm_height(t), "osm_tag"
        if not h and classify.osm_levels(t):
            h, src = classify.height_from(parent["building_category"], classify.osm_levels(t)), "from_floors"
        if not h:
            h, src = parent["building_height"], "parent"
        part_rows[parent["building_id"]].append((p["osm"], p["poly"], h, classify._f(t.get("min_height")), src))
    for rec in records:
        ps = part_rows.get(rec["building_id"])
        if ps:
            rec["geometry_type"] = "parts"
            top = max(h for _, _, h, _, _ in ps)
            # the register height stands when the drawn parts agree with it (they are then scaled to it);
            # when they disagree by more than 15-20 %, the parts a mapper modelled by hand are kept
            if not (rec["height_source"] == "register" and 0.85 <= rec["building_height"] / top <= 1.2):
                if rec["height_source"] == "register":
                    rec["_ref"]["height_note"] = f"register height {rec['building_height']} m replaced by the OSM part heights"
                rec["building_height"], rec["height_source"] = round(top, 1), "osm_tag"

    # ---- register buildings with a coordinate but no OSM footprint: an estimated rectangle of the registered area
    all_polys = shapely.STRtree(polys)
    estimated, unmatched = [], []
    est_polys = []
    lot_unmatched = Counter((rows[r]["dong"], rows[r]["lot"]) for r in m.unmatched_rows())
    area_poly = sources.district_polygon() if B["district"].get("admin_dongs") else None
    outside_area = 0
    for r in m.unmatched_rows():
        row = rows[r]
        pts = set(m.lot_xy.get((row["dong"], row["lot"]), ()))
        if row["road"]:
            pts |= set(m.road_xy.get((row["road"], row["road_no"]), ()))
        if area_poly is not None and pts and not any(area_poly.contains(shapely.Point(p)) for p in pts):
            outside_area += 1
            continue
        same_lot = lot_unmatched[(row["dong"], row["lot"])]
        reason, made = "no coordinate for this address in the open sources", None
        if pts:
            reason = "address located, but OSM has no footprint there"
            if len(pts) == 1 and same_lot == 1 and 30.0 <= row["footprint_m2"] <= 2500.0 and row["floors"] > 0:
                (x, y), = pts
                near = int(all_polys.nearest(shapely.Point(x, y)))
                ang = np.radians(orientation(polys[near]))
                w = np.sqrt(row["footprint_m2"] * 1.3)
                d = row["footprint_m2"] / w
                rect = shapely.affinity.rotate(shapely.box(x - w / 2, y - d / 2, x + w / 2, y + d / 2), np.degrees(ang), origin=(x, y))
                clear = not len(all_polys.query(rect.buffer(0.6), predicate="intersects")) \
                    and not any(rect.buffer(0.6).intersects(e) for e in est_polys)
                if clear:
                    ov = occupancy.overlap(rect)
                    clear = ov["carriageway_m2"] < 0.5 and ov["sidewalk_m2"] < 0.5
                    reason = reason if clear else "estimated rectangle would stand on a modelled road: not created"
                else:
                    reason = "estimated rectangle would overlap a drawn footprint: not created"
                if clear:
                    made = rect
        if made is None:
            unmatched.append((row["serial"], row["dong"], row["address"], row["name"], row["usage"], row["floors"],
                              row["height_m"], row["footprint_m2"], row["approved"], reason,
                              *(next(iter(pts)) if pts else (None, None))))
            continue
        est_polys.append(made)
        cat = classify.from_register(row)
        h_ok = classify.plausible(row["height_m"], row["floors"])
        estimated.append({
            "building_id": f"{ID_PREFIX}-L{row['serial']}", "source_id": f"register/{row['serial']}", "source_type": "register_point",
            "footprint": shapely.geometry.polygon.orient(made), "footprint_area": round(made.area, 1),
            "geometry_type": "estimated_footprint", "lod_level": "0-2", "landmark": None,
            "generation_status": "pending", "collision_status": "unchecked", "collision_detail": None,
            "building_usage": row["usage"] + (f" ({row['usage_detail']})" if row["usage_detail"] else ""),
            "usage_source": "register", "legal_dong": row["dong"], "underground_floors": row["basements"],
            "approved_year": int(row["approved"][:4]) if row["approved"][:4].isdigit() else None,
            "structure": row["structure"], "gfa_m2": row["gfa_m2"], "households": row["households"],
            "roof_type": classify.roof_from_register(row), "roof_source": "register",
            "building_name": row["name"] or None, "building_category": cat, "above_ground_floors": row["floors"],
            "floors_source": "register", "building_height": row["height_m"] if h_ok else classify.height_from(cat, row["floors"]),
            "height_source": "register" if h_ok else "from_floors", "retail_floors": None, "data_confidence": "D",
            "_ref": {"register": [row["serial"]], "register_primary": row["serial"], "register_address": row["address"],
                     "match": "point_only", "match_detail": "footprint is an estimated rectangle of the registered building area "
                     "at the address point, turned like the nearest drawn building", "register_footprint_m2": row["footprint_m2"]},
            "_tags": {},
        })
    records += estimated

    # ---- cross-checks between the sources of one building (optional, config: consistency; sbg/consistency.py)
    if B.get("consistency"):
        from sbg import consistency
        extra_stats["consistency"] = consistency.apply(records, B["consistency"])
        extra_stats["consistency"]["no_data_in_forest"] = consistency.forest_defaults(records, B["consistency"])
        print("consistency:", json.dumps(extra_stats["consistency"]), flush=True)

    # ---- buildings the heritage layer already models are left to it (optional, config: heritage_exclusion)
    heritage_dropped = []
    if B.get("heritage_exclusion"):
        from sbg import heritage_link
        records, heritage_dropped = heritage_link.split(records, B["heritage_exclusion"])
        for d in heritage_dropped:
            part_rows.pop(d["building_id"], None)
        print(f"heritage layer: {len(heritage_dropped)} buildings left to it", flush=True)

    # ---- footprints a validation run showed to be wrong are left out (optional, config: exclude {building_id: reason})
    if B.get("exclude"):
        left_out = [r["building_id"] for r in records if r["building_id"] in B["exclude"]]
        records = [r for r in records if r["building_id"] not in B["exclude"]]
        for bid in left_out:
            part_rows.pop(bid, None)
        print(f"excluded by configuration: {len(left_out)} buildings", flush=True)

    # ---- cleared sites, construction sites and planned districts (optional, config: time_layers; sbg/timeline.py)
    if B.get("time_layers"):
        from sbg import timeline
        before_ids = {r["building_id"] for r in records}
        records, time_report = timeline.apply(records)
        for bid in before_ids - {r["building_id"] for r in records}:
            part_rows.pop(bid, None)
        (OUT / "reports").mkdir(parents=True, exist_ok=True)
        (OUT / "reports" / "time_layers.json").write_text(json.dumps(time_report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"time layers: {time_report['removed']} buildings removed, {time_report['flagged']} flagged", flush=True)

    # ---- buildings standing on the modelled roads are shifted clear of them (config: road_clearance)
    moved = {"enabled": False}
    if B.get("road_clearance", {}).get("enabled"):
        moved = dict(clearance.resolve(records, occupancy, B["road_clearance"]), enabled=True,
                     max_shift_m=B["road_clearance"]["max_shift_m"])
        print("road clearance:", json.dumps(moved, ensure_ascii=False), flush=True)

    # ---- position, ground, district, tile, style
    for rec in records:
        poly = rec["footprint"]
        c = poly.centroid
        lo, mean, hi = ground.under(poly)
        te, tn = tile_of(c.x, c.y)
        rec.update(x=round(c.x, 2), y=round(c.y, 2), rotation=round(orientation(poly), 1),
                   ground_elevation=round(mean, 2), ground_min=round(lo, 2), ground_max=round(hi, 2),
                   district_id=district_of(c), tile_id=tile_id(te, tn))
        rec["building_height"] = round(float(np.clip(rec["building_height"], 2.4, 560.0)), 1)
        rec["model_type"] = style.pick(rec["building_id"], rec["building_category"], rec["approved_year"],
                                       rec["above_ground_floors"])
    if B.get("style_zones"):    # areas whose ordinary buildings have a look of their own (optional, sbg/zones.py)
        from sbg import zones
        extra_stats["style_zones"] = zones.apply(records, B["style_zones"])
        print("style zones:", json.dumps(extra_stats["style_zones"], ensure_ascii=False), flush=True)

    # ---- landmarks and manual overrides
    for lm in B.get("landmarks", []):
        hits = [r for r in records if r["source_id"] in lm.get("osm", ())
                or (r["building_name"] and any(k in r["building_name"] for k in lm.get("name_contains", ()))
                    and r["footprint_area"] >= lm.get("min_area_m2", 0))]
        if lm.get("where"):     # optional: a building TYPE with its own generator, chosen by the data (금천구: kic, factory)
            w = lm["where"]
            named = {id(r) for r in hits}
            hits += [r for r in records if id(r) not in named
                     and r["building_category"] in w.get("categories", (r["building_category"],))
                     and (not w.get("usage_contains") or any(k in (r["building_usage"] or "") for k in w["usage_contains"]))
                     and w.get("min_floors", 0) <= int(r["above_ground_floors"] or 1) <= w.get("max_floors", 999)
                     and w.get("min_area_m2", 0) <= r["footprint_area"] <= w.get("max_area_m2", 1e12)
                     and w.get("min_year", 0) <= (r["approved_year"] or w.get("unknown_year", 0)) <= w.get("max_year", 9999)
                     and r["source_type"] in w.get("source_types", (r["source_type"],))
                     and r["district_id"] in w.get("admin_dongs", (r["district_id"],))]
        for rec in hits:
            rec["landmark"] = lm["key"]
            if lm.get("style"):
                rec["model_type"] = lm["style"]
            # optional keys (config/buildings_<district>.json): a landmark with its own geometry generator
            # (sbg/landmarks.py), a corrected category or name, and a height / floor count from a cited
            # reference where the register and OSM have none. The source label keeps such values apart.
            if lm.get("model"):
                rec["geometry_type"] = "landmark:" + lm["model"]
            if lm.get("category"):
                rec["building_category"] = lm["category"]
            if lm.get("title") and lm.get("rename"):
                rec["building_name"] = lm["title"]
            if lm.get("height"):
                rec["building_height"], rec["height_source"] = float(lm["height"]), lm.get("height_source", "landmark_reference")
            if lm.get("floors"):
                rec["above_ground_floors"], rec["floors_source"] = int(lm["floors"]), lm.get("floors_source", "landmark_reference")
            if lm.get("reference"):
                rec["_ref"]["landmark_reference"] = lm["reference"]
    hanok_stats = None
    if B.get("hanok"):          # traditional timber houses from the register, and landmarks with model 'hanok' (optional, sbg/hanok.py)
        from sbg import hanok
        hanok_stats = hanok.mark(records, {r["serial"]: r for r in rows}, B["hanok"])
        hanok_stats["heights"] = hanok.set_heights(records, B["hanok"])
        print("hanok:", json.dumps(hanok_stats, ensure_ascii=False), flush=True)
    over_path = OVERRIDES
    overrides = json.loads(over_path.read_text(encoding="utf-8")) if over_path.exists() else {}
    for rec in records:
        o = overrides.get(rec["building_id"])
        if o:
            for k, v in o.items():
                if k in db.NAMES:
                    rec[k] = v
            rec["_ref"]["override"] = o.get("reason", "manual")
    for rec in records:
        rec["source_reference"] = json.dumps(rec.pop("_ref"), ensure_ascii=False)
        rec.pop("_tags")

    # ---- write
    con = db.connect()
    present = {r["building_id"] for r in records}
    gone = [r[0] for r in con.execute("SELECT building_id FROM buildings") if r[0] not in present]
    ins, chg, same = db.upsert(con, records, "database build")
    if gone:
        con.executemany("INSERT INTO history VALUES (?,?,?,?,?,?,?)",
                        [(g, None, db.now(), "(row)", "present", "removed", "no longer in the sources") for g in gone])
        con.executemany("DELETE FROM buildings WHERE building_id = ?", [(g,) for g in gone])
    con.execute("DELETE FROM parts")
    for bid, ps in part_rows.items():
        con.executemany("INSERT INTO parts VALUES (?,?,?,?,?,?,?)",
                        [(bid, k, osm_id, shapely.to_wkb(poly), h, mn, src) for k, (osm_id, poly, h, mn, src) in enumerate(ps)])
    con.execute("DELETE FROM register_unmatched")
    con.executemany("INSERT OR REPLACE INTO register_unmatched VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", unmatched)
    con.execute("DELETE FROM qa_issues WHERE kind = 'duplicate_footprint'")
    con.executemany("INSERT OR REPLACE INTO qa_issues VALUES (?,?,?,?,?,?,?,?)",
                    [(f"DUP-{a.replace('/', '')}", None, None, "duplicate_footprint", "info", None, None,
                      f"{a} lies inside {b}; the smaller footprint was not used") for a, b in duplicates])
    # tiles
    stats = defaultdict(lambda: {"n": 0, "districts": Counter()})
    for rec in records:
        s = stats[rec["tile_id"]]
        s["n"] += 1
        s["districts"][rec["district_id"]] += 1
    old_tiles = {r["tile_id"]: dict(r) for r in con.execute("SELECT * FROM tiles")}
    for tid, s in stats.items():
        e, n = int(tid[1:5]) * 100.0, int(tid[7:11]) * 100.0
        o = old_tiles.get(tid, {})
        con.execute("INSERT OR REPLACE INTO tiles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (tid, e, n, json.dumps(dict(s["districts"]), ensure_ascii=False), s["n"], o.get("generated_count", 0),
                     o.get("verified_count", 0), 0, o.get("collision_count", 0), o.get("export_status", "pending"),
                     o.get("files"), o.get("bytes", 0), o.get("data_version"), o.get("morphology")))
    for tid in set(old_tiles) - set(stats):
        con.execute("DELETE FROM tiles WHERE tile_id = ?", [tid])
    # register rows without geometry, counted on the tile of their address point
    for r in con.execute("SELECT x, y FROM register_unmatched WHERE x IS NOT NULL").fetchall():
        te, tn = tile_of(r["x"], r["y"])
        con.execute("UPDATE tiles SET missing_count = missing_count + 1 WHERE tile_id = ?", [tile_id(te, tn)])
    # the data version only moves when a building was added, changed or removed
    version = db.now() if ins or chg or gone or not db.get_meta(con, "data_version") else db.get_meta(con, "data_version")
    db.set_meta(con, data_version=version, osm_timestamp=osm_time, osm_skipped=skipped,
                register_rows=len(rows), stores=len(stores), tile_size_m=TILE)
    con.commit()

    # independent check of the join: OSM building:levels (a mapper's count) against the register floor count
    check = {}
    for i, f in enumerate(footprints):
        pr, lv = m.primary(i), classify.osm_levels(f["tags"])
        if pr is None or not lv or not rows[pr[0]]["floors"]:
            continue
        c = check.setdefault(pr[1], {"compared": 0, "within_1_floor": 0, "equal": 0})
        d = abs(lv - rows[pr[0]]["floors"])
        c["compared"] += 1
        c["within_1_floor"] += d <= 1
        c["equal"] += d == 0
    for c in check.values():
        c["within_1_floor_share"] = round(c["within_1_floor"] / c["compared"], 3)
    if B.get("heritage_exclusion"):
        (OUT / "reports").mkdir(parents=True, exist_ok=True)
        (OUT / "reports" / "heritage_excluded.json").write_text(json.dumps(
            {"rule": B["heritage_exclusion"], "count": len(heritage_dropped), "buildings": heritage_dropped},
            indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {
        **({"heritage_excluded": len(heritage_dropped)} if B.get("heritage_exclusion") else {}),
        **({"hanok": hanok_stats} if hanok_stats is not None else {}),
        "road_clearance": moved,
        "extra_sources": extra_stats,
        "match_check_against_osm_levels": check,
        "data_version": version, "buildings": len(records), "inserted": ins, "changed": chg, "unchanged": same, "removed": len(gone),
        "by_source_type": dict(Counter(r["source_type"] for r in records)),
        "by_confidence": dict(sorted(Counter(r["data_confidence"] for r in records).items())),
        "by_category": dict(Counter(r["building_category"] for r in records).most_common()),
        "floors_source": dict(Counter(r["floors_source"] for r in records).most_common()),
        "height_source": dict(Counter(r["height_source"] for r in records).most_common()),
        "by_district": dict(Counter(r["district_id"] for r in records).most_common()),
        "match_kind": dict(Counter(m.kind_of.values())),
        "register_rows_main": sum(1 for r in rows if r["main"]), "register_rows_matched": len(m.fp_of),
        "register_rows_estimated_footprint": len(estimated), "register_rows_without_geometry": len(unmatched),
        "register_rows_located_outside_area": outside_area,
        "register_without_geometry_reason": dict(Counter(u[9] for u in unmatched)),
        "parts": sum(len(v) for v in part_rows.values()), "buildings_with_parts": len(part_rows),
        "duplicates_dropped": len(duplicates), "tiles": len(stats),
        "footprint_area_km2": round(sum(r["footprint_area"] for r in records) / 1e6, 3),
    }
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "reports" / "database.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
