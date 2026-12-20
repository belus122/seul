"""Footprints and attributes beyond OpenStreetMap and the register, for districts where OSM has drawn only part
of the buildings. Used only when the district configuration names the sources (keys "clsm", "survey2018",
"elevators", "grounds", "renewal_guard"); a district without them is built exactly as before.

    CLSM            imagery-derived footprints (Zenodo 10.5281/zenodo.8174931). A polygon is added where OSM has no
                    building. Outline: detected, not surveyed. No attributes.
    survey 2018     Seoul's 2018 building inventory (OA-15944): centroid, footprint area, floors, name.
                    (1) floors / name for footprints with no register row,
                    (2) where no source has a footprint: a rectangle of the surveyed area at the surveyed centroid,
                        turned like the nearest drawn building, trimmed where it would run into a neighbour.
    lift list       road address -> coordinate of buildings with lifts: more anchors for the register join.

Both extra footprint sources are older than today's city. Sites rebuilt since are left out: OSM construction
sites, and the surroundings of high-rise buildings whose register row was approved in renewal_guard.since_year or
later. What is real and what is estimated stays visible per building:

    source_type     osm_footprint | clsm_footprint | survey_point | register_point
    floors_source   ... | survey_2018
    usage_source    ... | inferred (from the building name, floor count and size)
"""
import json
import re

import numpy as np
import shapely
import shapely.affinity

from stg.config import ROOT

from . import classify, match, roads, sources
from .config import B

ID_LETTER = {"way": "W", "relation": "R", "clsm": "C", "survey": "S"}
CLSM_REF = "CLSM East Asian buildings, Zenodo 10.5281/zenodo.8174931 (CC BY 4.0)"
SURVEY_REF = "서울시 건물 태양에너지 등급도 2018 (서울 열린데이터광장 OA-15944)"


def enabled():
    return bool(B.get("clsm") or B.get("survey2018"))


def kind_of(footprint):
    return footprint["osm"].split("/")[0]


def orientation(poly):
    """Direction of the long side of the minimum rotated rectangle, degrees from east, in [0, 180)."""
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    e = c[1:3] - c[0:2]
    v = e[0] if np.hypot(*e[0]) >= np.hypot(*e[1]) else e[1]
    return float(np.degrees(np.arctan2(v[1], v[0])) % 180.0)


def construction_sites():
    """Polygons OSM marks as under construction (landuse=construction, closed ways with a construction=* key)."""
    cfg = B.get("grounds")
    if not cfg:
        return []
    data = json.loads((ROOT / cfg["file"]).read_text(encoding="utf-8"))
    out = []
    for el in data["elements"]:
        t = el.get("tags", {})
        if t.get("landuse") != "construction" and not ("construction" in t and "highway" not in t):
            continue
        poly = sources._largest_polygon(sources._way_polygon(el) if el["type"] == "way" else
                                        sources._relation_polygon(el) if el["type"] == "relation" else None)
        if poly is not None and poly.area > 200.0:
            out.append(poly)
    return out


def elevator_anchors():
    """Lift-list buildings shaped like store rows, so the register join can use their road address and position.
    They carry no lot and no floor text; the name is the building's."""
    if not B.get("elevators"):
        return []
    return [{"dong": "", "admin_dong": "", "lot": (0, 0), "road": e["road"], "road_no": e["road_no"], "bldg_mgmt_no": "",
             "name": e["name"], "floor": "", "category": "lift_list", "lonlat": e["lonlat"], "xy": e["xy"]}
            for e in sources.elevators()]


def _renewed(footprints, rows, stores, guard):
    """Area rebuilt since the extra sources were made: high-rise buildings approved in or after guard.since_year
    (buffered, gaps between the towers of one complex closed) and OSM construction sites."""
    zones = construction_sites()
    n_sites = len(zones)
    if guard:
        m = match.Matcher(footprints, rows, stores).run()
        new = []
        for i in range(len(footprints)):
            pr = m.primary(i)
            if pr is None:
                continue
            row = rows[pr[0]]
            if row["approved"][:4].isdigit() and int(row["approved"][:4]) >= guard["since_year"] and row["floors"] >= 10:
                new.append(footprints[i]["poly"].buffer(guard["buffer_m"]))
        if new:
            zones.append(shapely.unary_union(new).buffer(20.0).buffer(-20.0))
        n_new = len(new)
    else:
        n_new = 0
    zone = shapely.unary_union(zones) if zones else shapely.Polygon()
    return zone, {"construction_sites": n_sites, "new_highrise_buildings": n_new, "area_km2": round(zone.area / 1e6, 3)}


def _trim(poly, tree, polys, gap):
    """poly minus its neighbours (buffered by gap); the largest remaining piece, or None."""
    near = tree.query(poly.buffer(gap), predicate="intersects")
    if len(near):
        poly = poly.difference(shapely.unary_union([polys[int(k)] for k in near]).buffer(gap))
    return sources._largest_polygon(poly)


def _off_road(poly, occ, sidewalks=False):
    """poly minus the modelled carriageway (and, with 'sidewalks', the sidewalks) plus 0.6 m; the largest piece
    or None. For outlines that are detected or estimated: the road model says where the street is."""
    from rasterio import features
    from rasterio.transform import from_origin
    cell = roads.CELL
    x0, y0, x1, y1 = poly.bounds
    c0, c1 = int(np.floor((x0 - 1.0) / cell)), int(np.ceil((x1 + 1.0) / cell))
    r0, r1 = int(np.floor(-(y1 + 1.0) / cell)), int(np.ceil(-(y0 - 1.0) / cell))
    car, walk = occ.window(c0, r0, c1, r1)
    mask = (car | walk) if sidewalks else car
    if not mask.any():
        return poly
    tr = from_origin(c0 * cell, -r0 * cell, cell, cell)
    road = shapely.unary_union([shapely.geometry.shape(g) for g, _ in features.shapes(mask.astype(np.uint8), mask=mask, transform=tr)])
    if not road.intersects(poly):
        return poly
    return sources._largest_polygon(poly.difference(road.buffer(0.6)))


def extend(footprints, rows, stores):
    """OSM footprints + CLSM footprints + survey rectangles, each with its survey join. Returns (footprints, stats).

    Extra footprints look like OSM ones ({'osm', 'tags', 'poly', 'part'}) with 'osm' = 'clsm/<record>' or
    'survey/<row>'; every footprint that holds a survey point gets 'survey' = {name, floors, area, points}."""
    stats = {}
    occ = roads.Occupancy()
    # a site outline mapped as building=construction is not a building yet: it is not built, and it marks a rebuilt site
    sites = [f["poly"] for f in footprints if f["tags"].get("building") == "construction"]
    footprints = [f for f in footprints if f["tags"].get("building") != "construction"]
    renewed, stats["renewal_guard"] = _renewed(footprints, rows, stores, B.get("renewal_guard"))
    if sites:
        renewed = shapely.unary_union([renewed] + sites)
        stats["renewal_guard"]["osm_buildings_under_construction_left_out"] = len(sites)
    shapely.prepare(renewed)
    out = list(footprints)
    polys = [f["poly"] for f in out]

    # ---- CLSM polygons where OSM has no building
    if B.get("clsm"):
        cfg = B["clsm"]
        tree = shapely.STRtree(polys)
        c = {"read": 0, "added": 0, "on_osm_building": 0, "rebuilt_site": 0, "on_road": 0, "under_elevated_road": 0,
             "trimmed_at_road": 0, "too_small_after_trim": 0}
        cand = sorted(sources.clsm_footprints(), key=lambda f: -f["poly"].area)
        c["read"] = len(cand)
        added = []
        for f in cand:
            poly = f["poly"]
            if renewed.contains(poly.representative_point()):
                c["rebuilt_site"] += 1
                continue
            hit = tree.query(poly, predicate="intersects")
            over = sum(poly.intersection(polys[int(k)]).area for k in hit)
            if over >= cfg["max_osm_overlap"] * poly.area:
                c["on_osm_building"] += 1
                continue
            if len(hit):
                poly = _trim(poly, tree, polys, 0.3)
            if poly is None or poly.area < cfg["min_area_m2"]:
                c["too_small_after_trim"] += 1
                continue
            ov = occ.overlap(poly)
            if ov["deck_m2"] > max(2.0, 0.05 * poly.area):       # the viaduct itself, or something under it, seen from above
                c["under_elevated_road"] += 1
                continue
            if ov["carriageway_m2"] > cfg["max_road_share"] * poly.area:
                c["on_road"] += 1
                continue
            if ov["carriageway_m2"] > 0.0:
                cut = _off_road(poly, occ)
                if cut is None or cut.area < 0.7 * poly.area or cut.area < cfg["min_area_m2"]:
                    c["on_road"] += 1
                    continue
                poly = cut
                c["trimmed_at_road"] += 1
            added.append({"osm": f"clsm/{f['clsm']}", "tags": {}, "poly": poly, "part": False})
        # CLSM polygons that overlap each other: the larger stays (the list is sorted by area)
        if added:
            atree = shapely.STRtree([f["poly"] for f in added])
            a, b = atree.query([f["poly"] for f in added], predicate="intersects")
            drop = set()
            for i, j in zip(a, b):
                if i < j and i not in drop and added[i]["poly"].intersection(added[j]["poly"]).area > 0.1 * added[j]["poly"].area:
                    drop.add(int(j))
            c["overlapping_another_clsm"] = len(drop)
            added = [f for k, f in enumerate(added) if k not in drop]
        c["added"] = len(added)
        out += added
        polys = [f["poly"] for f in out]
        stats["clsm"] = c

    # ---- survey 2018: join to the footprints, rectangles where there is none
    if B.get("survey2018"):
        cfg = B["survey2018"]
        pts = sources.survey_points()
        tree = shapely.STRtree(polys)
        geom = shapely.points([p["xy"] for p in pts])
        pi, fi = tree.query(geom, predicate="intersects")
        inside = {}
        for p, f in zip(pi, fi):
            inside.setdefault(int(f), []).append(int(p))
        for f, plist in inside.items():
            best = max(plist, key=lambda k: (pts[k]["floors"] > 0, pts[k]["area"]))
            out[f]["survey"] = dict(pts[best], points=len(plist), area_sum=round(sum(pts[k]["area"] for k in plist), 1))
        s = {"points": len(pts), "inside_a_footprint": len(set(pi.tolist())), "footprints_with_a_point": len(inside),
             "rectangles": 0, "no_floor_count_or_small": 0, "represented_nearby": 0, "rebuilt_site": 0,
             "no_room": 0, "on_road": 0, "under_elevated_road": 0, "trimmed_at_road": 0}
        taken = set(pi.tolist())
        near_i = tree.query_nearest(geom, max_distance=cfg["represented_within_m"])     # (2, n): point, footprint
        taken_near = set(near_i[0].tolist())
        order = sorted((k for k in range(len(pts)) if k not in taken), key=lambda k: -pts[k]["area"])
        rects, rect_tree_polys = [], []
        for k in order:
            p = pts[k]
            # optional (config survey2018.unknown_floors, 금천구): a surveyed building without a floor count still
            # gets its rectangle; its floors then come from the register join or the neighbours (labelled as such)
            if (p["floors"] < 1 and not cfg.get("unknown_floors")) or p["area"] < cfg["min_area_m2"]:
                s["no_floor_count_or_small"] += 1
                continue
            if k in taken_near:
                s["represented_nearby"] += 1
                continue
            pt = geom[k]
            if renewed.contains(pt):
                s["rebuilt_site"] += 1
                continue
            x, y = p["xy"]
            near = tree.query_nearest(pt, max_distance=80.0)
            ang = orientation(polys[int(near[0])]) if len(near) else 0.0
            w = np.sqrt(p["area"] * 1.3)
            d = p["area"] / w
            rect = shapely.affinity.rotate(shapely.box(x - w / 2, y - d / 2, x + w / 2, y + d / 2), ang, origin=(x, y))
            full = rect.area
            rect = _trim(rect, tree, polys, 0.8)
            if rect is not None and rect_tree_polys:
                for q in rect_tree_polys[-400:]:                       # earlier rectangles (sorted by area, mostly local)
                    if rect.intersects(q):
                        rect = sources._largest_polygon(rect.difference(q.buffer(0.8)))
                        if rect is None:
                            break
            if rect is None or rect.area < cfg["min_kept_share"] * full or not rect.contains(pt):
                s["no_room"] += 1
                continue
            ov = occ.overlap(rect)
            if ov["deck_m2"] > max(2.0, 0.05 * rect.area):
                s["under_elevated_road"] += 1
                continue
            if ov["carriageway_m2"] > 0.0 or ov["sidewalk_m2"] > 0.0:    # the rectangle's shape is a guess: the street wins
                cut = _off_road(rect, occ, sidewalks=True)
                if cut is None or cut.area < cfg["min_kept_share"] * full:
                    s["on_road"] += 1
                    continue
                rect = cut
                s["trimmed_at_road"] += 1
            rect = shapely.geometry.polygon.orient(rect)
            rects.append({"osm": f"survey/{k}", "tags": {}, "poly": rect, "part": False,
                          "survey": dict(p, points=1, area_sum=p["area"])})
            rect_tree_polys.append(rect)
        # rectangles were only compared with the last 400 before them: settle any remaining overlaps exactly
        if rects:
            rtree = shapely.STRtree([r["poly"] for r in rects])
            a, b = rtree.query([r["poly"] for r in rects], predicate="intersects")
            drop = set()
            for i, j in zip(a, b):
                if i < j and i not in drop and j not in drop and rects[i]["poly"].intersection(rects[j]["poly"]).area > 1.0:
                    drop.add(int(j))
            s["no_room"] += len(drop)
            rects = [r for k, r in enumerate(rects) if k not in drop]
        s["rectangles"] = len(rects)
        out += rects
        stats["survey2018"] = s
    return out, stats


_NAME_RULES = [
    (r"비닐하우스|온실|화원|농원|화훼", "greenhouse"), (r"주유소|충전소", "gas_station"), (r"주차", "parking"),
    (r"교회|성당|사찰|선원|교당|법당|수도원|성전", "religious"), (r"어린이집|경로당|주민센터|파출소|지구대|소방|우체국|구청|도서관|복지관|보건", "public"),
    (r"초등학교|중학교|고등학교|대학|유치원|학원|교육원|연수원|연구소|연구원", "school"), (r"병원|요양", "hospital"),
    (r"호텔|모텔|여관|게스트하우스", "hotel"), (r"오피스텔", "officetel"), (r"창고|공장|물류", "industrial"),
    (r"아파트|APT|apt", "apartment"),
    (r"빌라|연립|다세대|맨션|하이츠|빌리지|타운|하우스|주택|원룸|빌$|\d+동$", "villa"),
    (r"빌딩|타워|프라자|플라자|센터|상가|마트|은행|B/D|bldg|BD$|사옥", "commercial"),
]


def infer_category(name, floors, area):
    """Category of a building known only by name, floor count and footprint area. An estimate, recorded as such."""
    n = name or ""
    for pattern, cat in _NAME_RULES:
        if re.search(pattern, n):
            if cat == "apartment" and floors and floors < 5:
                return "villa"
            if cat == "villa" and floors and floors >= 7:
                return "apartment"
            if cat == "commercial" and floors and floors >= 12:
                return "office_tower"
            if cat == "commercial" and floors and floors >= 6 and re.search(r"빌딩|타워|사옥|B/D|BD$", n):
                return "office"
            return cat
    if not floors:
        return "shed" if area < 40 else "villa" if area < 260 else "commercial"
    if floors == 1:
        return "shed" if area < 45 else "house" if area < 160 else "commercial"
    if floors == 2:
        return "house" if area < 200 else "commercial"
    if floors <= 5:
        return "villa" if area < 330 else "commercial"
    return "commercial" if area < 900 else "office"


def apply(records, footprints, rows=None, m=None):
    """Second half, after the register join: label the extra footprints, take floors / names from the survey
    where the register and OSM gave none, and replace size-only category guesses by name-based ones.
    'records' are the dicts build_building_db made for 'footprints', in the same order. Returns statistics."""
    st = {"floors_from_survey": 0, "names_from_survey": 0, "category_from_name": 0, "survey_floors_not_used_footprint_much_larger": 0}
    for rec, f in zip(records, footprints):
        kind, ref, sv = kind_of(f), rec["_ref"], f.get("survey")
        if kind == "clsm":
            ref.pop("osm", None)
            ref.pop("osm_timestamp", None)
            ref.update(clsm_record=int(f["osm"].split("/")[1]), footprint_source=CLSM_REF)
            rec["source_type"] = "clsm_footprint"
            if rec["data_confidence"] == "A":
                rec["data_confidence"] = "B"                      # A needs a mapped outline
        elif kind == "survey":
            ref.pop("osm", None)
            ref.pop("osm_timestamp", None)
            ref.update(footprint_source=SURVEY_REF + ": 조사 면적의 사각형을 조사 중심점에 세움 (추정 외곽)")
            rec.update(source_type="survey_point", geometry_type="estimated_footprint", data_confidence="D")
        if sv:
            ref["survey2018"] = {"name": sv["name"] or None, "floors": sv["floors"], "area_m2": sv["area"], "points": sv["points"]}
            if not rec.get("building_name") and sv["name"]:
                rec["building_name"] = sv["name"]
                st["names_from_survey"] += 1
        if rec["usage_source"] == "inferred":
            floors = rec["above_ground_floors"] or (sv["floors"] if sv else 0)
            cat = infer_category(rec.get("building_name"), floors, rec["footprint_area"])
            if cat != rec["building_category"]:
                rec["building_category"] = cat
                st["category_from_name"] += 1
                if rec["above_ground_floors"] and rec["height_source"] == "from_floors":
                    rec["building_height"] = classify.height_from(cat, rec["above_ground_floors"])
        if sv and sv["floors"] > 0 and not rec["above_ground_floors"] and rec["footprint_area"] > 2.0 * sv["area_sum"]:
            # the surveyed buildings cover less than half of this footprint (a podium, a merged block, a site
            # outline): their floor count does not describe it
            st["survey_floors_not_used_footprint_much_larger"] += 1
        elif sv and sv["floors"] > 0 and not rec["above_ground_floors"]:
            cat = rec["building_category"]
            rec.update(above_ground_floors=sv["floors"], floors_source="survey_2018",
                       building_height=classify.height_from(cat, sv["floors"]), height_source="from_floors")
            if rec["data_confidence"] == "C":
                rec["data_confidence"] = "B"
            st["floors_from_survey"] += 1
    # independent check of the survey floor counts: against the register, on address-matched OSM footprints
    if rows is not None and m is not None:
        chk = {"compared": 0, "within_1_floor": 0, "equal": 0}
        for i, f in enumerate(footprints):
            pr, sv = m.primary(i), f.get("survey")
            if pr is None or pr[1] != "address" or not sv or sv["floors"] <= 0 or sv["points"] != 1 or not rows[pr[0]]["floors"]:
                continue
            d = abs(sv["floors"] - rows[pr[0]]["floors"])
            chk["compared"] += 1
            chk["within_1_floor"] += d <= 1
            chk["equal"] += d == 0
        if chk["compared"]:
            chk["within_1_floor_share"] = round(chk["within_1_floor"] / chk["compared"], 3)
        st["survey_floors_against_register"] = chk
    return st
