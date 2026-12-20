"""Validate the heritage layer against its sources and the terrain / road layers.

Run: python -I scripts/validate_heritage.py
Reads output/heritage/ and writes output/heritage/reports/validation.json; writes each item's result into the
'verification' field of output/heritage/registry.json.

Checks
  1 location     official point vs the modelled footprint / boundary (inside, or distance in m)
  2 site size    OSM boundary area vs the official area (국가유산청 ccbaQuan)
  3 typology     roof forms and model kinds per category (distinct archetypes, not one template)
  4 terrain      every modelled feature reaches the master terrain (no floating models)
  5 roads        heritage footprints crossed by drivable OSM roads (should be none); road_overlap: footprints
                 against the road meshes as built, at the same height (records with ids), modelled buildings
                 lying on each other, timber models over 30 m
  6 files        every GLB parses, indices in range, every referenced texture exists; triangles per tile
  7 budget       triangles drawn around the densest point with the web LOD distances (tablet budget)
  8 layers       present-day layer vs historical layer (lost structures carry no geometry)
  9 estimates    every value that is an estimate, by kind
"""
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import shapely  # noqa: E402

from stg.config import E0, N0, ROOT  # noqa: E402
from shg import terrain  # noqa: E402
from shg.config import OUT  # noqa: E402
from shg.sites import World, largest  # noqa: E402

TABLET_BUDGET = 1_500_000


def read_glb(path):
    raw = path.read_bytes()
    magic, ver, total = struct.unpack("<4sII", raw[:12])
    assert magic == b"glTF" and ver == 2 and total == len(raw), f"{path.name}: bad container"
    jl = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20:20 + jl])
    binary = raw[20 + jl + 8:]
    return doc, binary


def accessor(doc, binary, i):
    a = doc["accessors"][i]
    bv = doc["bufferViews"][a["bufferView"]]
    comp = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5120: np.int8}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    stride = bv.get("byteStride")
    item = np.dtype(comp).itemsize * n
    off = bv.get("byteOffset", 0)
    if stride and stride != item:
        width = stride // np.dtype(comp).itemsize
        arr = np.frombuffer(binary, comp, a["count"] * width, off).reshape(-1, width)[:, :n]
    else:
        arr = np.frombuffer(binary, comp, a["count"] * n, off).reshape(-1, n)
    return arr


ROAD_SURFACE = ("asphalt", "asphalt_tunnel", "marking_white", "marking_yellow", "kerb", "sidewalk", "verge", "concrete",
                "concrete_dark")
CARRIAGEWAY = ("asphalt", "asphalt_tunnel", "marking_white", "marking_yellow")


def road_overlap():
    """Buildings against the road model as built (data/roads/tiles LOD 0 meshes), not against centrelines: a
    road surface triangle collides when it overlaps a building's footprint (output/heritage/footprints.json,
    shrunk 0.3 m) and its height lies inside the model's vertical extent (base - 3 m .. top), so a deck above
    the roof or a tunnel below is not a collision. Also: modelled buildings lying on each other, and timber
    models taller than 30 m. One record per finding: id, object, type, problem, position, road, building, stage."""
    from srg.palette import MATERIAL_NAMES
    fp_path, tiles_dir = OUT / "footprints.json", ROOT / "data" / "roads" / "tiles"
    if not fp_path.exists() or not (tiles_dir / "index.json").exists():
        return dict(note="footprints.json or road tiles not found")
    fp = json.loads(fp_path.read_text(encoding="utf-8"))
    blds = [dict(b, geom=shapely.Polygon(b["ring"], b.get("holes", [])).buffer(0)) for b in fp["buildings"]]
    names = np.array(MATERIAL_NAMES)
    surface = np.isin(names, ROAD_SURFACE)
    ways = road_ways()
    records, by_tile = [], defaultdict(list)
    for b in blds:
        x0, y0, x1, y1 = b["geom"].bounds
        for tx in range(int(x0 // 2000), int(x1 // 2000) + 1):
            for ty in range(int(y0 // 2000), int(y1 // 2000) + 1):
                by_tile[(tx * 2, ty * 2)].append(b)
    for (te, tn), bs in sorted(by_tile.items()):
        path = tiles_dir / f"E{te}_N{tn}_lod0.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            v, t, mat = z["v"].astype(np.float64), z["t"], z["mat"]
        keep = surface[mat]
        t, mat = t[keep], mat[keep]
        tri = v[t][:, :, :2] + [te * 1000.0, tn * 1000.0]
        tz = v[t][:, :, 2].mean(1)
        lo, hi = tri.min(1), tri.max(1)
        for b in bs:
            g = b["geom"].buffer(-0.3)
            if g.is_empty:
                continue
            gx0, gy0, gx1, gy1 = g.bounds
            sel = np.flatnonzero((hi[:, 0] >= gx0) & (lo[:, 0] <= gx1) & (hi[:, 1] >= gy0) & (lo[:, 1] <= gy1)
                                 & (tz >= b["base_m"] - 3.0) & (tz <= b["top_m"]))
            if not len(sel):
                continue
            inter = shapely.intersection(shapely.polygons(tri[sel]), g)
            area = shapely.area(inter)
            ok = area > 1e-3
            if not ok.any():
                continue
            by_mat = defaultdict(float)
            for name, a in zip(names[mat[sel[ok]]], area[ok]):
                by_mat[str(name)] += float(a)
            carriage = sum(a for k, a in by_mat.items() if k in CARRIAGEWAY)
            p = shapely.unary_union(inter[ok]).representative_point()
            road = ways(p) if ways else None
            records.append(dict(object=b["key"], object_type=b["kind"], item=b["item"], building=b["osm"], name=b["name"],
                                problem="building_on_carriageway" if carriage >= 0.5 else "building_on_roadside",
                                overlap_m2=round(sum(by_mat.values()), 2), carriageway_m2=round(carriage, 2),
                                materials={k: round(a, 2) for k, a in sorted(by_mat.items(), key=lambda kv: -kv[1])},
                                easting=round(p.x, 1), northing=round(p.y, 1),
                                world=[round(p.x - E0, 1), round(float(tz[sel[ok]].mean()), 1), round(-(p.y - N0), 1)],
                                road=road, stage="road layer (srg): carriageway from centreline + standard width"
                                if carriage >= 0.5 else "road layer (srg): sidewalk / verge beside the carriageway",
                                fixed=False))
    # buildings on each other: two modelled footprints sharing more than 1 m2 and 10 % of the smaller one
    tree = shapely.STRtree([b["geom"] for b in blds])
    a_i, b_i = tree.query([b["geom"] for b in blds], predicate="intersects")
    pairs = []
    for i, j in zip(a_i, b_i):
        if i >= j:
            continue
        shared = blds[i]["geom"].intersection(blds[j]["geom"]).area
        small = min(blds[i]["geom"].area, blds[j]["geom"].area)
        if shared > 1.0 and shared > 0.1 * small:
            p = blds[i]["geom"].intersection(blds[j]["geom"]).representative_point()
            pairs.append(dict(objects=[blds[i]["key"], blds[j]["key"]], shared_m2=round(shared, 1),
                              share_of_smaller=round(shared / small, 2), easting=round(p.x, 1), northing=round(p.y, 1)))
    tall = [dict(object=b["key"], name=b["name"], height_m=round(b["top_m"] - b["base_m"], 1)) for b in blds
            if b["kind"] == "timber" and b["top_m"] - b["base_m"] > 30.0]
    records.sort(key=lambda r: (r["problem"] != "building_on_carriageway", -r["overlap_m2"]))
    for k, r in enumerate(records):
        r["id"] = f"B{k + 1:04d}"
    return dict(buildings=len(blds), excluded_outlines=fp.get("excluded", []),
                on_carriageway=sum(r["problem"] == "building_on_carriageway" for r in records),
                on_roadside=sum(r["problem"] == "building_on_roadside" for r in records),
                overlap_m2=round(sum(r["overlap_m2"] for r in records), 1), records=records,
                buildings_on_each_other=dict(count=len(pairs), pairs=sorted(pairs, key=lambda q: -q["shared_m2"])[:50]),
                timber_over_30m=tall,
                rule="road surface triangles (LOD 0 tiles as built) inside the footprint shrunk 0.3 m and inside the "
                     "model's height range (base - 3 m .. top)")


def road_ways():
    """Nearest mapped road (OSM way id, class, name) to a point, from the OSM road extract."""
    path = ROOT / "data" / "raw" / "roads" / "osm_roads.geojson"
    if not path.exists():
        return None
    from stg.coords import lonlat_to_tm
    lines, props = [], []
    for ft in json.loads(path.read_text(encoding="utf-8"))["features"]:
        c = np.array(ft["geometry"]["coordinates"])
        pr = ft.get("properties", {})
        if c.ndim != 2 or pr.get("highway") in ("footway", "path", "steps", "pedestrian", "cycleway", "corridor", None):
            continue
        e, n = lonlat_to_tm(c[:, 0], c[:, 1])
        lines.append(shapely.LineString(np.column_stack([e, n])))
        props.append(dict(way=pr.get("osm_id"), highway=pr.get("highway"), name=pr.get("name")))
    tree = shapely.STRtree(lines)
    return lambda p: props[int(tree.nearest(p))]


def main():
    reg = json.loads((OUT / "registry.json").read_text(encoding="utf-8"))
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    items = {r["id"]: r for r in reg["items"]}
    out = {}
    flags = defaultdict(list)

    # ---------------------------------------------------------------- 1 location
    world = World()
    loc = []
    for r in reg["items"]:
        if r["model"]["status"] != "modelled" or not r["tm"]:
            continue
        p = shapely.Point(r["tm"][0] - E0, r["tm"][1] - N0)
        geom, what = None, None
        if r["match"]["osm"] and r["match"]["osm"] in world.f:
            geom, what = largest(world.f[r["match"]["osm"]].geom), "own footprint"
        elif r["boundary"]:
            ring = np.array(r["boundary"]["lonlat"])
            from stg.coords import lonlat_to_tm
            e, n = lonlat_to_tm(ring[:, 0], ring[:, 1])
            geom, what = shapely.Polygon(np.column_stack([e - E0, n - N0])).buffer(0), "site boundary"
        if geom is None:
            continue
        d = float(geom.distance(p))
        loc.append(dict(id=r["id"], name=r["name"], against=what, inside=d == 0, distance_m=round(d, 1)))
        if d > 30:
            flags[r["id"]].append(f"official point {d:.0f} m from the {what}")
    out["location"] = dict(checked=len(loc), inside=sum(1 for x in loc if x["inside"]),
                           within_10m=sum(1 for x in loc if x["distance_m"] <= 10),
                           over_30m=[x for x in loc if x["distance_m"] > 30], detail=loc)

    # ---------------------------------------------------------------- 2 site size
    size = []
    for r in reg["items"]:
        b = r.get("boundary")
        if b and b.get("official_area_m2"):
            ratio = b["area_m2"] / b["official_area_m2"]
            size.append(dict(id=r["id"], name=r["name"], osm_m2=round(b["area_m2"]), official_m2=round(b["official_area_m2"]),
                             ratio=round(ratio, 3), source=b["source"]))
            if not 0.6 <= ratio <= 1.6:
                flags[r["id"]].append(f"boundary area {ratio:.2f} x official")
    out["site_size"] = dict(checked=len(size), within_0_6_1_6=sum(1 for s in size if 0.6 <= s["ratio"] <= 1.6), detail=size)

    # ---------------------------------------------------------------- 3 typology + 9 estimates
    kinds = Counter()
    roofs = defaultdict(Counter)
    estimates = Counter()
    for site in man["sites"]:
        sj = json.loads((OUT / "sites" / f"{site['code']}.json").read_text(encoding="utf-8"))
        for key, f in sj["features"].items():
            kinds[f.get("kind")] += 1
            m = f.get("model") or {}
            if f.get("kind") == "timber":
                if m.get("plan") == "wings":
                    for w in m.get("wings", []):
                        roofs[site["category"]][w.get("roof")] += 1
                else:
                    roofs[site["category"]][m.get("roof")] += 1
                for k, v in (f.get("sources") or {}).items():
                    estimates[f"timber.{k}: " + ("official" if v.startswith("official") else "config" if v.startswith("config")
                                                 else "osm" if v.startswith("osm") else "estimate")] += 1
                estimates["timber.dimensions (overhang, column height, platform): estimate"] += 1
            elif f.get("kind") in ("modern", "context"):
                for k, v in ((m.get("sources") or {})).items():
                    estimates[f"modern.{k}: {v}"] += 1
            elif m.get("estimated") or any(isinstance(x, dict) and x.get("estimated") for x in f.get("mounds", []) or []):
                estimates[f"{f.get('kind')}: estimate"] += 1
    out["typology"] = dict(feature_kinds=dict(kinds), roof_forms_by_category={k: dict(v) for k, v in roofs.items()})
    out["estimates"] = dict(estimates)

    # ---------------------------------------------------------------- 4 terrain + 6 files
    tex_dir = OUT / "textures"
    missing_tex = set()
    floating, grounded, checked_f = [], 0, 0
    tri_tile = []
    errors = []
    for lod in (0, 1, 2):
        for path in sorted((OUT / "tiles" / f"lod{lod}").glob("*.glb")):
            try:
                doc, binary = read_glb(path)
            except AssertionError as e:
                errors.append(str(e))
                continue
            for img in doc.get("images", []):
                if not (path.parent / img["uri"]).resolve().exists():
                    missing_tex.add(img["uri"])
            node = doc["nodes"][0]
            tr = np.array(node["translation"])
            feats = node["extras"]["features"]
            ntri = 0
            per_feat_min = {}
            for prim in doc["meshes"][0]["primitives"]:
                pos = accessor(doc, binary, prim["attributes"]["POSITION"]).astype(np.float64) + tr
                idx = accessor(doc, binary, prim["indices"]).ravel()
                if idx.max() >= len(pos):
                    errors.append(f"{path.name}: index out of range")
                ntri += len(idx) // 3
                if lod == 0:
                    fid = accessor(doc, binary, prim["attributes"]["_FEATURE_ID"]).ravel()
                    for f in np.unique(fid):
                        sel = pos[fid == f]
                        k = int(np.argmin(sel[:, 1]))
                        if f not in per_feat_min or sel[k, 1] < per_feat_min[f][1]:
                            per_feat_min[f] = sel[k]
            tri_tile.append((lod, path.stem, ntri))
            if lod == 0:
                for f, p in per_feat_min.items():
                    meta = feats[int(f)]
                    g = float(terrain.ground(p[0], -p[2]))
                    if not np.isfinite(g):
                        continue
                    checked_f += 1
                    if p[1] - g > 0.5:
                        floating.append(dict(tile=path.stem, feature=meta.get("name") or meta.get("kind"), item=meta.get("item"),
                                             gap_m=round(p[1] - g, 2)))
                    else:
                        grounded += 1
    out["terrain"] = dict(features_checked=checked_f, grounded=grounded, floating=floating[:50], floating_count=len(floating),
                          rule="lowest vertex of each feature at most 0.5 m above the master terrain")
    for fl in floating:
        flags[fl["item"]].append(f"{fl['feature']} floats {fl['gap_m']} m")
    by_lod = defaultdict(list)
    for lod, name, n in tri_tile:
        by_lod[lod].append(n)
    out["files"] = dict(errors=errors, missing_textures=sorted(missing_tex),
                        tiles={str(l): dict(count=len(v), max_triangles=int(max(v)), mean_triangles=int(np.mean(v)), total=int(sum(v)))
                               for l, v in by_lod.items()},
                        props=sorted(p.name for p in (OUT / "props").glob("*.glb")))

    # ---------------------------------------------------------------- 5 roads
    out["road_overlap"] = road_overlap()
    for r in out["road_overlap"].get("records", []):
        flags[r["item"]].append(f"{r['building']} {r['problem']} {r['overlap_m2']} m2")
    roads_path = ROOT / "data" / "raw" / "roads" / "osm_roads.geojson"
    conflicts = []
    if roads_path.exists():
        gj = json.loads(roads_path.read_text(encoding="utf-8"))
        drivable = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "motorway_link",
                    "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
        from stg.coords import lonlat_to_tm
        lines = []
        for ft in gj["features"]:
            pr = ft.get("properties", {})
            if pr.get("highway") not in drivable or pr.get("tunnel") in ("yes", "building_passage") or pr.get("bridge") == "yes" \
                    or pr.get("layer") not in (None, "0"):
                continue
            c = np.array(ft["geometry"]["coordinates"])
            if c.ndim != 2:
                continue
            e, n = lonlat_to_tm(c[:, 0], c[:, 1])
            lines.append((shapely.LineString(np.column_stack([e - E0, n - N0])), pr.get("highway"), pr.get("name")))
        tree = shapely.STRtree([l[0] for l in lines])
        modelled = set()
        for site in man["sites"]:
            sj = json.loads((OUT / "sites" / f"{site['code']}.json").read_text(encoding="utf-8"))
            for f in sj["features"].values():
                if f.get("osm") and f.get("kind") in ("timber", "modern", "arch", "pit_house"):
                    modelled.add(f["osm"])
        for ref in modelled:
            if ref not in world.f:
                continue
            g = largest(world.f[ref].geom).buffer(-0.5)
            for i in tree.query(g, predicate="intersects"):
                conflicts.append(dict(osm=ref, name=world.f[ref].name, road=lines[i][2], highway=lines[i][1]))
        out["roads"] = dict(buildings_checked=len(modelled), crossed_by_drivable_road=conflicts,
                            rule="footprint (shrunk 0.5 m) intersected by a surface-level drivable OSM road centreline")
    else:
        out["roads"] = dict(note="road data not found")

    # ---------------------------------------------------------------- 7 budget
    tiles = man["tiles"]
    centres = np.array([[t["x"] + man["tile_size_m"] / 2, t["z"] + man["tile_size_m"] / 2] for t in tiles])
    tri = {(t["id"], int(l)): n for t in tiles for l, n in t.get("triangles", {}).items()}
    d0, d1, d2 = man["lod_distances_m"]
    worst = (0, None)
    for c in centres:
        dist = np.maximum(np.abs(centres - c) - man["tile_size_m"] / 2, 0)
        dist = np.hypot(dist[:, 0], dist[:, 1])
        total = 0
        for t, d in zip(tiles, dist):
            lod = 0 if d < d0 else 1 if d < d1 else 2 if d < d2 else None
            if lod is None:
                continue
            avail = [l for l in t["lods"] if l >= lod] or t["lods"][-1:]
            if avail:
                total += tri.get((t["id"], avail[0]), 0)
        if total > worst[0]:
            worst = (total, c)
    out["budget"] = dict(worst_case_triangles=int(worst[0]), at_world_xz=[round(float(x), 1) for x in worst[1]] if worst[1] is not None else None,
                         tablet_budget=TABLET_BUDGET, within_budget=worst[0] <= TABLET_BUDGET,
                         note="Heritage geometry only, all tiles in range drawn (before frustum culling). Instanced trees/sculptures not included.")

    # ---------------------------------------------------------------- 8 layers
    hist = reg.get("historical", [])
    out["layers"] = dict(present_day="all modelled geometry (현재 보존·복원 상태, as mapped in OSM)",
                         historical=[dict(id=h["id"], name=h["name"], located=h["world"] is not None,
                                          location_source=h["location_source"], geometry=False) for h in hist])

    # ---------------------------------------------------------------- registry summary + write-back
    cat = Counter((r["category"], r["model"]["status"]) for r in reg["items"])
    out["registry"] = dict(items=len(reg["items"]), by_category_status={f"{a}/{b}": n for (a, b), n in sorted(cat.items())})
    for r in reg["items"]:
        if r["model"]["status"] == "modelled":
            r["verification"] = "auto checks passed" if not flags.get(r["id"]) else "flagged: " + "; ".join(flags[r["id"]][:4])
        elif r["model"]["status"] == "marker_only":
            r["verification"] = "location from official record (not checked against geometry)"
        else:
            r["verification"] = "no official coordinates"
    (OUT / "registry.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "reports").mkdir(exist_ok=True)
    (OUT / "reports" / "validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {
        "location": {k: out["location"][k] for k in ("checked", "inside", "within_10m")} | {"over_30m": len(out["location"]["over_30m"])},
        "site_size": {k: out["site_size"][k] for k in ("checked", "within_0_6_1_6")},
        "terrain": {k: out["terrain"][k] for k in ("features_checked", "grounded", "floating_count")},
        "roads_conflicts": len(out["roads"].get("crossed_by_drivable_road", [])),
        "files": {"errors": len(errors), "missing_textures": len(missing_tex), "tiles": out["files"]["tiles"]},
        "budget": {k: out["budget"][k] for k in ("worst_case_triangles", "within_budget")},
        "feature_kinds": dict(kinds),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
