"""Generate building tiles from the database: GLB per 500 m tile (lod0, lod1), merged far tiles (2 km), per-tile
attribute and collision files, shared textures and the web manifest.

Run: python -I scripts/build_buildings.py                    every tile
     python -I scripts/build_buildings.py --site station     one test site (config/buildings.json "sites")
     python -I scripts/build_buildings.py --tiles E2020_N5440,E2025_N5440
     python -I scripts/build_buildings.py --buildings GN-W74056379    the tiles that hold these buildings

Only the named tiles (and the far tiles above them) are rewritten; the manifest always lists every tile that has
files. Output: output/buildings/{textures, tiles/lod0, tiles/lod1, tiles/far, tiles/info, tiles/collision,
manifest.json}.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbg import classify, db, facade, generate, glb  # noqa: E402
from sbg.config import B, OUT, TILE, add_district_argument  # noqa: E402
from sbg.mesh import Soup  # noqa: E402
from stg.config import E0, N0, ROOT  # noqa: E402

FAR = float(B["lod"]["far_tile_m"])


def tile_corner(tid):
    return int(tid[1:5]) * 100.0, int(tid[7:11]) * 100.0


def far_id(e, n):
    return f"F{int(e // FAR * FAR / 1000):d}_{int(n // FAR * FAR / 1000):d}"


def info_record(b):
    ref = b["ref"]
    return {
        "name": b["building_name"], "category": classify.CATEGORY_KO.get(b["building_category"], b["building_category"]),
        "usage": b["building_usage"], "usage_source": b["usage_source"], "district": b["district_id"], "legal_dong": b["legal_dong"],
        "floors": b["above_ground_floors"], "floors_source": b["floors_source"], "basements": b["underground_floors"],
        "height_m": b["building_height"], "height_source": b["height_source"], "ground_m": b["ground_elevation"],
        "year": b["approved_year"], "roof": b["roof_type"], "roof_source": b["roof_source"], "area_m2": b["footprint_area"],
        "source_type": b["source_type"], "geometry": b["geometry_type"], "style": b["model_type"], "confidence": b["data_confidence"],
        "match": ref.get("match"), "address": ref.get("register_address"), "osm": ref.get("osm"), "landmark": b["landmark"],
        "retail_floors": b["retail_floors"], "collision": b["collision_status"],
        "moved": ref.get("displacement") if ref.get("displacement", {}).get("distance_m") else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--tiles")
    ap.add_argument("--buildings")
    add_district_argument(ap)
    args = ap.parse_args()
    t0 = time.time()
    con = db.connect()
    all_tiles = [r["tile_id"] for r in con.execute("SELECT tile_id FROM tiles ORDER BY tile_id")]
    if args.site:
        x0, y0, x1, y1 = B["sites"][args.site]["bounds"]
        wanted = [t for t in all_tiles if x0 <= tile_corner(t)[0] < x1 and y0 <= tile_corner(t)[1] < y1]
    elif args.tiles:
        wanted = [t for t in args.tiles.split(",") if t in all_tiles]
    elif args.buildings:
        ids = args.buildings.split(",")
        wanted = sorted({r[0] for r in con.execute(
            f"SELECT tile_id FROM buildings WHERE building_id IN ({','.join('?' * len(ids))})", ids)})
    else:
        wanted = all_tiles
    tex_info = facade.write_all(OUT / "textures")
    if B.get("hanok"):          # hanok materials (sbg/hanok.py), only in districts that have hanok
        from sbg import hanok
        tex_info.update(hanok.write_textures(OUT / "textures"))
    for module in B.get("extra_textures", []):      # a district's own materials (optional): modules with write_textures()
        import importlib
        tex_info.update(importlib.import_module(module).write_textures(OUT / "textures"))
    materials = glb.material_table(tex_info)
    for name, m in B.get("materials", {}).items():      # untextured materials of a district's landmark models (optional)
        materials[name] = {"texture": None, "roughness": m["roughness"], "metalness": m["metalness"], "env": m.get("env", 0.0)}
    road = np.load(ROOT / "data" / "roads" / "tiles" / "model.npz")["xy"]
    ctx = generate.Context(tex_info, road)
    landmark_tint = {lm["key"]: lm.get("tint") for lm in B.get("landmarks", [])}
    for sub in ("lod0", "lod1", "far", "info", "collision"):
        (OUT / "tiles" / sub).mkdir(parents=True, exist_ok=True)
    version = db.get_meta(con, "data_version")
    totals = defaultdict(int)
    planter = None
    if B.get("trees") and B.get("grounds"):      # generic planting around the buildings (sbg/grounds.py), optional
        from sbg import grounds
        planter = grounds.Planter([b["poly"] for b in db.buildings(con)])
    for k, tid in enumerate(wanted):
        e, n = tile_corner(tid)
        builds = db.buildings(con, tile=tid)
        soups = (Soup(), Soup(), Soup())
        info, collision, features = {}, [], []
        z_lo, z_hi = 1e9, -1e9
        for fid, b in enumerate(builds):
            b["tint"] = landmark_tint.get(b["landmark"])
            parts = db.parts(con, b["building_id"]) if b["geometry_type"] == "parts" or b["geometry_type"].startswith("landmark:") else []
            tri = generate.build(b, parts, ctx, soups, fid, (e, n))
            features.append(b["building_id"])
            info[b["building_id"]] = info_record(b)
            ring = np.asarray(b["poly"].exterior.coords)[:-1]
            collision.append([b["building_id"], round(b["ground_min"], 2), round(b["ground_elevation"] + b["building_height"], 2),
                              np.round(np.column_stack([ring[:, 0] - E0, -(ring[:, 1] - N0)]), 2).ravel().tolist()])
            z_lo, z_hi = min(z_lo, b["ground_min"]), max(z_hi, b["ground_elevation"] + b["building_height"])
            con.execute("UPDATE buildings SET generation_status = ? WHERE building_id = ?",
                        (f"generated lod0 {tri[0]} lod1 {tri[1]} far {tri[2]} triangles", b["building_id"]))
        files, size = {}, 0
        if planter is not None:                              # tree rows for the instancer, not triangles
            rows = planter.rows(e, n)
            (OUT / "tiles" / "trees").mkdir(parents=True, exist_ok=True)
            (OUT / "tiles" / "trees" / f"{tid}.bin").write_bytes(rows.astype("<f4").tobytes())
            files["trees"] = len(rows)
            totals["trees"] += len(rows)
        for lod in (0, 1):
            path = OUT / "tiles" / f"lod{lod}" / f"{tid}.glb"
            tris, nbytes = glb.write(path, soups[lod].arrays(), (e - E0, n - N0), materials, "../../textures/", f"BLD_{tid}_lod{lod}",
                                     {"tile": tid, "lod": lod, "features": features, "data_version": version})
            files[f"lod{lod}"] = {"triangles": tris, "bytes": nbytes}
            size += nbytes
            totals[f"lod{lod}_triangles"] += tris
        (OUT / "tiles" / "info" / f"{tid}.json").write_text(json.dumps(info, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        (OUT / "tiles" / "collision" / f"{tid}.json").write_text(json.dumps(collision, separators=(",", ":")), encoding="utf-8")
        files.update(h_min=round(z_lo, 1), h_max=round(z_hi, 1))
        con.execute("UPDATE tiles SET generated_count = ?, export_status = 'exported', files = ?, bytes = ?, data_version = ? WHERE tile_id = ?",
                    (len(builds), json.dumps(files), size, version, tid))
        totals["buildings"] += len(builds)
        totals["bytes"] += size
        if (k + 1) % 10 == 0 or k + 1 == len(wanted):
            print(f"  {k + 1}/{len(wanted)} tiles, {totals['buildings']} buildings, {time.time() - t0:.0f} s", flush=True)
    con.commit()

    # ---- far tiles: every building of the 2 km cell, simplified, one mesh
    parents = defaultdict(list)
    for t in all_tiles:
        parents[far_id(*tile_corner(t))].append(t)
    touched = sorted({far_id(*tile_corner(t)) for t in wanted})
    far_meta = db.get_meta(con, "far_tiles", {})
    for fid_ in touched:
        children = parents[fid_]
        e = min(tile_corner(t)[0] for t in children) // FAR * FAR
        n = min(tile_corner(t)[1] for t in children) // FAR * FAR
        soup, dummy = Soup(), Soup()
        count, z_hi = 0, 0.0
        for t in children:
            for b in db.buildings(con, tile=t):
                b["tint"] = landmark_tint.get(b["landmark"])
                generate.build(b, db.parts(con, b["building_id"]) if b["geometry_type"].startswith("landmark:") else [], ctx,
                               (dummy, dummy, soup), 0, (e, n), far_only=True)
                count += 1
                z_hi = max(z_hi, b["ground_elevation"] + b["building_height"])
        tris, nbytes = glb.write(OUT / "tiles" / "far" / f"{fid_}.glb", soup.arrays(), (e - E0, n - N0), materials, "../../textures/",
                                 f"BLD_{fid_}", {"tile": fid_, "lod": "far", "buildings": count, "data_version": version})
        far_meta[fid_] = {"id": fid_, "x": e - E0, "z": -(n + FAR - N0), "children": children, "buildings": count,
                          "triangles": tris, "bytes": nbytes, "h_max": round(z_hi, 1)}
    db.set_meta(con, far_tiles=far_meta)
    con.commit()

    # ---- manifest (every exported tile, not only this run's)
    tiles = []
    for r in con.execute("SELECT * FROM tiles WHERE export_status = 'exported' ORDER BY tile_id"):
        f = json.loads(r["files"])
        e, n = r["e_min"], r["n_min"]
        tiles.append({"id": r["tile_id"], "x": e - E0, "z": -(n + TILE - N0), "far": far_id(e, n), "count": r["generated_count"],
                      "h_min": f["h_min"], "h_max": f["h_max"], "lods": [0, 1],
                      "triangles": [f["lod0"]["triangles"], f["lod1"]["triangles"]],
                      "bytes": [f["lod0"]["bytes"], f["lod1"]["bytes"]], "districts": list(json.loads(r["districts"]))})
        if f.get("trees"):
            tiles[-1]["trees"] = f["trees"]
    shown = {t["far"] for t in tiles}
    manifest = {
        "name": B["name"], "version": B["version"], "data_version": version, "district": B["district"]["name"],
        "world_frame": "x = easting - origin, y = height (m), z = -(northing - origin); origin as in the terrain manifest",
        "tile_size_m": TILE, "far_tile_size_m": FAR, "lod_distances_m": B["lod"]["distances_m"],
        "far_distance_m": B["lod"]["far_distance_m"], "max_distance_m": B["lod"]["max_distance_m"],
        "tiles_path": "tiles/", "textures_path": "textures/", "materials": materials,
        "tiles": tiles, "far_tiles": [far_meta[k] for k in sorted(far_meta) if k in shown],
        "attribution": ["© OpenStreetMap contributors (ODbL) - building footprints",
                        "서울특별시 건축물대장 표제부 (서울 열린데이터광장) - floors, height, use, year",
                        "소상공인시장진흥공단 상가(상권)정보 - address positions, shop floors"],
        "note": "Facade patterns, colours and roof objects are generic to the building type, not the real facade.",
    }
    if B.get("clsm"):
        manifest["attribution"].append("CLSM East Asian buildings (Shi et al. 2024, Zenodo 10.5281/zenodo.8174931, CC BY 4.0) - footprints OSM has not drawn")
    if B.get("survey2018"):
        manifest["attribution"].append("서울특별시 건물 태양에너지 등급도 2018 (서울 열린데이터광장 OA-15944) - floors, names, estimated outlines")
    if planter is not None or any(t.get("trees") for t in tiles):
        from sbg import grounds
        manifest["trees"] = {"path": "tiles/trees/", "stride": len(grounds.FIELDS), "fields": grounds.FIELDS, "palette": grounds.PALETTE,
                             "max_distance_m": B["trees"].get("max_distance_m", 1000),
                             "note": "Generic planting: only kind 0 rows are mapped tree positions (OSM). Frame as the tiles."}
        manifest["attribution"].append("© OpenStreetMap contributors (ODbL) - complex and park outlines, mapped trees")
    (OUT / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    totals["far_triangles"] = sum(far_meta[k]["triangles"] for k in touched)
    totals["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(dict(totals)))


if __name__ == "__main__":
    main()
