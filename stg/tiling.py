"""Terrain tiling: cut the master grid into tiles that share their edge samples.

A tile is (CELLS+1) x (CELLS+1) samples. Its border rows/columns are the very
same master samples its neighbours use, so edges match bit-for-bit and LODs made
by striding (every 2nd, 4th, 8th sample) keep the corner/edge vertices in common.

Water surfaces are separate meshes: the mapped water outline, cut at the tile
box and triangulated, with the surface level sampled from master_waterlevel.
"""
import json
from pathlib import Path

import numpy as np
import shapely
from rasterio import features
from scipy import ndimage as ndi
from shapely.geometry import box, shape

from . import clip, contour, dem, material, mesh, vector
from .config import CELLS, CFG, E0, EPSG, N0, SPACING, TILE_SIZE

# Collection assignment for the Blender scene. Organisational only; thresholds
# describe terrain shape and are not a land-use classification.
RIVER_WATER_FRACTION = 0.15
MOUNTAIN_RELIEF_M = 150.0
LOWLAND_MEAN_HEIGHT_M = 20.0
WATER_SIMPLIFY_M = 1.0


def tile_id(e_min, n_min):
    return f"E{int(round(e_min / 1000)):03d}_N{int(round(n_min / 1000)):03d}"


def classify(h, water_fraction):
    if water_fraction >= RIVER_WATER_FRACTION:
        return "RIVERS"
    if float(np.nanmax(h) - np.nanmin(h)) >= MOUNTAIN_RELIEF_M:
        return "MOUNTAINS"
    if float(np.nanmean(h)) < LOWLAND_MEAN_HEIGHT_M:
        return "LOWLANDS"
    return "URBAN"


def water_geometry(water_kind, transform):
    """All water as one geometry: mapped outlines + land-cover-only water cells (as 10 m squares)."""
    polygons = [g for g, _, _ in vector.water_polygons(CFG["vector_sources"]["water"]["min_area_m2"])]
    mapped = vector.rasterize(polygons, transform, water_kind.shape, all_touched=True).astype(bool)
    extra = (water_kind > 0) & ~mapped
    cells = [shape(g) for g, v in features.shapes(extra.astype(np.uint8), mask=extra, transform=transform) if v]
    return shapely.simplify(shapely.unary_union(polygons + cells), WATER_SIMPLIFY_M)


def water_mesh(geometry, local_city, e_min, n_min, level, extent):
    """(verts (n,3) tile-local, tris (m,3)) of the water inside one tile and inside the city, or None."""
    part = shapely.intersection(geometry, local_city)
    polys = [p for p in shapely.get_parts(part) if p.geom_type == "Polygon" and p.area > 1.0]
    if not polys:
        return None
    tris = [t for p in polys for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p))]
    xy = shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3]          # drop each ring's closing point
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    xy = xy[np.abs(area2) > 1e-3]
    area2 = area2[np.abs(area2) > 1e-3]
    xy[area2 < 0] = xy[area2 < 0][:, ::-1]                               # counter-clockwise = facing up
    pts, inverse = np.unique(np.round(xy.reshape(-1, 2), 2), axis=0, return_inverse=True)
    z = contour.sample_bilinear(level, extent, SPACING, pts[:, 0], pts[:, 1])
    verts = np.column_stack([pts[:, 0] - e_min, pts[:, 1] - n_min, z]).astype(np.float32)
    return verts, inverse.reshape(-1, 3).astype(np.int32)


def export_tiles(processed_dir, out_dir, fit=None, only=None):
    """Write one .npz per tile + index.json.

    fit  = {"height": raster, "holes": [polygons]} - what the road model demands of the terrain MESH (srg.earthwork):
           fitted heights (NaN = unchanged) for cuts, embankments and backfill over tunnels, and polygons cut
           away exactly (open cuts towards underpasses, the works in front of and behind tunnel portals).
           The master DEM itself is never changed; only the mesh heights written to the tiles are.
    only = tile ids to write (rasters are cropped around them); default = every tile touching the city.
    """
    processed_dir, out_dir = Path(processed_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.npz"):
        old.unlink()
    meta = json.loads((processed_dir / "master_meta.json").read_text(encoding="utf-8"))
    full = meta["extent"]
    if meta["spacing_m"] != SPACING:
        raise ValueError("master grid spacing differs from the configured tile spacing")
    n_cols = int(round((full["e_max"] - full["e_min"]) / TILE_SIZE))
    n_rows = int(round((full["n_max"] - full["n_min"]) / TILE_SIZE))
    cells = [(tx, ty) for ty in range(n_rows) for tx in range(n_cols)
             if only is None or tile_id(full["e_min"] + tx * TILE_SIZE, full["n_min"] + ty * TILE_SIZE) in set(only)]
    tx0, tx1 = max(min(c[0] for c in cells) - 1, 0), min(max(c[0] for c in cells) + 1, n_cols - 1)
    ty0, ty1 = max(min(c[1] for c in cells) - 1, 0), min(max(c[1] for c in cells) + 1, n_rows - 1)
    row_off, col_off = (n_rows - 1 - ty1) * CELLS, tx0 * CELLS
    win = np.s_[row_off:(n_rows - ty0) * CELLS + 1, col_off:(tx1 + 1) * CELLS + 1]
    ext = {"e_min": full["e_min"] + tx0 * TILE_SIZE, "e_max": full["e_min"] + (tx1 + 1) * TILE_SIZE,
           "n_min": full["n_min"] + ty0 * TILE_SIZE, "n_max": full["n_min"] + (ty1 + 1) * TILE_SIZE}
    source_height = dem.read_master(processed_dir)[win]
    water = dem.read_master(processed_dir, "master_water.tif")[win]
    source = dem.read_master(processed_dir, "master_source.tif")[win]
    landcover = dem.read_master(processed_dir, "master_landcover.tif")[win]
    level = dem.read_master(processed_dir, "master_waterlevel.tif")[win]
    # Fill the level field outwards so every water-mesh vertex finds a value (nearest water sample).
    _, (ri, ci) = ndi.distance_transform_edt(~np.isfinite(level), return_indices=True)
    level = level[ri, ci]
    del ri, ci
    height, holes, lowered = source_height, None, None
    if fit is not None:
        if fit.get("height") is not None:
            fitted = fit["height"][win]
            height = np.where(np.isfinite(fitted), fitted, source_height).astype(np.float32)
            lowered = np.abs(height - source_height) > 1e-4
        if fit.get("holes"):
            holes = shapely.unary_union([shapely.make_valid(p) for p in fit["holes"]])
    normals = mesh.heightfield_normals(height, SPACING)
    slope = mesh.slope_degrees(height, SPACING).astype(np.float32)
    color = material.colors(height, slope, landcover, water)
    transform = dem.master_grid(ext, SPACING)[0]
    geometry = water_geometry(water, transform)
    city = vector.seoul_boundary()
    if holes is not None:
        city = shapely.difference(city, holes)
    id_to_source = {v: k for k, v in meta["source_ids"].items()}
    wanted = set(cells)

    tiles = []
    for ty in range(n_rows):          # ty = 0 is the southern row
        for tx in range(n_cols):
            if (tx, ty) not in wanted:
                continue
            e_min = full["e_min"] + tx * TILE_SIZE
            n_min = full["n_min"] + ty * TILE_SIZE
            r0 = (n_rows - 1 - ty) * CELLS - row_off
            c0 = tx * CELLS - col_off
            local_city = shapely.intersection(city, box(e_min, n_min, e_min + TILE_SIZE, n_min + TILE_SIZE))
            if local_city.area < 1.0:
                continue                      # outside Seoul: not part of the terrain
            sl = np.s_[r0:r0 + CELLS + 1, c0:c0 + CELLS + 1]
            h, w, s = height[sl], water[sl], source[sl]
            tid = tile_id(e_min, n_min)
            arrays = dict(height=h, normal=normals[sl], color=color[sl], slope=slope[sl],
                          water=w, source=s, landcover=landcover[sl])
            clipped = False
            for step in CFG["lod_steps"]:
                cut = clip.clip_tile(h[::step, ::step], normals[sl][::step, ::step], color[sl][::step, ::step],
                                     SPACING * step, local_city, e_min, n_min)
                if cut is not None:
                    clipped = True
                    for name, value in zip(("tris", "xyz", "nrm", "rgb"), cut):
                        arrays[f"clip{step}_{name}"] = value
            wm = water_mesh(geometry, local_city, e_min, n_min, level, ext) if (w > 0).any() else None
            if wm is not None:
                arrays.update(water_verts=wm[0], water_tris=wm[1])
            np.savez_compressed(out_dir / f"{tid}.npz", **arrays)
            water_fraction = float((w > 0).mean())
            fractions = {id_to_source[i]: round(float((s == i).mean()), 4) for i in np.unique(s) if i}
            tiles.append({
                "id": tid, "tx": tx, "ty": ty,
                "e_min": e_min, "n_min": n_min, "e_max": e_min + TILE_SIZE, "n_max": n_min + TILE_SIZE,
                "blender_origin": [e_min - E0, n_min - N0, 0.0],
                "world_origin": [e_min - E0, 0.0, -(n_min - N0)],
                "h_min": float(np.nanmin(h)), "h_max": float(np.nanmax(h)), "h_mean": float(np.nanmean(h)),
                "slope_mean_deg": float(np.nanmean(slope[sl])), "slope_max_deg": float(np.nanmax(slope[sl])),
                "missing_fraction": float(np.isnan(h).mean()),
                "vertices_fitted_to_roads": int(lowered[sl].sum()) if lowered is not None else 0,
                "water_fraction": water_fraction,
                "has_water_mesh": wm is not None,
                "clipped_by_city_boundary": clipped,
                "inside_city_fraction": round(float(local_city.area / TILE_SIZE ** 2), 4),
                "water_level_kinds": sorted(int(k) for k in np.unique(w) if k),
                "class": classify(h, water_fraction),
                "source_fractions": fractions,
                "sources": sorted(fractions),
                "lods": list(range(len(CFG["lod_steps"]))),
                "lod_edge_deviation_m": {str(st): mesh.lod_edge_deviation(h, st) for st in CFG["lod_steps"] if st > 1},
            })
    index = {
        "crs_epsg": EPSG, "world_origin": CFG["world_origin"], "tile_size_m": TILE_SIZE,
        "cells_per_tile": CELLS, "spacing_m": SPACING, "lod_steps": CFG["lod_steps"],
        "extent": full, "grid": [n_cols, n_rows],
        "fitted_to_roads": fit is not None,
        "vertical_references": meta["vertical_references_in_use"],
        "source_ids": meta["source_ids"],
        "sources": meta["sources"],
        "resampling": meta["resampling"],
        "tiles": tiles,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    return index


def verify_edges(out_dir):
    """Largest height difference on any edge shared by two tile files (must be 0)."""
    out_dir = Path(out_dir)
    index = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    by_xy = {(t["tx"], t["ty"]): t["id"] for t in index["tiles"]}
    worst, pairs = 0.0, 0
    for (tx, ty), tid in by_xy.items():
        h = np.load(out_dir / f"{tid}.npz")["height"]
        if (tx + 1, ty) in by_xy:   # east neighbour: my east column == its west column
            other = np.load(out_dir / f"{by_xy[(tx + 1, ty)]}.npz")["height"]
            worst = max(worst, float(np.max(np.abs(h[:, -1] - other[:, 0]))))
            pairs += 1
        if (tx, ty + 1) in by_xy:   # north neighbour: my north row == its south row
            other = np.load(out_dir / f"{by_xy[(tx, ty + 1)]}.npz")["height"]
            worst = max(worst, float(np.max(np.abs(h[0] - other[-1]))))
            pairs += 1
    return {"shared_edges_checked": pairs, "max_edge_mismatch_m": worst}


def district_lines(processed_dir, step_m=20.0):
    """District (gu) outlines draped on the terrain, in the web world frame, for overlays and labels."""
    meta = json.loads((Path(processed_dir) / "master_meta.json").read_text(encoding="utf-8"))
    height = dem.read_master(processed_dir)
    out = []
    for geom, name, name_en in vector.districts():
        rings = []
        for poly in shapely.get_parts(geom):
            xy = shapely.get_coordinates(shapely.segmentize(poly.exterior, step_m))
            z = contour.sample_bilinear(height, meta["extent"], SPACING, xy[:, 0], xy[:, 1])
            rings.append(np.round(np.column_stack([xy[:, 0] - E0, np.nan_to_num(z), -(xy[:, 1] - N0)]), 1).tolist())
        p = geom.representative_point()
        pz = float(np.nan_to_num(contour.sample_bilinear(height, meta["extent"], SPACING, p.x, p.y)))
        out.append({"name": name, "name_en": name_en, "area_km2": round(geom.area / 1e6, 2),
                    "label": [round(p.x - E0, 1), round(pz, 1), round(-(p.y - N0), 1)], "rings": rings})
    return sorted(out, key=lambda d: d["name"])
