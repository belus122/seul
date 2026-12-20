"""Accuracy validation -> output/reports/validation.json

Run: python -I scripts/validate.py

  1. absolute   master terrain vs. held-out official spot heights (never used in the build)
                and, for comparison, the satellite-only model vs. the same points
  2. fidelity   master grid vs. the contour lines it was built from (gridding loss)
  3. glb        every exported GLB decoded and compared with the master grid; tile edges compared
  4. lod        height and slope error of each coarser LOD against LOD0
  5. data       missing data, registration between the two independent sources

Nothing here is a pass/fail gate invented after the fact: thresholds are stated next to each figure.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg import contour, dem, glb, mesh, vector  # noqa: E402
from stg.config import CELLS, CFG, E0, N0, ROOT, SPACING, TILE_SIZE  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
TILES = ROOT / "data" / "tiles"
GLB = ROOT / "output" / "glb"
REPORTS = ROOT / "output" / "reports"


def stats(diff):
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    if not d.size:
        return {"n": 0}
    a = np.abs(d)
    return {"n": int(d.size), "bias_m": round(float(d.mean()), 3), "mae_m": round(float(a.mean()), 3),
            "rmse_m": round(float(np.sqrt((d ** 2).mean())), 3), "p50_abs_m": round(float(np.median(a)), 3),
            "p95_abs_m": round(float(np.percentile(a, 95)), 3), "max_abs_m": round(float(a.max()), 2)}


def absolute(master, cop, source, slope, extent):
    """Held-out spot heights: the only fully independent ground truth in the project."""
    spots = np.load(PROCESSED / "spot_holdout.npy")
    e, n, h = spots.T
    col = np.clip(np.round((e - extent["e_min"]) / SPACING).astype(int), 0, master.shape[1] - 1)
    row = np.clip(np.round((extent["n_max"] - n) / SPACING).astype(int), 0, master.shape[0] - 1)
    on_land = source[row, col] == 1                      # surveyed ground, not water bed / outside Seoul
    ours = contour.sample_bilinear(master, extent, SPACING, e, n) - h
    sat = contour.sample_bilinear(cop, extent, SPACING, e, n) - h
    sl = slope[row, col]
    out = {"reference": "held-out 20 % of the official 1:5,000 spot heights (seeded split, not used to build)",
           "held_out_points": int(len(h)), "on_surveyed_land": int(on_land.sum()),
           "master_terrain": stats(ours[on_land]),
           "satellite_model_alone": stats(sat[on_land]),
           "master_terrain_by_slope": {
               "flat_lt_5deg": stats(ours[on_land & (sl < 5)]),
               "moderate_5_15deg": stats(ours[on_land & (sl >= 5) & (sl < 15)]),
               "steep_ge_15deg": stats(ours[on_land & (sl >= 15)])}}
    worst = np.argsort(-np.abs(np.where(on_land, ours, 0)))[:10]
    out["largest_differences"] = [{"easting": round(float(e[i]), 1), "northing": round(float(n[i]), 1),
                                   "spot_m": float(h[i]), "terrain_m": round(float(ours[i] + h[i]), 2),
                                   "diff_m": round(float(ours[i]), 2), "slope_deg": round(float(sl[i]), 1)}
                                  for i in worst]
    return out


def contour_fidelity(master, source, extent, samples=400_000, seed=1):
    points, _, _ = contour.load()
    pick = np.random.default_rng(seed).choice(len(points), samples, replace=False)
    e, n, h = points[pick].T
    col = np.clip(np.round((e - extent["e_min"]) / SPACING).astype(int), 0, master.shape[1] - 1)
    row = np.clip(np.round((extent["n_max"] - n) / SPACING).astype(int), 0, master.shape[0] - 1)
    keep = source[row, col] == 1
    d = contour.sample_bilinear(master, extent, SPACING, e[keep], n[keep]) - h[keep]
    return {"what": f"master grid ({SPACING:g} m) sampled back at contour vertices: loss from gridding",
            **stats(d)}


def check_glbs(index, master, extent):
    """Decode every GLB: heights vs master, tile edges vs neighbours, triangle sanity."""
    out = {}
    cols_total = master.shape[1]
    for lod, step in enumerate(index["lod_steps"]):
        lod_dir = GLB / f"lod{lod}"
        worst_h = worst_xy = 0.0
        files = bytes_total = tris_total = bad_tris = 0
        edges = {}
        for tile in index["tiles"]:
            path = lod_dir / f"{tile['id']}.glb"
            if lod not in tile["lods"] or not path.exists():
                continue
            world, tris, extras, q = glb.read(path)
            n_side = CELLS // step + 1
            surf, qs = world[:n_side * n_side], q[:n_side * n_side]       # skirt vertices come after
            e, n = surf[:, 0] + E0, N0 - surf[:, 2]
            col = (e - extent["e_min"]) / SPACING
            row = (extent["n_max"] - n) / SPACING
            worst_xy = max(worst_xy, float(np.abs(col - np.round(col)).max() * SPACING),
                           float(np.abs(row - np.round(row)).max() * SPACING))
            # reference = the mesh heights stored in the tile (the master DEM, fitted to the road model's earthwork)
            ref = np.load(TILES / f"{tile['id']}.npz")["height"][::step, ::step].ravel()
            worst_h = max(worst_h, float(np.abs(surf[:, 1] - ref).max()))
            p = world[tris]
            area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            up = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:len(tris) - 0, 1]
            n_surface_tris = extras["stg_surface_triangles"]   # surface first; skirt and rim walls follow
            bad_tris += int((area[:n_surface_tris] < 1e-6).sum() + (up[:n_surface_tris] <= 0).sum())
            grid = qs[:, 1].reshape(n_side, n_side)                      # quantised heights
            edges[(tile["tx"], tile["ty"])] = (grid[0].copy(), grid[-1].copy(), grid[:, 0].copy(), grid[:, -1].copy())
            files += 1
            bytes_total += path.stat().st_size
            tris_total += len(tris)
        mismatch = pairs = 0
        for (tx, ty), (north, south, west, east) in edges.items():
            if (tx + 1, ty) in edges:
                mismatch += int((east != edges[(tx + 1, ty)][2]).sum())
                pairs += 1
            if (tx, ty + 1) in edges:
                mismatch += int((north != edges[(tx, ty + 1)][1]).sum())
                pairs += 1
        if files:
            out[f"lod{lod}"] = {
                "files": files, "bytes": bytes_total, "triangles": tris_total,
                "max_height_diff_vs_tile_mesh_m": round(worst_h, 4),
                "height_quantisation_m": glb.Q_H,
                "max_horizontal_offset_m": round(worst_xy, 5),
                "degenerate_or_downward_triangles": bad_tris,
                "shared_edges_checked": pairs, "edge_vertices_not_identical": mismatch}
    water = sorted((GLB / "water").glob("*.glb"))
    out["water"] = {"files": len(water), "bytes": sum(p.stat().st_size for p in water)}
    return out


def lod_error(index):
    """Each coarser LOD's triangulated surface against the LOD0 samples, over all surveyed tiles."""
    out = {}
    frow, fcol = np.meshgrid(np.arange(CELLS + 1, dtype=float), np.arange(CELLS + 1, dtype=float), indexing="ij")
    tiles = [t for t in index["tiles"] if 0 in t["lods"]]
    for lod, step in enumerate(index["lod_steps"]):
        if step == 1:
            continue
        dh, ds, crack = [], [], 0.0
        for tile in tiles:
            data = np.load(TILES / f"{tile['id']}.npz")
            h = data["height"]
            land = data["source"] == 1                         # surveyed ground inside the city
            coarse = h[::step, ::step]
            dh.append((mesh.surface_height(coarse, frow / step, fcol / step) - h)[land])
            ds.append((mesh.slope_degrees(coarse, SPACING * step) - data["slope"][::step, ::step])
                      [land[::step, ::step]])
            crack = max(crack, tile["lod_edge_deviation_m"][str(step)])
        out[f"lod{lod}"] = {"vertex_spacing_m": SPACING * step, "tiles": len(tiles),
                            "height_vs_lod0": stats(np.concatenate(dh)),
                            "slope_deg_vs_lod0": {k.replace("_m", "_deg"): v
                                                  for k, v in stats(np.concatenate(ds)).items()},
                            "worst_edge_crack_before_skirt_m": round(crack, 2)}
    return out


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PROCESSED / "master_meta.json").read_text(encoding="utf-8"))
    index = json.loads((TILES / "index.json").read_text(encoding="utf-8"))
    extent = meta["extent"]
    master = dem.read_master(PROCESSED)
    source = dem.read_master(PROCESSED, "master_source.tif")
    cop = dem.read_master(PROCESSED / "cop30")
    slope = mesh.slope_degrees(master, SPACING)
    city = vector.rasterize([vector.seoul_boundary()], dem.master_grid(extent, SPACING)[0], master.shape).astype(bool)
    water = dem.read_master(PROCESSED, "master_water.tif") > 0
    report = {
        "grid": {"spacing_m": SPACING, "tile_size_m": TILE_SIZE, "tiles": len(index["tiles"]),
                 "samples_inside_city": int(city.sum()),
                 "missing_fraction_inside_city": float(np.isnan(master[city]).mean()),
                 "source_fractions_inside_city": {k: round(float((source[city] == v).mean()), 4)
                                                  for k, v in meta["source_ids"].items()},
                 "land_without_survey_data_fraction": round(float(((source != 1) & ~water)[city].mean()), 4)},
        "absolute_accuracy": absolute(master, cop, source, slope, extent),
        "contour_fidelity": contour_fidelity(master, source, extent),
        "registration_between_sources": meta["registration_check"],
        "datum_note": {"median_contour_dtm_minus_cop30_on_flat_ground_m":
                       meta["median_dtm_minus_cop30_on_flat_ground_m"],
                       "meaning": "Mixes the datum difference (Incheon MSL vs EGM2008) with buildings and trees "
                                  "in the satellite surface model. It is NOT a datum-shift measurement."},
        "glb": check_glbs(index, master, extent),
        "fitted_to_roads": {"enabled": bool(index.get("fitted_to_roads")),
                            "vertices_changed": int(sum(t.get("vertices_fitted_to_roads", 0) for t in index["tiles"])),
                            "note": "Mesh vertices around the roads follow the road model's earthwork (cuts, embankments, "
                                    "backfill over tunnels, holes at portals); the master DEM and all accuracy figures "
                                    "above are unaffected."},
        "lod": lod_error(index),
        "tile_edges_source_data": json.loads((REPORTS / "quality_report.json").read_text(encoding="utf-8"))
        ["tile_edges"],
    }
    (REPORTS / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    brief = {k: report[k] for k in ("grid", "contour_fidelity", "registration_between_sources", "glb", "lod")}
    brief["absolute"] = {k: report["absolute_accuracy"][k] for k in
                         ("on_surveyed_land", "master_terrain", "satellite_model_alone", "master_terrain_by_slope")}
    print(json.dumps(brief, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
