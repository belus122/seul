"""Terrain composer: turns the separate sources into the one master terrain.

    inside Seoul   official contour DTM (bare earth, 1:5,000 map)
    outside Seoul  Copernicus GLO-30 surface model, feathered onto the DTM at the city boundary
    water          mapped outlines; surface level from the satellite model where it saw water,
                   otherwise from the surrounding terrain; the bed under the surface is SYNTHETIC

Every sample of the result carries a source id (master_source.tif), so measured,
feathered and synthetic heights can always be told apart.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from scipy import ndimage as ndi

from . import contour, dem, vector
from .config import CFG, EPSG, ROOT, SPACING

P = CFG["compose"]
SOURCE_IDS = {"seoul_contour": 1, "cop30": 2, "cop30_feathered": 3, "synthetic_bed": 4}
LEVEL_SATELLITE, LEVEL_TERRAIN = 1, 2
WORLDCOVER_WATER = 80


def _smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _write(path, array, transform, nodata=None):
    count = 1 if array.ndim == 2 else array.shape[0]
    extra = {"predictor": 3} if array.dtype == np.float32 else {}
    with rasterio.open(path, "w", driver="GTiff", width=array.shape[-1], height=array.shape[-2], count=count,
                       dtype=array.dtype.name, crs=CRS.from_epsg(EPSG), transform=transform, nodata=nodata,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate", **extra) as dst:
        dst.write(array if array.ndim == 3 else array[None])


def registration_check(dtm, cop, where, max_cells=6, samples=400_000, seed=0):
    """Horizontal offset between the contour DTM and the satellite model.

    The two come from unrelated surveys in different datums, so a wrong datum
    transformation (hundreds of metres for Bessel -> GRS80) shows up here.
    Returns the shift of the DTM, in metres, that best matches the satellite model.
    """
    rows, cols = np.nonzero(where[max_cells:-max_cells, max_cells:-max_cells])
    rows, cols = rows + max_cells, cols + max_cells
    pick = np.random.default_rng(seed).choice(len(rows), min(samples, len(rows)), replace=False)
    rows, cols = rows[pick], cols[pick]
    ref = cop[rows, cols]
    shifts = np.arange(-max_cells, max_cells + 1)
    std = np.array([[np.nanstd(dtm[rows + dr, cols + dc] - ref) for dc in shifts] for dr in shifts])
    ir, ic = np.unravel_index(std.argmin(), std.shape)

    def refine(a, b, c):  # vertex of the parabola through three neighbouring samples
        return 0.0 if (a - 2 * b + c) == 0 else 0.5 * (a - c) / (a - 2 * b + c)
    fr = refine(std[ir - 1, ic], std[ir, ic], std[ir + 1, ic]) if 0 < ir < len(shifts) - 1 else 0.0
    fc = refine(std[ir, ic - 1], std[ir, ic], std[ir, ic + 1]) if 0 < ic < len(shifts) - 1 else 0.0
    # Best match at dtm[r + dr, c + dc] means the DTM content sits (dc east, dr south) of where it should.
    return {"samples": int(len(rows)), "search_m": float(max_cells * SPACING),
            "dtm_offset_east_m": round(float((shifts[ic] + fc) * SPACING), 1),
            "dtm_offset_north_m": round(float(-(shifts[ir] + fr) * SPACING), 1),
            "std_at_best_m": round(float(std[ir, ic]), 2), "std_at_zero_m": round(float(std[max_cells, max_cells]), 2),
            "std_at_search_edge_m": round(float(std[0, 0]), 2), "minimum_on_search_edge": bool(
                ir in (0, len(shifts) - 1) or ic in (0, len(shifts) - 1))}


def merge(dtm, cop, cover):
    """DTM where covered, satellite model elsewhere, feathered over the first metres outside."""
    sigma = P["feather_smooth_m"] / SPACING
    diff = np.where(cover, dtm - cop, 0.0).astype(np.float32)
    weight = ndi.gaussian_filter(cover.astype(np.float32), sigma)
    smooth = ndi.gaussian_filter(diff, sigma) / np.maximum(weight, 1e-3)  # systematic offset (canopy, datum)
    dist, (ri, ci) = ndi.distance_transform_edt(~cover, return_indices=True)
    dist = (dist * SPACING).astype(np.float32)
    w_long = 1.0 - _smoothstep(0.0, P["feather_m"], dist)
    w_short = 1.0 - _smoothstep(0.0, P["feather_exact_m"], dist)
    outside = cop + smooth[ri, ci] * w_long + (diff[ri, ci] - smooth[ri, ci]) * w_short
    height = np.where(cover, dtm, outside).astype(np.float32)
    source = np.where(cover, SOURCE_IDS["seoul_contour"],
                      np.where(dist < P["feather_m"], SOURCE_IDS["cop30_feathered"], SOURCE_IDS["cop30"]))
    source[~np.isfinite(height)] = 0
    return height, source.astype(np.uint8)


def water_layers(height, cop, wbm, landcover, polygons, transform):
    """(water kind mask, level field, carved height, stats). Level kinds: satellite / terrain."""
    osm = vector.rasterize([g for g, _, _ in polygons], transform, height.shape, all_touched=True).astype(bool)
    extra = (landcover == WORLDCOVER_WATER) & ~ndi.binary_dilation(osm, iterations=3)
    labels, n = ndi.label(extra)
    big = 1 + np.nonzero(ndi.sum(extra, labels, np.arange(1, n + 1)) >= P["min_landcover_water_cells"])[0]
    extra = np.isin(labels, big)
    water = osm | extra

    # Satellite level: Copernicus heights well inside its own water mask (already flattened by the producer).
    core = ndi.binary_erosion(wbm > 0, iterations=int(round(P["satellite_core_erosion_m"] / SPACING)))
    sigma = P["level_smooth_m"] / SPACING
    den = ndi.gaussian_filter(core.astype(np.float32), sigma)
    sat = ndi.gaussian_filter(np.where(core, cop, 0.0).astype(np.float32), sigma) / np.maximum(den, 1e-6)
    labels, n = ndi.label(water)
    touches = np.zeros(n + 1, bool)
    touches[np.unique(labels[core & water])] = True
    by_satellite = water & touches[labels] & (den > 0.02)

    # Terrain level: lowest ground nearby. Flat for still water, sloping for streams.
    low = ndi.minimum_filter(height, size=5)
    rest = water & ~by_satellite
    rest_labels, m = ndi.label(rest)
    terrain_level = np.zeros_like(height)
    if m:
        idx = np.arange(1, m + 1)
        p05, p50, p95 = (np.array(ndi.labeled_comprehension(low, rest_labels, idx, lambda v, q=q: np.percentile(v, q),
                                                             float, np.nan)) for q in (5, 50, 95))
        still = np.concatenate([[False], (p95 - p05) < P["still_water_range_m"]])
        s2 = P["stream_smooth_m"] / SPACING
        sloped = (ndi.gaussian_filter(np.where(rest, low, 0.0).astype(np.float32), s2)
                  / np.maximum(ndi.gaussian_filter(rest.astype(np.float32), s2), 1e-6))
        terrain_level = np.where(still[rest_labels], np.concatenate([[0.0], p50])[rest_labels], sloped)

    level = np.where(by_satellite, sat, terrain_level).astype(np.float32)
    s3 = P["stream_smooth_m"] / SPACING  # soften the hand-over between the two kinds
    level = (ndi.gaussian_filter(np.where(water, level, 0.0), s3)
             / np.maximum(ndi.gaussian_filter(water.astype(np.float32), s3), 1e-6)).astype(np.float32)

    inside = ndi.distance_transform_edt(water) * SPACING
    depth = np.clip(P["bed_min_depth_m"] + P["bed_slope"] * inside, P["bed_min_depth_m"], P["bed_max_depth_m"])
    bed = level - depth
    carved = water & (bed < height)
    out = np.where(carved, bed, height).astype(np.float32)

    # Level just outside the outline too, so water-mesh vertices on the outline can be sampled.
    dist, (ri, ci) = ndi.distance_transform_edt(~water, return_indices=True)
    level_out = np.where(dist * SPACING <= P["level_reach_m"], level[ri, ci], np.nan).astype(np.float32)
    kind = np.where(by_satellite, LEVEL_SATELLITE, np.where(water, LEVEL_TERRAIN, 0)).astype(np.uint8)
    shore = ndi.binary_dilation(water) & ~water
    stats = {"water_fraction": float(water.mean()), "from_osm_outline_cells": int(osm.sum()),
             "from_landcover_only_cells": int(extra.sum()),
             "level_from_satellite_cells": int(by_satellite.sum()), "level_from_terrain_cells": int(rest.sum()),
             "synthetic_bed_cells": int(carved.sum()),
             "satellite_level_range_m": [float(level[by_satellite].min()), float(level[by_satellite].max())]
             if by_satellite.any() else None,
             "shore_cells": int(shore.sum()),
             "shore_cells_below_water_level": int((height[shore] < level_out[shore]).sum())}
    return kind, level_out, out, carved, stats


def build(extent, out_dir, reuse_dtm=False, progress=None):
    """Compose master_dem / master_source / master_water / master_waterlevel / master_landcover."""
    out_dir = Path(out_dir)
    transform, width, height_px = dem.master_grid(extent, SPACING)
    cop = dem.read_master(out_dir / "cop30")
    wbm = dem.read_master(out_dir / "cop30", "master_water.tif")
    cop_meta = json.loads((out_dir / "cop30" / "master_meta.json").read_text(encoding="utf-8"))

    points, spots, info = contour.load()
    build_spots, holdout = contour.split_holdout(spots)
    info.update(spot_heights_used=len(build_spots), spot_heights_held_out=len(holdout))
    dtm_path = out_dir / "contour_dtm.tif"
    if reuse_dtm and dtm_path.exists():
        dtm = dem.read_master(out_dir, "contour_dtm.tif")
    else:
        dtm, seam = contour.interpolate(np.vstack([points, build_spots]), extent, SPACING,
                                        P["block_m"], P["margin_m"], P["max_triangle_edge_m"], progress)
        info["block_seam_max_m"] = seam
        _write(dtm_path, dtm, transform, np.nan)
    np.save(out_dir / "spot_holdout.npy", holdout)
    del points

    boundary = vector.seoul_boundary()
    seoul = vector.rasterize([boundary], transform, dtm.shape).astype(bool)
    cover = seoul & np.isfinite(dtm)

    slope = np.degrees(np.arctan(np.hypot(*np.gradient(np.where(np.isfinite(dtm), dtm, 0.0), SPACING))))
    interior = ndi.binary_erosion(cover, iterations=20)
    registration = registration_check(dtm, cop, interior & (slope > 15.0) & (wbm == 0))
    datum_offset = float(np.nanmedian((dtm - cop)[interior & (slope < 3.0) & (wbm == 0)]))
    del slope, interior

    height, source = merge(dtm, cop, cover)
    del dtm

    with rasterio.open(ROOT / CFG["landcover_source"]["file"]) as ds:
        ee, nn = dem._block_coords(extent, SPACING, width, 0, height_px)
        landcover = np.nan_to_num(dem.sample(ds, ds.crs, ee, nn, order=0)).astype(np.uint8)
    del ee, nn

    polygons = vector.water_polygons(CFG["vector_sources"]["water"]["min_area_m2"])
    kind, level, height, carved, water_stats = water_layers(height, cop, wbm, landcover, polygons, transform)
    source[carved] = SOURCE_IDS["synthetic_bed"]
    del cop

    _write(out_dir / "master_dem.tif", height, transform, np.nan)
    _write(out_dir / "master_source.tif", source, transform, 0)
    _write(out_dir / "master_water.tif", kind, transform)
    _write(out_dir / "master_waterlevel.tif", level, transform, np.nan)
    _write(out_dir / "master_landcover.tif", landcover, transform, 0)

    src = CFG["contour_source"]
    counts = {name: int((source == i).sum()) for name, i in SOURCE_IDS.items()}
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "crs_epsg": EPSG, "extent": extent, "spacing_m": SPACING,
        "registration": "vertex (pixel centre = mesh vertex); sample [0,0] = (e_min, n_max)",
        "width": width, "height": height_px,
        "resampling": "contour DTM: linear interpolation on the Delaunay triangulation of contour vertices and "
                      "spot heights; Copernicus: point bilinear. No smoothing of measured heights.",
        "source_ids": SOURCE_IDS,
        "vertical_references_in_use": [f"{src['vertical']} (inside Seoul)", "EGM2008 (outside Seoul, water level)"],
        "sources": [{"id": src["id"], "kind": src["kind"], "vertical": src["vertical"], "file": src["zip"],
                     "sha256": dem.sha256(ROOT / src["zip"]), "resolution": "1:5,000 map, 5 m contour interval "
                     "+ spot heights", "crs": f"EPSG:{src['epsg']}"}]
                   + [{"id": s["id"], "kind": s["kind"], "vertical": s["vertical"], "file": s["file"],
                       "sha256": s["sha256"], "resolution": "1 arc-second (about 24.6 m x 30.8 m in Seoul)",
                       "crs": s["crs"]} for s in cop_meta["sources"]]
                   + [{"id": "osm_" + k, "kind": "vector", "vertical": "n/a", "file": v["file"],
                       "sha256": dem.sha256(ROOT / v["file"]), "resolution": "community-mapped outlines",
                       "crs": "EPSG:4326"} for k, v in CFG["vector_sources"].items()]
                   + [{"id": "worldcover", "kind": "land cover", "vertical": "n/a",
                       "file": CFG["landcover_source"]["file"],
                       "sha256": dem.sha256(ROOT / CFG["landcover_source"]["file"]), "resolution": "10 m",
                       "crs": "EPSG:4326"}],
        "contour": info,
        "registration_check": registration,
        "median_dtm_minus_cop30_on_flat_ground_m": round(datum_offset, 2),
        "water": water_stats,
        "stats": {"samples": int(height.size), "missing": int(np.isnan(height).sum()),
                  "missing_fraction": float(np.isnan(height).mean()),
                  "min": float(np.nanmin(height)), "max": float(np.nanmax(height)),
                  "per_source": counts,
                  "seoul_cells_with_contour_data": int(cover.sum()),
                  "seoul_cells_without_contour_data": int((seoul & ~cover).sum()), "seoul_area_km2": round(float(boundary.area / 1e6), 2)},
    }
    (out_dir / "master_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
