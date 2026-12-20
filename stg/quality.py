"""Terrain Quality Engine: automatic checks on the master height grid.

Every finding is reported with its location (EPSG:5186 and lon/lat) and the
most likely cause. Nothing is repaired here; the report is for a human or a
later, explicit processing decision.
"""
import numpy as np
from scipy.ndimage import label, median_filter

from . import coords, mesh
from .config import SPACING

STEEP_DEG = 45.0          # slopes above this are listed
SPIKE_M = 20.0            # |h - median of 3x3 neighbourhood| above this is listed as a spike/pit
TOP_N = 15


def _locate(rows, cols, extent, values, cause):
    e = extent["e_min"] + cols * SPACING
    n = extent["n_max"] - rows * SPACING
    lon, lat = coords.tm_to_lonlat(e, n)
    return [{"easting": float(a), "northing": float(b), "lon": round(float(c), 6), "lat": round(float(d), 6),
             "value": round(float(v), 2), "likely_cause": cause}
            for a, b, c, d, v in zip(e, n, lon, lat, values)]


def _top(mask, score, extent, cause):
    rows, cols = np.nonzero(mask)
    order = np.argsort(score[rows, cols])[::-1][:TOP_N]
    return _locate(rows[order], cols[order], extent, score[rows, cols][order], cause)


def peaks(height, extent, seeds, search_m=500.0, relief_m=3000.0):
    """DEM local maximum near each seed point, with relief against the surroundings."""
    out = []
    rows_i, cols_i = np.indices(height.shape)
    for seed in seeds:
        e, n = coords.lonlat_to_tm(seed["lon"], seed["lat"])
        r, c = (extent["n_max"] - n) / SPACING, (e - extent["e_min"]) / SPACING
        dist = np.hypot(rows_i - r, cols_i - c) * SPACING
        near = dist <= search_m
        if not near.any():
            continue
        flat = np.where(near, height, -np.inf).argmax()
        pr, pc = np.unravel_index(flat, height.shape)
        pe, pn = extent["e_min"] + pc * SPACING, extent["n_max"] - pr * SPACING
        lon, lat = coords.tm_to_lonlat(pe, pn)
        around = height[np.hypot(rows_i - pr, cols_i - pc) * SPACING <= relief_m]
        out.append({
            "name": seed["name"], "dem_peak_m": round(float(height[pr, pc]), 1),
            "cited_m_unverified": seed["cited_m"],
            "dem_minus_cited_m": round(float(height[pr, pc]) - seed["cited_m"], 1),
            "easting": float(pe), "northing": float(pn), "lon": round(float(lon), 6), "lat": round(float(lat), 6),
            "offset_from_seed_m": round(float(dist[pr, pc]), 0),
            "on_search_boundary": bool(dist[pr, pc] > search_m - 1.5 * SPACING),
            "relief_within_3km_m": round(float(height[pr, pc] - np.percentile(around, 5)), 1),
        })
    return out


def analyse(height, water, extent, native_spacing_note=""):
    valid = np.isfinite(height)
    slope = mesh.slope_degrees(np.where(valid, height, np.nanmean(height)), SPACING)
    step = np.maximum(np.abs(np.diff(height, axis=0, prepend=height[:1])),
                      np.abs(np.diff(height, axis=1, prepend=height[:, :1])))
    spike = np.abs(height - median_filter(height, size=3, mode="nearest"))
    holes, n_holes = label(~valid)
    land = valid & (water == 0)

    steep = land & (slope > STEEP_DEG)
    spikes = valid & (spike > SPIKE_M)
    report = {
        "grid_spacing_m": SPACING,
        "source_native_spacing": native_spacing_note,
        "samples": int(height.size),
        "missing_samples": int((~valid).sum()),
        "missing_fraction": float((~valid).mean()),
        "missing_regions": int(n_holes),
        "height_min_m": float(np.nanmin(height)), "height_max_m": float(np.nanmax(height)),
        "slope_deg": {"mean": float(slope[land].mean()),
                      **{f"p{p}": float(np.percentile(slope[land], p)) for p in (50, 90, 99, 99.9)},
                      "max": float(slope[land].max())},
        "max_adjacent_step_m": float(np.nanmax(step)),
        "steep_cells": {"threshold_deg": STEEP_DEG, "count": int(steep.sum()),
                        "fraction": float(steep.mean()),
                        "top": _top(steep, slope, extent,
                                    "rock face / cliff, or a tall structure captured by a surface model (DSM)")},
        "spikes": {"threshold_m": SPIKE_M, "count": int(spikes.sum()),
                   "top": _top(spikes, spike, extent,
                               "isolated high/low sample: tower or high-rise in a DSM, or a data artefact")},
        "water_surface_roughness_m": float(np.nanstd(height[water > 0] -
                                                     median_filter(height, size=5, mode="nearest")[water > 0]))
        if (water > 0).any() else None,
        "notes": [
            "Slopes are computed at the grid spacing; features narrower than ~2 samples "
            "(retaining walls, embankment faces, cut slopes) are not resolved.",
        ],
    }
    if n_holes:
        rows, cols = np.nonzero(~valid)
        report["missing_examples"] = _locate(rows[:TOP_N], cols[:TOP_N], extent, np.zeros(TOP_N),
                                             "no source data at this location")
    return report
