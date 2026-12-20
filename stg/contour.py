"""Contour Engine: official 1:5,000 contour lines + spot heights -> bare-earth height grid.

Source: Seoul Open Data OA-22241 (extracted from the NGII digital topographic map).
Method: Delaunay triangulation of the contour vertices and spot heights; each grid
sample is the plane through the three surrounding surveyed points (linear, so it
can never overshoot the data). Nothing is smoothed or filtered afterwards.
(A C1 Clough-Tocher interpolant was tried and rejected: it overshot by kilometres.)

Guards against inventing terrain:
  * triangles with an edge longer than max_edge_m are not used (no data there);
  * spot heights that contradict the contour right next to them, or that stand far
    off the local median on flat ground (bridge decks, viaducts), are dropped and counted;
  * straight contour segments longer than max_segment_m are not densified.

Work is done in blocks with a margin, so memory stays bounded whatever the extent.
A fixed, seeded share of the spot heights is held out and never used for building:
it is the independent sample for the accuracy report.
"""
import numpy as np
from pyproj import Transformer
from scipy.spatial import Delaunay, cKDTree

from . import shp
from .config import CFG, EPSG, ROOT

SRC = CFG["contour_source"]


def _densify(xy, max_step, max_len):
    """Insert points so consecutive vertices are at most max_step apart.

    Without this an unconstrained triangulation can cut across a sparsely
    digitised contour. Segments longer than max_len are left alone and counted:
    a straight contour segment that long is a digitising artefact, not terrain.
    """
    d = np.hypot(*np.diff(xy, axis=0).T)
    n = np.where((d > max_step) & (d <= max_len), np.ceil(d / max_step), 1).astype(np.int64)
    idx = np.repeat(np.arange(len(d)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    return np.vstack([xy[idx] + (xy[idx + 1] - xy[idx]) * t[:, None], xy[-1:]]), int((d > max_len).sum())


def load():
    """Read the raw archive. Returns (contour_pts (n,3), spots (m,3), info), all in EPSG:5186."""
    z, names = shp.open_zip(ROOT / SRC["zip"])
    prj = z.read(names[SRC["contour"] + ".prj"]).decode()
    for token in SRC["prj_must_contain"]:  # guard: the file really is in the CRS the config claims
        if token not in prj:
            raise ValueError(f"contour .prj does not match configured EPSG:{SRC['epsg']} (missing {token})")
    to_tm = Transformer.from_crs(SRC["epsg"], EPSG, always_xy=True)

    lines = shp.read_polylines(z.read(names[SRC["contour"] + ".shp"]))
    values = shp.read_dbf(z.read(names[SRC["contour"] + ".dbf"]), ["CONT"])["CONT"]
    chunks, long_segments, raw_vertices = [], 0, 0
    for parts, value in zip(lines, values):
        for xy in parts:
            raw_vertices += len(xy)
            if len(xy) > 1:
                xy, n_long = _densify(xy, SRC["densify_m"], SRC["max_segment_m"])
                long_segments += n_long
            chunks.append(np.column_stack([xy, np.full(len(xy), value)]))
    pts = np.concatenate(chunks)
    pts[:, 0], pts[:, 1] = to_tm.transform(pts[:, 0], pts[:, 1])
    # One point per (thin_m cell, contour value): removes redundant vertices, keeps every contour.
    key = np.column_stack([np.floor(pts[:, :2] / SRC["thin_m"]), pts[:, 2] * 10]).astype(np.int64)
    _, keep = np.unique(key, axis=0, return_index=True)
    pts = pts[np.sort(keep)]

    sxy = shp.read_points(z.read(names[SRC["spot"] + ".shp"]))
    sh = shp.read_dbf(z.read(names[SRC["spot"] + ".dbf"]), ["NUME"])["NUME"]
    se, sn = to_tm.transform(sxy[:, 0], sxy[:, 1])
    spots = np.column_stack([se, sn, sh])
    spots = spots[np.isfinite(spots).all(axis=1)]
    # A ground point cannot differ from the contour beside it by more than one interval plus a 45 deg slope.
    dist, nearest = cKDTree(pts[:, :2]).query(spots[:, :2])
    conflict = np.abs(spots[:, 2] - pts[nearest, 2]) > SRC["contour_interval_m"] + dist
    spots = spots[~conflict]
    # Elevated structures (viaducts, bridge decks): on locally flat ground, a point far from the median of
    # everything around it, with no contour close by that agrees with it, is not ground.
    tree = cKDTree(np.vstack([pts[:, :2], spots[:, :2]]))
    heights = np.concatenate([pts[:, 2], spots[:, 2]])
    near_dist, near_idx = cKDTree(pts[:, :2]).query(spots[:, :2])
    supported = (near_dist < 30.0) & (np.abs(spots[:, 2] - pts[near_idx, 2]) <= SRC["contour_interval_m"])
    elevated = np.zeros(len(spots), bool)
    for i, around in enumerate(tree.query_ball_point(spots[:, :2], r=SRC["spot_check_radius_m"])):
        z = heights[[j for j in around if j != len(pts) + i]]
        if len(z) >= 5:
            p10, p50, p90 = np.percentile(z, [10, 50, 90])
            elevated[i] = (p90 - p10 < SRC["spot_flat_range_m"]) and (abs(spots[i, 2] - p50) > SRC["spot_max_residual_m"])
    elevated &= ~supported
    spots = spots[~elevated]
    info = {"contour_records": len(lines), "contour_vertices_raw": raw_vertices,
            "contour_points_used": len(pts), "contour_min_m": float(values.min()),
            "contour_max_m": float(values.max()), "long_segments_not_densified": long_segments,
            "spot_heights": len(spots), "spot_heights_rejected_conflict_with_contour": int(conflict.sum()),
            "spot_heights_rejected_elevated_structure": int(elevated.sum()),
            "source_crs": f"EPSG:{SRC['epsg']}",
            "datum_transformation": to_tm.description, "datum_transformation_accuracy_m": to_tm.accuracy}
    return pts, spots, info


def split_holdout(spots):
    """(build, holdout) split of the spot heights; seeded so every run holds out the same points."""
    rng = np.random.default_rng(SRC["holdout_seed"])
    held = rng.random(len(spots)) < SRC["holdout_fraction"]
    return spots[~held], spots[held]


def interpolate(points, extent, spacing, block_m=4000.0, margin_m=1000.0, max_edge_m=500.0, progress=None):
    """Height grid (vertex-registered, row 0 = north) from scattered (E, N, H) points. NaN = no data.

    Returns (grid, seam): seam is the largest disagreement between neighbouring blocks on the
    samples they share. It must be ~0, otherwise the block margin is too small for the data.
    """
    cols = int(round((extent["e_max"] - extent["e_min"]) / spacing)) + 1
    rows = int(round((extent["n_max"] - extent["n_min"]) / spacing)) + 1
    out = np.full((rows, cols), np.nan, np.float32)
    points = points[np.argsort(points[:, 1])]
    step = int(round(block_m / spacing))
    seam_worst, done = 0.0, 0
    for r0 in range(0, rows - 1, step):
        r1 = min(r0 + step, rows - 1)
        n_hi, n_lo = extent["n_max"] - r0 * spacing, extent["n_max"] - r1 * spacing
        a, b = np.searchsorted(points[:, 1], [n_lo - margin_m, n_hi + margin_m])
        band = points[a:b]
        for c0 in range(0, cols - 1, step):
            c1 = min(c0 + step, cols - 1)
            e_lo, e_hi = extent["e_min"] + c0 * spacing, extent["e_min"] + c1 * spacing
            sel = band[(band[:, 0] >= e_lo - margin_m) & (band[:, 0] <= e_hi + margin_m)]
            done += 1
            if progress:
                progress(done)
            if len(sel) < 4:
                continue
            centre = sel[:, :2].mean(axis=0)  # local coordinates keep the triangulation well conditioned
            tri = Delaunay(sel[:, :2] - centre)
            ee, nn = np.meshgrid(extent["e_min"] + np.arange(c0, c1 + 1) * spacing - centre[0],
                                 extent["n_max"] - np.arange(r0, r1 + 1) * spacing - centre[1])
            query = np.column_stack([ee.ravel(), nn.ravel()])
            simplex = tri.find_simplex(query)
            corners = tri.points[tri.simplices]                                   # (m, 3, 2)
            longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
            ok = (simplex >= 0) & (longest[simplex] <= max_edge_m)
            t = tri.transform[simplex[ok]]                                        # barycentric transform
            b2 = np.einsum("nij,nj->ni", t[:, :2], query[ok] - t[:, 2])
            bary = np.column_stack([b2, 1.0 - b2.sum(axis=1)])
            block = np.full(len(query), np.nan, np.float32)
            block[ok] = (bary * sel[tri.simplices[simplex[ok]], 2]).sum(axis=1)
            block = block.reshape(ee.shape)
            old = out[r0:r1 + 1, c0:c1 + 1]
            both = np.isfinite(old) & np.isfinite(block)   # samples shared with blocks already written
            if both.any():
                seam_worst = max(seam_worst, float(np.abs(old[both] - block[both]).max()))
            out[r0:r1 + 1, c0:c1 + 1] = np.where(np.isfinite(old), old, block)
    return out, seam_worst


def sample_bilinear(grid, extent, spacing, e, n):
    """Bilinear sample of a vertex-registered grid at points; NaN outside or next to missing data."""
    c = (np.asarray(e) - extent["e_min"]) / spacing
    r = (extent["n_max"] - np.asarray(n)) / spacing
    ok = (c >= 0) & (c <= grid.shape[1] - 1) & (r >= 0) & (r <= grid.shape[0] - 1)
    c0 = np.clip(np.floor(c).astype(int), 0, grid.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, grid.shape[0] - 2)
    u, v = r - r0, c - c0
    z = (grid[r0, c0] * (1 - u) * (1 - v) + grid[r0, c0 + 1] * (1 - u) * v
         + grid[r0 + 1, c0] * u * (1 - v) + grid[r0 + 1, c0 + 1] * u * v)
    return np.where(ok, z, np.nan)
