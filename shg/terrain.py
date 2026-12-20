"""Ground under the heritage models: the project's master grids (data/processed, EPSG:5186, 10 m vertex grid).

The same grid the terrain tiles are cut from, so a model placed with ground() sits on the terrain the viewer
shows (to within the difference between bilinear and triangle interpolation inside one 10 m cell, < 0.5 m on
gentle ground; every model has a foundation skirt reaching below that).
"""
import functools

import numpy as np
import rasterio

from stg.config import E0, N0, ROOT

P = ROOT / "data" / "processed"
LANDCOVER_TREES = 10          # ESA WorldCover class 'tree cover'


@functools.cache
def _grid(name):
    with rasterio.open(P / f"{name}.tif") as ds:
        a = ds.read(1)
        t = ds.transform
    # vertex-registered: pixel (row r, col c) is the point (x0 + c*dx, y0 - r*dy), x0/y0 = pixel centre of [0, 0]
    return a, t.c + t.a / 2, t.f + t.e / 2, t.a


def ground(x, y):
    """Terrain height at Blender (x, y) (bilinear). NaN outside the grid / where the grid has no data."""
    a, x0, y0, s = _grid("master_dem")
    e = np.asarray(x, float) + E0
    n = np.asarray(y, float) + N0
    c = (e - x0) / s
    r = (y0 - n) / s
    c0 = np.clip(np.floor(c).astype(int), 0, a.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, a.shape[0] - 2)
    fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
    return (a[r0, c0] * (1 - fc) * (1 - fr) + a[r0, c0 + 1] * fc * (1 - fr)
            + a[r0 + 1, c0] * (1 - fc) * fr + a[r0 + 1, c0 + 1] * fc * fr)


def nearest(name, x, y):
    a, x0, y0, s = _grid(name)
    c = np.clip(np.round((np.asarray(x, float) + E0 - x0) / s).astype(int), 0, a.shape[1] - 1)
    r = np.clip(np.round((y0 - (np.asarray(y, float) + N0)) / s).astype(int), 0, a.shape[0] - 1)
    return a[r, c]


def landcover(x, y):
    return nearest("master_landcover", x, y)


def water(x, y):
    return nearest("master_water", x, y) > 0


def ground_stats(poly, step=3.0):
    """(min, p25, median, max) of the ground inside a footprint (Blender-frame shapely polygon)."""
    import shapely
    x0, y0, x1, y1 = poly.bounds
    xs = np.arange(x0, x1 + step, step)
    ys = np.arange(y0, y1 + step, step)
    X, Y = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(poly, X.ravel(), Y.ravel())
    pts = np.column_stack([X.ravel()[inside], Y.ravel()[inside]])
    ring = np.asarray(poly.exterior.coords)
    pts = np.vstack([pts, ring]) if len(pts) else ring
    h = ground(pts[:, 0], pts[:, 1])
    h = h[np.isfinite(h)]
    if not len(h):
        return None
    return float(h.min()), float(np.percentile(h, 25)), float(np.median(h)), float(h.max())
