"""Ground height under buildings: the terrain MESH height (master grid, with the road fit applied where the
road model lowered or raised the mesh), bilinear between the 10 m grid vertices."""
import json

import numpy as np
import rasterio

from stg.config import ROOT


class Ground:
    def __init__(self):
        meta = json.loads((ROOT / "data" / "processed" / "master_meta.json").read_text(encoding="utf-8"))
        self.e0, self.n1, self.d = meta["extent"]["e_min"], meta["extent"]["n_max"], meta["spacing_m"]
        with rasterio.open(ROOT / "data" / "processed" / "master_dem.tif") as src:
            h = src.read(1)
        fit_path = ROOT / "data" / "roads" / "tiles" / "terrain_fit.tif"
        self.fitted = fit_path.exists()
        if self.fitted:
            with rasterio.open(fit_path) as src:
                fit = src.read(1)
            h = np.where(np.isfinite(fit), fit, h)
        self.h = h.astype(np.float32)

    def at(self, e, n):
        """Heights at EPSG:5186 points (arrays)."""
        c = (np.asarray(e, float) - self.e0) / self.d
        r = (self.n1 - np.asarray(n, float)) / self.d
        c0 = np.clip(np.floor(c).astype(int), 0, self.h.shape[1] - 2)
        r0 = np.clip(np.floor(r).astype(int), 0, self.h.shape[0] - 2)
        fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
        h = self.h
        return (h[r0, c0] * (1 - fc) * (1 - fr) + h[r0, c0 + 1] * fc * (1 - fr)
                + h[r0 + 1, c0] * (1 - fc) * fr + h[r0 + 1, c0 + 1] * fc * fr)

    def under(self, poly):
        """(min, mean, max) ground height over a footprint: its vertices plus a 5 m sample grid inside it."""
        xy = np.asarray(poly.exterior.coords)
        x0, y0, x1, y1 = poly.bounds
        if max(x1 - x0, y1 - y0) > 8.0:
            import shapely
            gx, gy = np.meshgrid(np.arange(x0 + 2.5, x1, 5.0), np.arange(y0 + 2.5, y1, 5.0))
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            if len(pts):
                inside = shapely.contains_xy(poly, pts[:, 0], pts[:, 1])
                xy = np.vstack([xy, pts[inside]])
        z = self.at(xy[:, 0], xy[:, 1])
        return float(z.min()), float(z.mean()), float(z.max())
