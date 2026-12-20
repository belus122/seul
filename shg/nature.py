"""Surroundings of a site: trees on wooded ground, draped ground surfaces (palace yards, tomb lawns).

Trees go on ESA WorldCover 'tree cover' cells (master_landcover) inside the site boundary, on a jittered grid,
kept clear of buildings, walls, paths and water. They show where the site is wooded, not individual trees.
"""
import zlib

import numpy as np
import shapely

from .config import H
from . import terrain

TR = H["trees"]


def trees(site_id, boundary, avoid, ground_kind):
    if boundary is None or boundary.is_empty:
        return [], {}
    rng = np.random.default_rng(zlib.crc32(site_id.encode()))
    spacing = TR["spacing_m"]
    area = boundary.area
    est = area / spacing ** 2
    if est > TR["max_per_site"] * 2.5:
        spacing *= np.sqrt(est / (TR["max_per_site"] * 2.5))
    x0, y0, x1, y1 = boundary.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, spacing), np.arange(y0, y1, spacing))
    P = np.column_stack([X.ravel(), Y.ravel()]) + (rng.random((X.size, 2)) - 0.5) * spacing * 0.8
    ok = shapely.contains_xy(boundary, P[:, 0], P[:, 1])
    P = P[ok]
    ok = terrain.landcover(P[:, 0], P[:, 1]) == terrain.LANDCOVER_TREES
    ok &= ~terrain.water(P[:, 0], P[:, 1])
    P = P[ok]
    if avoid is not None and not avoid.is_empty and len(P):
        blocked = avoid.buffer(TR["clearance_m"])
        shapely.prepare(blocked)
        P = P[~shapely.contains_xy(blocked, P[:, 0], P[:, 1])]
    if len(P) > TR["max_per_site"]:
        P = P[rng.choice(len(P), TR["max_per_site"], replace=False)]
    z = terrain.ground(P[:, 0], P[:, 1])
    lo, hi = TR["height_m"]
    pine = rng.random(len(P)) < TR["pine_share"].get(ground_kind, 0.4)
    out = []
    for (x, y), zz, pn in zip(P, z, pine):
        if np.isnan(zz):
            continue
        out.append(["pine" if pn else "broad", float(x), float(y), float(zz), float(rng.random() * 2 * np.pi),
                    float((lo + rng.random() * (hi - lo)) / 12.0)])
    return out, dict(trees=len(out), spacing_m=round(spacing, 1), source="ESA WorldCover tree cover cells")


def drape(B, poly, material, lods_all=(0, 1), lift=0.3):
    """Ground surface following the master terrain inside 'poly' (holes allowed), raised by 'lift' metres."""
    from scipy.spatial import Delaunay
    if poly is None or poly.is_empty:
        return
    for lod in lods_all:
        step = (5.0, 12.0, 25.0)[lod]
        for part in getattr(poly, "geoms", [poly]):
            if part.area < step * step:
                continue
            bpts = np.vstack([np.asarray(r.segmentize(step).coords)[:-1] for r in [part.exterior, *part.interiors]])
            x0, y0, x1, y1 = part.bounds
            X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
            ins = shapely.contains_xy(part.buffer(-step * 0.3), X.ravel(), Y.ravel())
            pts = np.vstack([bpts, np.column_stack([X.ravel()[ins], Y.ravel()[ins]])])
            if len(pts) < 3:
                continue
            tri = Delaunay(pts).simplices
            cen = pts[tri].mean(axis=1)
            tri = tri[shapely.contains_xy(part.buffer(0.01), cen[:, 0], cen[:, 1])]
            z = terrain.ground(pts[:, 0], pts[:, 1])
            z = np.where(np.isnan(z), np.nanmedian(z), z) + lift
            v = np.column_stack([pts, z])
            nz = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])[:, 2]
            tri[nz < 0] = tri[nz < 0][:, ::-1]
            B.add(material, v, tri, np.column_stack([pts[:, 0] - x0, -(pts[:, 1] - y0)]), flat=False, lods=(lod,))
