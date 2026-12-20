"""Triangle accumulator for building tiles. Pure NumPy + shapely (triangulation).

Frame while building: x = E - tile origin, y = N - tile origin, z = height above the vertical datum (metres).
Everything is flat-shaded (one normal per face, vertices not shared between faces) and grouped by material.
Vertex attributes: position, normal, uv (glTF convention: v runs down the image, so a wall's v is negated),
colour (linear RGB, multiplied with the texture), feature (index of the building in the tile's list).
"""
from collections import defaultdict

import numpy as np
import shapely


def lin(c):
    """sRGB 0..1 -> linear."""
    return np.asarray(c, np.float64) ** 2.2


class Soup:
    def __init__(self):
        self.m = defaultdict(lambda: {"p": [], "uv": [], "c": [], "f": [], "t": [], "n": 0})

    def _add(self, material, pos, uv, colour, feature, tri_of_face):
        """pos (k, q, 3), uv (k, q, 2); tri_of_face: local triangle indices of one face, e.g. [[0,1,2],[0,2,3]]."""
        k, q = pos.shape[:2]
        if not k:
            return
        g = self.m[material]
        g["p"].append(pos.reshape(-1, 3))
        g["uv"].append(np.zeros((k * q, 2)) if uv is None else uv.reshape(-1, 2))
        colour = np.asarray(colour, np.float64)
        g["c"].append(np.broadcast_to(colour if colour.ndim == 1 else np.repeat(colour, q, axis=0), (k * q, 3)).copy())
        g["f"].append(np.full(k * q, feature, np.int64))
        base = g["n"] + np.arange(k)[:, None, None] * q
        g["t"].append((base + np.asarray(tri_of_face)[None]).reshape(-1, 3))
        g["n"] += k * q

    def quads(self, material, pos, uv, colour, feature):
        self._add(material, np.asarray(pos, np.float64).reshape(-1, 4, 3),
                  None if uv is None else np.asarray(uv, np.float64).reshape(-1, 4, 2), colour, feature,
                  [[0, 1, 2], [0, 2, 3]])

    def tris(self, material, pos, uv, colour, feature):
        self._add(material, np.asarray(pos, np.float64).reshape(-1, 3, 3),
                  None if uv is None else np.asarray(uv, np.float64).reshape(-1, 3, 2), colour, feature, [[0, 1, 2]])

    # ------------------------------------------------------------------ building blocks
    def walls(self, material, ring, z0, z1, colour, feature, u=None, v=(0.0, 0.0)):
        """Vertical faces along a ring ((m, 2), not closed; counter-clockwise = faces point outwards).

        u: (m, 2) texture u at the start and end of each edge (None: 0). v: (bottom, top) in texture repeats,
        counted upwards (negated here for glTF)."""
        ring = np.asarray(ring, np.float64)
        a, b = ring, np.roll(ring, -1, axis=0)
        m = len(ring)
        z0 = np.broadcast_to(np.asarray(z0, float), (m,))
        z1 = np.broadcast_to(np.asarray(z1, float), (m,))
        pos = np.empty((m, 4, 3))
        pos[:, 0, :2], pos[:, 1, :2], pos[:, 2, :2], pos[:, 3, :2] = a, b, b, a
        pos[:, 0, 2], pos[:, 1, 2], pos[:, 2, 2], pos[:, 3, 2] = z0, z0, z1, z1
        uv = np.zeros((m, 4, 2))
        if u is not None:
            u = np.asarray(u, float)
            uv[:, 0, 0], uv[:, 1, 0], uv[:, 2, 0], uv[:, 3, 0] = u[:, 0], u[:, 1], u[:, 1], u[:, 0]
        uv[:, 0, 1] = uv[:, 1, 1] = -v[0]
        uv[:, 2, 1] = uv[:, 3, 1] = -v[1]
        self.quads(material, pos, uv, colour, feature)

    def cap(self, material, poly, z, colour, feature, uv_size=None, down=False):
        """Horizontal face over a polygon (holes respected). uv = xy / uv_size."""
        tri = triangulate(poly)
        if not len(tri):
            return
        if down:
            tri = tri[:, ::-1]
        pos = np.dstack([tri, np.full(tri.shape[:2], z)])
        uv = tri / uv_size if uv_size else None
        self.tris(material, pos, uv, colour, feature)

    def box(self, material, centre, size, z0, yaw, colour, feature, top_colour=None):
        """Box of size (along yaw, across, height) with its base centre at 'centre', four sides and a top."""
        ring = rect_ring(centre, size[0], size[1], yaw)
        self.walls(material, ring, z0, z0 + size[2], colour, feature)
        pos = np.column_stack([ring, np.full(4, z0 + size[2])])[None]
        self.quads(material, pos, None, colour if top_colour is None else top_colour, feature)

    def arrays(self):
        """{material: (positions, normals, uvs, colours, features, triangles)} with per-face normals."""
        out = {}
        for mat, g in self.m.items():
            p = np.vstack(g["p"])
            t = np.vstack(g["t"])
            fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            ln = np.linalg.norm(fn, axis=1)
            keep = ln > 1e-9
            t, fn = t[keep], fn[keep] / ln[keep][:, None]
            n = np.zeros_like(p)
            n[t[:, 0]] = n[t[:, 1]] = n[t[:, 2]] = fn        # faces do not share vertices, so this is exact
            out[mat] = (p, n, np.vstack(g["uv"]), np.vstack(g["c"]), np.concatenate(g["f"]), t)
        return out

    def triangles(self):
        return sum(len(t) for g in self.m.values() for t in g["t"])


def rect_ring(centre, length, width, yaw):
    """Counter-clockwise corners of a rectangle; 'length' runs along yaw (radians from east)."""
    u = np.array([np.cos(yaw), np.sin(yaw)]) * length / 2
    w = np.array([-np.sin(yaw), np.cos(yaw)]) * width / 2
    c = np.asarray(centre, float)
    return np.array([c - u - w, c + u - w, c + u + w, c - u + w])


def triangulate(poly):
    """(k, 3, 2) counter-clockwise triangles covering a polygon or multipolygon (constrained Delaunay)."""
    if poly is None or poly.is_empty:
        return np.zeros((0, 3, 2))
    parts = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    if not len(parts):
        return np.zeros((0, 3, 2))
    tri = np.array([np.asarray(t.exterior.coords)[:3] for t in parts])
    a = tri[:, 1] - tri[:, 0]
    b = tri[:, 2] - tri[:, 0]
    cw = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    tri[cw] = tri[cw][:, ::-1]
    return tri


def rings(poly):
    """Exterior (counter-clockwise) and interior (clockwise) rings of a polygon as (m, 2) arrays, unclosed,
    without repeated points. Walls built on them face away from the solid."""
    poly = shapely.geometry.polygon.orient(poly)
    out = []
    for r in [poly.exterior, *poly.interiors]:
        xy = np.asarray(r.coords)[:-1]
        keep = np.hypot(*(xy - np.roll(xy, 1, axis=0)).T) > 0.03
        xy = xy[keep]
        if len(xy) >= 3:
            out.append(xy)
    return out
