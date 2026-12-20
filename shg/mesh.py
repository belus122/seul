"""Mesh building blocks. Pure NumPy (+ shapely for polygon triangulation).

Coordinates: Blender frame relative to the world origin (x = E - E0, y = N - N0, z = height above the
vertical datum), metres, float64 while building. UVs: metres for tiling materials, 0..1 for panel materials.

A Chunk is one piece of geometry with ONE material, belonging to one feature (a building, a wall run, a tomb
element) and to a set of LODs. 'flat' chunks get one normal per triangle on export (vertices duplicated),
smooth chunks get averaged vertex normals.
"""
from dataclasses import dataclass, field

import numpy as np
import shapely

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Chunk:
    feature: int
    lods: tuple
    material: str
    v: np.ndarray
    t: np.ndarray
    uv: np.ndarray
    flat: bool = True


@dataclass
class Builder:
    feature: int = 0
    lods: tuple = (0, 1, 2)
    chunks: list = field(default_factory=list)

    def add(self, material, v, t, uv=None, flat=True, lods=None):
        v = np.asarray(v, np.float64).reshape(-1, 3)
        t = np.asarray(t, np.int64).reshape(-1, 3)
        if not len(t):
            return
        if uv is None:
            uv = auto_uv(v, t)
            v, t = v[t].reshape(-1, 3), np.arange(len(t) * 3).reshape(-1, 3)
            flat = True
        self.chunks.append(Chunk(self.feature, tuple(lods if lods is not None else self.lods), material, v, t,
                                 np.asarray(uv, np.float64).reshape(-1, 2), flat))

    # ------------------------------------------------------------------ primitives
    def quad(self, material, p0, p1, p2, p3, uv=None, lods=None):
        """p0..p3 counter-clockwise seen from the front."""
        self.add(material, [p0, p1, p2, p3], [[0, 1, 2], [0, 2, 3]], uv, lods=lods)

    def box(self, material, center, size, yaw=0.0, lods=None, top=True, bottom=False):
        """Axis box rotated by yaw (radians, from east towards north) about its vertical axis."""
        cx, cy, cz0 = center
        hu, hv, h = size[0] / 2, size[1] / 2, size[2]
        u = np.array([np.cos(yaw), np.sin(yaw)])
        w = np.array([-np.sin(yaw), np.cos(yaw)])
        ring = [np.array([cx, cy]) + su * hu * u + sv * hv * w for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.prism(material, np.array(ring), cz0, cz0 + h, lods=lods, top=top, bottom=bottom)

    def prism(self, material, ring, z0, z1, lods=None, top=True, bottom=False, side_material=None, top_material=None):
        """Vertical extrusion of a simple polygon ring (k, 2) from z0 to z1 (z0/z1 may be per-vertex arrays)."""
        ring = np.asarray(ring, np.float64)
        if len(ring) > 1 and np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        k = len(ring)
        if k < 3:
            return
        if signed_area(ring) < 0:
            ring = ring[::-1]
            z0 = z0[::-1] if np.ndim(z0) else z0
            z1 = z1[::-1] if np.ndim(z1) else z1
        z0 = np.broadcast_to(np.asarray(z0, float), (k,))
        z1 = np.broadcast_to(np.asarray(z1, float), (k,))
        v = np.vstack([np.column_stack([ring, z0]), np.column_stack([ring, z1])])
        i = np.arange(k)
        j = (i + 1) % k
        t = np.vstack([np.column_stack([i, j, j + k]), np.column_stack([i, j + k, i + k])])
        self.add(side_material or material, v, t, lods=lods)
        if top or bottom:
            tris = triangulate(ring)
            if top:
                self.add(top_material or material, np.column_stack([ring, z1]), tris, lods=lods)
            if bottom:
                self.add(material, np.column_stack([ring, z0]), tris[:, ::-1], lods=lods)

    def cylinder(self, material, x, y, z0, z1, r0, r1=None, segs=10, lods=None, cap=True, bulge=0.0):
        """Round column. bulge > 0 swells the shaft at one third of its height (배흘림)."""
        r1 = r0 if r1 is None else r1
        rings = [0.0, 0.33, 1.0] if bulge else [0.0, 1.0]
        a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
        v, uv = [], []
        for f in rings:
            r = r0 + (r1 - r0) * f + (bulge * r0 if f == 0.33 else 0.0)
            z = z0 + (z1 - z0) * f
            for k in range(segs + 1):
                ang = a[k % segs]
                v.append([x + r * np.cos(ang), y + r * np.sin(ang), z])
                uv.append([k / segs * 2 * np.pi * r0, -(z - z0)])
        v, uv = np.array(v), np.array(uv)
        t = []
        n = segs + 1
        for ri in range(len(rings) - 1):
            for k in range(segs):
                a0, b0 = ri * n + k, ri * n + k + 1
                t += [[a0, b0, b0 + n], [a0, b0 + n, a0 + n]]
        self.add(material, v, t, uv, flat=False, lods=lods)
        if cap:
            ring = np.column_stack([x + r1 * np.cos(a), y + r1 * np.sin(a)])
            self.add(material, np.column_stack([ring, np.full(segs, z1)]), [[0, k, k + 1] for k in range(1, segs - 1)], lods=lods)

    def sweep(self, material, path, profile, lods=None, closed_path=False, u_scale=1.0):
        """Sweep a 2-D profile [(lateral, up)] along a 3-D path (n, 3). Lateral = left of the direction of travel,
        mitred at the joints. UV u = distance along the path, v = distance along the profile."""
        path = np.asarray(path, np.float64)
        prof = np.asarray(profile, np.float64)
        if len(path) < 2:
            return
        lat = path_laterals(path[:, :2], closed_path)
        m = len(prof)
        v = (path[:, None, :] + lat[:, None, :] * prof[None, :, 0:1] * np.array([1, 1, 0])
             + UP[None, None, :] * prof[None, :, 1:2]).reshape(-1, 3)
        dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) * u_scale
        pd = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
        uv = np.column_stack([np.repeat(dist, m), np.tile(-pd, len(path))])
        t = []
        for i in range(len(path) - 1):
            for k in range(m - 1):
                a, b = i * m + k, i * m + k + 1
                c, d = a + m, b + m
                t += [[a, c, d], [a, d, b]]
        self.add(material, v, t, uv, flat=True, lods=lods)


def orient(v, t, direction):
    """Flip triangles whose normal points against 'direction' (3-vector, or (n,3) per triangle)."""
    v = np.asarray(v, float)
    t = np.array(t, np.int64).reshape(-1, 3)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    bad = np.einsum("ij,ij->i", n, np.broadcast_to(np.asarray(direction, float), n.shape)) < 0
    t[bad] = t[bad][:, ::-1]
    return t


def signed_area(ring):
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def triangulate(ring):
    """Triangles (indices into ring) of a simple polygon, counter-clockwise."""
    ring = np.asarray(ring, np.float64)
    k = len(ring)
    if k == 3:
        return np.array([[0, 1, 2]])
    poly = shapely.Polygon(ring)
    if not poly.is_valid:
        poly = poly.buffer(0)
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    index = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(ring)}
    out = []
    for tri in tris:
        c = np.asarray(tri.exterior.coords)[:3]
        ids = [index.get((round(x, 6), round(y, 6))) for x, y in c]
        if None in ids:
            continue
        if signed_area(ring[ids]) < 0:
            ids = ids[::-1]
        out.append(ids)
    return np.array(out, np.int64).reshape(-1, 3)


def path_laterals(xy, closed=False):
    """Unit left-normals at each path vertex, mitred (length 1/cos(half angle), capped)."""
    d = np.diff(xy, axis=0)
    if closed:
        d = np.vstack([d, xy[:1] - xy[-1:]])
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    if closed:
        prev = np.roll(nrm, 1, 0)[:len(xy)]
        cur = nrm[:len(xy)]
    else:
        prev = np.vstack([nrm[:1], nrm])
        cur = np.vstack([nrm, nrm[-1:]])
    m = prev + cur
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    cos = np.clip(np.sum(m * cur, axis=1), 0.5, 1.0)
    out = m / cos[:, None]
    return np.column_stack([out, np.zeros(len(out))])


def auto_uv(v, t):
    """Per-triangle planar UVs in metres: walls along their own horizontal direction (u) and height (v, down),
    near-horizontal faces in plan. Returned per corner (len(t) * 3)."""
    p = v[t]                                   # (k, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    horiz = np.abs(n[:, 2]) > 0.7
    tang = np.column_stack([-n[:, 1], n[:, 0], np.zeros(len(n))])
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    o = v.min(axis=0)
    q = p - o
    u_w = np.einsum("kcj,kj->kc", q, tang)
    v_w = -q[:, :, 2]
    u_h, v_h = q[:, :, 0], -q[:, :, 1]
    u = np.where(horiz[:, None], u_h, u_w)
    vv = np.where(horiz[:, None], v_h, v_w)
    return np.stack([u, vv], -1).reshape(-1, 2)


def rect_frame(center, yaw):
    """Functions mapping local (u along yaw, v left of it) <-> Blender xy."""
    c = np.asarray(center, float)
    U = np.array([np.cos(yaw), np.sin(yaw)])
    V = np.array([-np.sin(yaw), np.cos(yaw)])

    def to_xy(u, v):
        u, v = np.asarray(u, float), np.asarray(v, float)
        return c + u[..., None] * U + v[..., None] * V
    return to_xy, U, V
