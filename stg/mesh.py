"""Heightfield -> triangle mesh maths. Pure NumPy so it runs both in the GIS
environment and inside Blender's bundled Python; the Blender builder and the
validator use these same functions, so what is validated is what is built.

Grid convention: h[row, col], row 0 = north edge, col 0 = west edge.
Local mesh frame (Blender): x = col * spacing (east), y = (rows-1-row) * spacing (north), z = height.
"""
import numpy as np


def diagonal_choice(h):
    """Per-cell diagonal: True = NW-SE, False = NE-SW (the one with less height change)."""
    a, b, c, d = h[:-1, :-1], h[:-1, 1:], h[1:, :-1], h[1:, 1:]
    return np.abs(a - d) <= np.abs(b - c)


def grid_vertices(h, spacing):
    rows, cols = h.shape
    x = np.arange(cols, dtype=np.float32) * spacing
    y = (rows - 1 - np.arange(rows, dtype=np.float32)) * spacing
    xx, yy = np.meshgrid(x, y)
    return np.stack([xx, yy, h.astype(np.float32)], axis=-1).reshape(-1, 3)


def grid_triangles(h):
    """(n_tri, 3) vertex indices, counter-clockwise seen from above."""
    rows, cols = h.shape
    idx = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    nwse = diagonal_choice(h)
    t1 = np.where(nwse[..., None], np.stack([a, c, d], -1), np.stack([a, c, b], -1))
    t2 = np.where(nwse[..., None], np.stack([a, d, b], -1), np.stack([b, c, d], -1))
    return np.concatenate([t1.reshape(-1, 3), t2.reshape(-1, 3)])


def surface_height(h, frow, fcol):
    """Exact height of the triangulated surface at fractional grid positions."""
    rows, cols = h.shape
    r = np.clip(np.floor(frow).astype(int), 0, rows - 2)
    c = np.clip(np.floor(fcol).astype(int), 0, cols - 2)
    u, v = frow - r, fcol - c  # u: southwards, v: eastwards, both 0..1
    a, b, cc, d = h[r, c], h[r, c + 1], h[r + 1, c], h[r + 1, c + 1]
    nwse = np.abs(a - d) <= np.abs(b - cc)
    z_nwse = np.where(u >= v, a + (cc - a) * u + (d - cc) * v, a + (b - a) * v + (d - b) * u)
    z_nesw = np.where(u + v <= 1, a + (cc - a) * u + (b - a) * v, d + (cc - d) * (1 - v) + (b - d) * (1 - u))
    return np.where(nwse, z_nwse, z_nesw)


def heightfield_normals(h, spacing):
    """Unit normals (rows, cols, 3) in the Blender frame from central differences.

    Call it on the whole master grid (not per tile) so normals match across tile edges.
    """
    dz_dsouth, dz_deast = np.gradient(h.astype(np.float64), spacing)  # row axis points south
    n = np.stack([-dz_deast, dz_dsouth, np.ones_like(dz_deast)], axis=-1)  # (-dz/dx, -dz/dy_north, 1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n.astype(np.float32)


def slope_degrees(h, spacing):
    dz_dr, dz_dc = np.gradient(h.astype(np.float64), spacing)
    return np.degrees(np.arctan(np.hypot(dz_dr, dz_dc)))


def lod_edge_deviation(h, step):
    """Largest vertical gap between this tile's LOD0 border and its `step` LOD border.

    This bounds the crack that can open against a neighbour shown at another LOD,
    so it is the minimum skirt depth that is guaranteed to hide it.
    """
    worst = 0.0
    for edge in (h[0], h[-1], h[:, 0], h[:, -1]):
        pos = np.arange(edge.size)
        worst = max(worst, float(np.max(np.abs(edge - np.interp(pos, pos[::step], edge[::step])))))
    return worst


def tile_mesh(data, step, spacing):
    """(verts, tris, normals, colors uint8 sRGB) of one tile at LOD stride `step`.

    Grid vertices come first (row-major from the north-west corner); for tiles cut by the
    city boundary the cut vertices follow and `tris` is the clipped triangle list.
    """
    h = data["height"][::step, ::step]
    verts = grid_vertices(h, spacing * step)
    normals = data["normal"][::step, ::step].reshape(-1, 3)
    colors = data["color"][::step, ::step].reshape(-1, 3)
    if f"clip{step}_tris" not in data:
        return verts, grid_triangles(h), normals, colors
    return (np.concatenate([verts, data[f"clip{step}_xyz"]]), data[f"clip{step}_tris"],
            np.concatenate([normals, data[f"clip{step}_nrm"]]), np.concatenate([colors, data[f"clip{step}_rgb"]]))


def compact(tris, *arrays):
    """Drop vertices no triangle uses. Returns (tris, *arrays) re-indexed."""
    used, inverse = np.unique(tris, return_inverse=True)
    return (inverse.reshape(tris.shape).astype(np.int32), *[a[used] for a in arrays])


def boundary_edges(tris):
    """Edges used by exactly one triangle, directed as in that triangle (interior on the left)."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    return e[counts[inverse.ravel()] == 1]


def split_edges(verts, edges, size, tol=1e-3):
    """(tile-border edges, city-rim edges): an edge lying on one side of the tile box is a tile border."""
    a, b = verts[edges[:, 0]], verts[edges[:, 1]]
    on_box = np.zeros(len(edges), bool)
    for axis in (0, 1):
        for value in (0.0, size):
            on_box |= (np.abs(a[:, axis] - value) < tol) & (np.abs(b[:, axis] - value) < tol)
    return edges[on_box], edges[~on_box]


def skirt(verts, normals, colors, edges, depth, offset):
    """Downward strip under tile-border edges; hides LOD cracks. New vertices start at index `offset`."""
    low = verts[edges.ravel()].copy()
    low[:, 2] -= depth
    la = offset + np.arange(len(edges)) * 2
    tris = np.concatenate([np.stack([edges[:, 0], la, la + 1], -1), np.stack([edges[:, 0], la + 1, edges[:, 1]], -1)])
    return low, tris.astype(np.int32), normals[edges.ravel()], colors[edges.ravel()]


def rim(verts, edges, base_z, color, offset=0):
    """Vertical wall from the city-boundary edges down to base_z (own vertices, outward normals)."""
    a, b = verts[edges[:, 0]], verts[edges[:, 1]]
    out = np.stack([b[:, 1] - a[:, 1], -(b[:, 0] - a[:, 0]), np.zeros(len(a))], -1)  # right of a->b = outside
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    la, lb = a.copy(), b.copy()
    la[:, 2] = lb[:, 2] = base_z
    wall = np.stack([a, b, la, lb], axis=1).reshape(-1, 3).astype(np.float32)
    i = offset + np.arange(len(edges)) * 4
    tris = np.concatenate([np.stack([i, i + 2, i + 3], -1), np.stack([i, i + 3, i + 1], -1)])
    return (wall, tris.astype(np.int32), np.repeat(out, 4, axis=0).astype(np.float32),
            np.tile(np.asarray(color, np.uint8), (len(wall), 1)))
