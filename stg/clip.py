"""Cut tile meshes along the city boundary, so the terrain has the true outline of Seoul.

Triangles fully inside the city are kept as they are. Triangles the boundary
passes through are cut exactly on it: the new vertices lie on the plane of the
triangle they came from, so the cut adds no height error. Grid vertices keep
their indices; cut vertices are appended after them.
"""
import numpy as np
import shapely
from shapely import affinity

from . import mesh

from .glb import Q_XY as LATTICE_M

MIN_AREA_M2 = 0.05   # slivers smaller than this, or thinner than MIN_WIDTH_M, are dropped
MIN_WIDTH_M = 0.15


def clip_tile(h, normals, colors, spacing, local_city, e_min, n_min):
    """None when the tile needs no cutting, else (tris, extra_xyz, extra_normals, extra_colors).

    h / normals / colors are the tile's grid arrays at the wanted LOD; local_city is the
    city polygon already intersected with the tile box (EPSG:5186).
    """
    n = h.shape[0]
    size = (n - 1) * spacing
    if local_city.area >= size * size - 1e-3:
        return None
    city = affinity.translate(local_city, -e_min, -n_min)
    shapely.prepare(city)
    verts = mesh.grid_vertices(h, spacing).astype(np.float64)
    tris = mesh.grid_triangles(h)
    xy = verts[tris][:, :, :2]
    polys = shapely.polygons(np.concatenate([xy, xy[:, :1]], axis=1))
    whole = shapely.contains(city, polys)
    partial = np.nonzero(shapely.intersects(city, polys) & ~whole)[0]

    piece_xy, parent = [], []
    for idx, part in zip(partial, shapely.intersection(polys[partial], city)):
        for poly in shapely.get_parts(part):
            if poly.geom_type != "Polygon" or poly.area < MIN_AREA_M2:
                continue
            cut = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
            if len(cut):
                c = shapely.get_coordinates(cut).reshape(-1, 4, 2)[:, :3]
                piece_xy.append(c)
                parent.append(np.full(len(c), idx))
    if not piece_xy:
        return tris[whole], np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    # Cut vertices are snapped to the GLB lattice now, so a sliver that would collapse or flip
    # when the file is written is recognised and dropped here instead.
    piece_xy, parent = np.round(np.concatenate(piece_xy) / LATTICE_M) * LATTICE_M, np.concatenate(parent)
    a, b, c = piece_xy[:, 0], piece_xy[:, 1], piece_xy[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    longest = np.maximum.reduce([np.hypot(*(b - a).T), np.hypot(*(c - b).T), np.hypot(*(a - c).T)])
    good = (np.abs(area2) > 2 * MIN_AREA_M2) & (np.abs(area2) > longest * MIN_WIDTH_M)
    piece_xy, parent, area2 = piece_xy[good], parent[good], area2[good]
    piece_xy[area2 < 0] = piece_xy[area2 < 0][:, ::-1]                 # counter-clockwise = facing up

    # Height, normal and colour of every piece vertex: barycentric in its parent triangle.
    p = piece_xy.reshape(-1, 2)
    corner = tris[np.repeat(parent, 3)]                                 # (K, 3) grid vertex indices
    A, B, C = (verts[corner[:, i]] for i in range(3))
    det = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    wb = ((p[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (p[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])) / det
    wc = ((B[:, 0] - A[:, 0]) * (p[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (p[:, 0] - A[:, 0])) / det
    w = np.clip(np.column_stack([1.0 - wb - wc, wb, wc]), 0.0, 1.0)
    z = (w * np.column_stack([A[:, 2], B[:, 2], C[:, 2]])).sum(axis=1)
    flat_n, flat_c = normals.reshape(-1, 3), colors.reshape(-1, 3).astype(np.float32)
    nrm = (w[:, :, None] * flat_n[corner]).sum(axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    rgb = (w[:, :, None] * flat_c[corner]).sum(axis=1)

    # Piece vertices that sit on a grid vertex reuse it; the rest become new vertices (deduplicated).
    gc, gr = p[:, 0] / spacing, p[:, 1] / spacing
    on_grid = (np.abs(gc - np.round(gc)) < 1e-6) & (np.abs(gr - np.round(gr)) < 1e-6)
    index = np.empty(len(p), np.int64)
    index[on_grid] = ((n - 1 - np.round(gr[on_grid])) * n + np.round(gc[on_grid])).astype(np.int64)
    key = np.round(p[~on_grid], 3)
    uniq, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    index[~on_grid] = n * n + inverse.ravel()
    pick = np.nonzero(~on_grid)[0][first]
    extra_xyz = np.column_stack([p[pick], z[pick]]).astype(np.float32)
    pieces = index.reshape(-1, 3)
    pieces = pieces[(pieces[:, 0] != pieces[:, 1]) & (pieces[:, 1] != pieces[:, 2]) & (pieces[:, 0] != pieces[:, 2])]
    return (np.concatenate([tris[whole], pieces]).astype(np.int32), extra_xyz,
            nrm[pick].astype(np.float32), np.round(rgb[pick]).astype(np.uint8))
