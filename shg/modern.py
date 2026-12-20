"""Modern (근대) masonry buildings and present-day context buildings inside heritage sites.

Height, roof shape and parts come from OSM 3D tags when mapped (height, min_height, building:levels,
roof:shape, roof:height, building:part). Otherwise the site style in config/heritage.json 'modern_styles' gives
the facade material, roof form and storey count, flagged as estimates. Walls carry a window-bay facade texture
(3.6 m x one 3.8 m storey), so storey lines follow the real height.
"""
import numpy as np
import shapely

from . import terrain
from .config import H

STOREY_M = 3.8
STYLES = H.get("modern_styles", {})
DEFAULT = {"facade": "facade_brick", "roof": "hipped", "roof_material": "slate", "levels": 2}
CONTEXT = {"facade": "facade_plaster", "roof": "flat", "roof_material": "concrete", "levels": 1}


def parse_m(v):
    try:
        return float(str(v).replace("m", "").strip().split(";")[0])
    except (TypeError, ValueError):
        return None


def heights(tags, style):
    """(min height, wall height, roof height, sources)."""
    src = {}
    h = parse_m(tags.get("height"))
    lv = parse_m(tags.get("building:levels"))
    rh = parse_m(tags.get("roof:height"))
    mn = parse_m(tags.get("min_height")) or 0.0
    if h:
        src["height"] = "osm height"
    elif lv:
        h = lv * STOREY_M + 1.0
        src["height"] = "osm building:levels"
    else:
        h = style["levels"] * STOREY_M + 1.0
        src["height"] = "estimated (style storeys)"
    shape = tags.get("roof:shape") or style["roof"]
    src["roof"] = "osm roof:shape" if tags.get("roof:shape") else "estimated (style)"
    if rh is None:
        rh = 0.0 if shape == "flat" else None
    return mn, h, rh, shape, src


def straight_roof(B, poly, z0, shape, mat, rh, lods):
    """Hipped / gabled / pyramidal / dome roof on a footprint. Rectangles get exact planes, other shapes a
    distance-field roof (equal slope)."""
    from scipy.spatial import Delaunay
    rect = poly.minimum_rotated_rectangle
    fill = poly.area / max(rect.area, 1e-9)
    c = np.asarray(rect.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    L, D = np.linalg.norm(e0), np.linalg.norm(e1)
    if L < D:
        c = np.roll(c, -1, axis=0)
        e0, e1 = c[1] - c[0], c[2] - c[1]
        L, D = D, L
    slope = np.tan(np.radians(52 if shape in ("gabled", "steep_gabled") and mat == "slate" and rh is None and D < 25 else 28))
    if shape == "dome":
        r = np.sqrt(poly.area / np.pi) * 0.85
        cc = np.array(poly.centroid.coords[0])
        v, t = [], []
        segs, rings = 20, 6
        for i in range(rings + 1):
            a = np.pi / 2 * i / rings
            for k in range(segs + 1):
                b = 2 * np.pi * k / segs
                v.append([cc[0] + r * np.cos(a) * np.cos(b), cc[1] + r * np.cos(a) * np.sin(b), z0 + (rh or r) * np.sin(a)])
        n = segs + 1
        for i in range(rings):
            for k in range(segs):
                a0 = i * n + k
                t += [[a0, a0 + 1, a0 + 1 + n], [a0, a0 + 1 + n, a0 + n]]
        B.add("copper", v, t, flat=False, lods=lods)
        return
    if fill >= 0.9 and shape in ("hipped", "gabled", "steep_gabled", "pyramidal", "half-hipped", "mansard"):
        rise = rh if rh is not None else D / 2 * slope
        u = e0 / L
        mid = c.mean(axis=0)
        if shape in ("gabled", "steep_gabled"):
            r0, r1 = (c[0] + c[3]) / 2, (c[1] + c[2]) / 2
            v = [[*c[0], z0], [*c[1], z0], [*c[2], z0], [*c[3], z0], [*r0, z0 + rise], [*r1, z0 + rise]]
            t = [[0, 1, 5], [0, 5, 4], [2, 3, 4], [2, 4, 5], [1, 2, 5], [3, 0, 4]]
        else:
            half = 0.0 if shape == "pyramidal" else max(L - D, 0) / 2
            r0, r1 = mid - u * half, mid + u * half
            v = [[*c[0], z0], [*c[1], z0], [*c[2], z0], [*c[3], z0], [*r0, z0 + rise], [*r1, z0 + rise]]
            t = [[0, 1, 5], [0, 5, 4], [2, 3, 4], [2, 4, 5], [1, 2, 5], [3, 0, 4]]
        v = np.array(v)
        t = np.array(t)
        nz = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])[:, 2]
        vert = np.abs(nz) < 1e-6
        t[nz < 0] = t[nz < 0][:, ::-1]
        if shape in ("gabled", "steep_gabled"):
            # gable ends are walls
            B.add(mat, v, t[~vert], lods=lods)
            from .mesh import orient
            ends = t[vert]
            cen = v.mean(axis=0)
            dirs = v[ends].mean(axis=1) - cen
            B.add("facade_plaster" if mat != "slate" else "brick_red", v, orient(v, ends, dirs), lods=lods)
        else:
            B.add(mat, v, t, lods=lods)
        return
    # generic: distance-field roof
    bpts = np.asarray(poly.exterior.segmentize(3.0).coords)[:-1]
    x0, y0, x1, y1 = poly.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, 3.0), np.arange(y0, y1, 3.0))
    ins = shapely.contains_xy(poly.buffer(-1.0), X.ravel(), Y.ravel())
    pts = np.vstack([bpts, np.column_stack([X.ravel()[ins], Y.ravel()[ins]])])
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(axis=1)
    tri = tri[shapely.contains_xy(poly.buffer(0.01), cen[:, 0], cen[:, 1])]
    d = shapely.distance(poly.exterior, shapely.points(pts))
    cap = rh / slope if rh else None
    z = z0 + np.minimum(d, cap if cap else d.max()) * slope
    v = np.column_stack([pts, z])
    nz = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])[:, 2]
    tri[nz < 0] = tri[nz < 0][:, ::-1]
    B.add(mat, v, tri, lods=lods)


def building(B, poly, tags, style_key=None, context=False, lods_all=(0, 1, 2)):
    style = dict(DEFAULT, **STYLES.get(style_key or "", {})) if not context else CONTEXT
    if tags.get("building") == "greenhouse":
        style = dict(style, facade="glass", roof="gabled", roof_material="glass")
    g = terrain.ground_stats(poly)
    if g is None:
        return None
    gmin, gp25, gmed, gmax = g
    mn, h, rh, shape, src = heights(tags, style)
    base = gmed + mn
    top = gmed + h if not rh else gmed + h - rh
    if shape not in ("flat",) and rh is None:
        top = gmed + h * 0.82
    ring = np.asarray(poly.exterior.coords)[:-1]
    for lod in lods_all:
        L = (lod,)
        B.prism(style["facade"], ring, (gmin - 0.6) if mn == 0 else base, top, lods=L, top=(shape == "flat"),
                top_material=style["roof_material"])
        if shape == "flat":
            if lod < 2 and not context:
                B.sweep(style["facade"], np.column_stack([np.vstack([ring, ring[:1]]), np.full(len(ring) + 1, top)]),
                        [(-0.25, 0), (-0.25, 0.9), (0.25, 0.9), (0.25, 0)], lods=L, closed_path=False)
        else:
            straight_roof(B, poly, top, shape, style["roof_material"], rh, L)
    return dict(height_m=round(h, 2), roof=shape, facade=style["facade"], sources=src, context=context)


def arch_monument(B, poly, height, lods_all=(0, 1, 2)):
    """Granite arch gate (독립문): solid block with a round-arched passage, using the city-gate base builder."""
    from .timber import gate_base, mrr_frame
    from .mesh import rect_frame
    centre, yaw, L, D, _ = mrr_frame(poly)
    g = terrain.ground_stats(poly)
    to_xy, U, V = rect_frame(centre, yaw)
    for lod in lods_all:
        gate_base(B, to_xy, L - 1.0, D / 1.05, L, g[0], g[2], g[2] + height, lod)
    return dict(height_m=height, form="arch")
