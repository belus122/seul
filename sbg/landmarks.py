"""Landmark geometry: buildings whose silhouette a textured prism of the footprint cannot give.

A building gets one of these generators when its landmark entry in the district configuration names a 'model'
(the database then stores geometry_type = 'landmark:<model>'). sbg.generate.build hands the building over to
build() here; a model that cannot work from the data it finds returns None and the ordinary generator runs.

    tower     tapered high-rise lofted through the floor-plate outlines mapped as OSM building:part sections,
              with a split crown (Lotte World Tower)
    bowl      stadium: stands between the mapped outer wall and the mapped field outline, a rim whose height
              follows the depth of the stands, a roof canopy
    dome      hall under a curved roof: walls to the eave, a roof surface rising with the distance from the wall
    complex   several mapped volumes on one podium, each with its own height, facade and roof kind
    gate      a monumental gate: two piers under a roof with upswept wings

What is data and what is not (the same split as sbg.generate):
    position, outline, section outlines, heights, floor counts  -> database (footprint, parts, register, OSM tags)
    eave height of a hall, rim profile and seating of a stadium, shape of a crown, colours
                                                                -> assumptions of the model, set in the landmark
                                                                   entry ('estimates') or below; not surveyed
Frame as in sbg.generate: x east, y north from the tile corner, z above the datum.
"""
import numpy as np
import shapely
import shapely.affinity
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.spatial import Delaunay

from . import style as S
from .config import B
from .mesh import lin, rect_ring, rings

CONCRETE = (0.58, 0.58, 0.57)


def config(rec):
    """The landmark entry of a building (config: landmarks[].key == buildings.landmark)."""
    return next((lm for lm in B.get("landmarks", []) if lm["key"] == rec.get("landmark")), {})


def build(rec, part_rows, ctx, soups, fid, origin, far_only=False):
    """Triangle counts per LOD like sbg.generate.build, or None when the model does not apply."""
    model = str(rec.get("geometry_type") or "").split(":", 1)[-1]
    fn = MODELS.get(model)
    if fn is None:
        return None
    before = [s.triangles() for s in soups]
    marks = [{m: (len(g["p"]), g["n"]) for m, g in s.m.items()} for s in soups]
    try:
        ok = fn(rec, part_rows or [], config(rec), ctx, soups, fid, np.asarray(origin, float), far_only)
    except (ValueError, IndexError, shapely.errors.GEOSException) as err:
        ok = False
        print(f"  landmark {rec['building_id']} ({model}): {err}; using the ordinary generator", flush=True)
    if not ok:
        for s, mark in zip(soups, marks):                 # take back whatever a failed model had added
            for m, g in s.m.items():
                k, n = mark.get(m, (0, 0))
                for key in ("p", "uv", "c", "f", "t"):
                    del g[key][k:]
                g["n"] = n
            for m in [m for m, g in s.m.items() if not g["p"]]:
                del s.m[m]
        return None
    return [s.triangles() - b for s, b in zip(soups, before)]


# ---------------------------------------------------------------------------------------------- helpers
def _layout(rec):
    from .generate import params
    return params(rec)


def _local(geom, origin):
    return shapely.affinity.translate(geom, -origin[0], -origin[1])


def _radial(line, centre, angles, far=True):
    """Distance from 'centre' to where the ray at each angle crosses 'line' (farthest or nearest crossing)."""
    reach = 4.0 * max(np.ptp(np.asarray(line.coords)[:, 0]), np.ptp(np.asarray(line.coords)[:, 1]), 1.0)
    out = np.full(len(angles), np.nan)
    for k, a in enumerate(angles):
        hit = shapely.LineString([centre, (centre[0] + reach * np.cos(a), centre[1] + reach * np.sin(a))]).intersection(line)
        if not hit.is_empty:
            xy = shapely.get_coordinates(hit)
            d = np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1])
            out[k] = d.max() if far else d.min()
    if np.isnan(out).all():
        raise ValueError("centre has no view of the outline")
    bad = np.isnan(out)
    if bad.any():
        idx = np.arange(len(out))
        out[bad] = np.interp(idx[bad], idx[~bad], out[~bad], period=len(out))
    return out


def _ring_xy(centre, radius, angles):
    return np.column_stack([centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)])


def _strip(soup, material, lower, upper, colour, fid, u=None, v=None, mask=None, closed=True):
    """Quads between two rows of points (m, 3) that run counter-clockwise. The face normal is
    (direction along the rows) x (direction from 'lower' to 'upper'): rows stacked upwards face outwards, an
    outer row followed by an inner row faces up. u: (m + 1,) texture u at the points; v: (v_lower, v_upper)."""
    m = len(lower)
    j0 = np.arange(m if closed else m - 1)
    j1 = (j0 + 1) % m
    pos = np.stack([lower[j0], lower[j1], upper[j1], upper[j0]], axis=1)
    uv = None
    if u is not None:
        uv = np.zeros((len(j0), 4, 2))
        uv[:, 0, 0] = uv[:, 3, 0] = u[j0]
        uv[:, 1, 0] = uv[:, 2, 0] = u[j0 + 1]
        uv[:, 0, 1] = uv[:, 1, 1] = -v[0]
        uv[:, 2, 1] = uv[:, 3, 1] = -v[1]
    colour = np.asarray(colour, float)
    if colour.ndim == 2:
        colour = colour[j0]
    if mask is not None:
        keep = np.asarray(mask)[j0]
        pos, uv = pos[keep], (None if uv is None else uv[keep])
        colour = colour[keep] if colour.ndim == 2 else colour
    # as triangles, without the ones that have no area (rows that meet in a point): a vertex of a dropped
    # face would be left without a normal
    tri = np.concatenate([pos[:, [0, 1, 2]], pos[:, [0, 2, 3]]])
    tuv = None if uv is None else np.concatenate([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]])
    tcol = np.concatenate([colour, colour]) if colour.ndim == 2 else colour
    _tris(soup, material, tri, tuv, tcol, fid)


def _tris(soup, material, tri, uv, colour, fid):
    """soup.tris for triangles (k, 3, 3) with the degenerate ones removed."""
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    keep = area > 1e-4
    if not keep.any():
        return
    colour = np.asarray(colour, float)
    soup.tris(material, tri[keep], None if uv is None else uv[keep], colour[keep] if colour.ndim == 2 else colour, fid)


def _row(xy, z):
    return np.column_stack([xy, np.broadcast_to(np.asarray(z, float), (len(xy),))])


def _far_colour(ctx, tint, texture):
    return np.clip(lin(tint) * np.asarray(ctx.tex[texture]["mean"]) / 0.80, 0, 1)


def _walls_textured(soup, ctx, poly, texture, bay, z0, z1, storey, colour, fid, rng):
    """Textured walls of a prism: whole bays per edge, whole storeys up the wall."""
    from .generate import _edge_u
    info = ctx.tex[texture]
    floors = max(1, int(round((z1 - z0) / storey)))
    for ring in rings(poly):
        edge = np.roll(ring, -1, axis=0) - ring
        length = np.hypot(edge[:, 0], edge[:, 1])
        soup.walls(texture, ring, z0, z1, colour, fid, _edge_u(length, bay, info["bays"], rng), (0.0, floors / info["floors"]))


def _roof_points(poly, spacing):
    """Points for a curved roof over a polygon: the outline (densified), a grid inside, the inmost point."""
    outline = poly.exterior.segmentize(spacing)
    edge = np.asarray(outline.coords)[:-1]
    x0, y0, x1, y1 = poly.bounds
    gx, gy = np.meshgrid(np.arange(x0 + spacing / 2, x1, spacing), np.arange(y0 + spacing / 2, y1, spacing * 0.866))
    gx[1::2] += spacing / 2
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    inner = poly.buffer(-0.45 * spacing)
    grid = grid[shapely.contains_xy(inner, grid[:, 0], grid[:, 1])] if not inner.is_empty else grid[:0]
    pole = np.asarray(shapely.maximum_inscribed_circle(poly).coords)[0]
    return np.vstack([edge, grid, pole[None]])


def _curved_roof(soup, material, poly, z_eave, rise, colour, fid, spacing, uv_size=None):
    """Roof surface over a polygon whose height grows with the distance from the wall:
    z = eave + rise * (1 - (1 - d / d_max)^2), a paraboloid on a round plan and a vault on a long one."""
    pts = _roof_points(poly, spacing)
    d = shapely.distance(shapely.points(pts), poly.exterior)
    t = np.clip(d / max(d.max(), 1e-6), 0.0, 1.0)
    z = z_eave + rise * (1.0 - (1.0 - t) ** 2)
    tri = Delaunay(pts).simplices
    mid = pts[tri].mean(axis=1)
    tri = tri[shapely.contains_xy(poly.buffer(0.05), mid[:, 0], mid[:, 1])]
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    cw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    tri[cw] = tri[cw][:, ::-1]
    pos = np.dstack([pts[tri], z[tri]])
    _tris(soup, material, pos, None if uv_size is None else pts[tri] / uv_size, colour, fid)


# ---------------------------------------------------------------------------------------------- tower
def _tower(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Tapered tower through mapped sections. The sections are the building:part outlines that contain the
    centre (each stands for the floor plate at its top height); the surface between them is a monotone spline
    per direction, so the silhouette is the mapped taper without the steps. Above the last section the wall
    continues as two shells that part along a seam and end in points (assumed crown shape)."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    centre = np.asarray(foot.centroid.coords[0])
    cpt = shapely.Point(centre)
    limit = 0.08 * foot.area
    sections = sorted(((float(q["height"]), _local(q["poly"], origin)) for q in parts
                       if q["poly"].area > limit and _local(q["poly"], origin).contains(cpt) and float(q["height"]) < height - 20.0),
                      key=lambda s: s[0])
    if len(sections) < 3:
        return False
    tips = [np.asarray(_local(q["poly"], origin).centroid.coords[0]) for q in parts
            if float(q["height"]) >= height - 1.0 and q["poly"].area < limit
            and _local(q["poly"], origin).centroid.distance(cpt) < 0.2 * np.sqrt(foot.area)]
    if len(tips) == 2:                                    # the two crown tips sit on either side of the seam
        phi = float(np.arctan2(*(tips[0] - tips[1])[::-1]))
    else:
        c = np.asarray(foot.minimum_rotated_rectangle.exterior.coords)
        phi = float(np.arctan2(*(c[1] - c[0])[::-1])) + np.pi / 4
    core = [(float(q["height"]), _local(q["poly"], origin)) for q in parts
            if sections[-1][0] < float(q["height"]) < height - 1.0 and _local(q["poly"], origin).contains(cpt)]
    zc = sections[-1][0]                                  # crown starts at the last mapped section
    tint = np.asarray(cfg.get("tint") or S.tint(rec["building_id"], "tower_glass_blue"))
    wall = "curtain"
    info = ctx.tex[wall]
    storey = height / max(int(rec["above_ground_floors"] or 1), 1)
    taper = float(cfg.get("crown_taper", 0.14))

    def surface(n, levels, crown_rows):
        ang = phi + 2 * np.pi * np.arange(n) / n
        radii = [_radial(foot.exterior, centre, ang)]
        zs = [0.0]
        for h, poly in sections:
            r = np.minimum(_radial(poly.exterior, centre, ang), radii[-1])       # a tower does not widen upwards
            if h > zs[-1] + 1.0:
                radii.append(r)
                zs.append(h)
        spline = PchipInterpolator(np.array(zs), np.array(radii), axis=0)
        z = np.linspace(0.0, zc, levels)
        return ang, z, spline(z), crown_rows

    def emit(soup, n, levels, crown_rows, material, textured):
        ang, z, radius, _ = surface(n, levels, crown_rows)
        base = _far_colour(ctx, tint, wall) if not textured else lin(tint)
        seam = np.zeros(n, bool)
        seam[[n // 4 - 1, n // 4, 3 * n // 4 - 1, 3 * n // 4]] = n >= 16
        shade = np.where(seam, 0.62, 1.0)[:, None] * base[None]
        arc = np.hypot(*(np.roll(_ring_xy(centre, radius[0], ang), -1, axis=0) - _ring_xy(centre, radius[0], ang)).T)
        bays = np.maximum(1, np.round(arc / 1.5))
        u = np.concatenate([[0.0], np.cumsum(bays)]) / info["bays"]
        ground = _ring_xy(centre, radius[0], ang)
        _strip(soup, "plain" if textured else material, _row(ground, zb), _row(ground, zg), lin(CONCRETE) if textured else base, fid)
        for i in range(levels - 1):
            band = 0.86 if textured and any(lo <= 0.5 * (z[i] + z[i + 1]) <= hi for lo, hi in cfg.get("belts", [])) else 1.0
            _strip(soup, material, _row(_ring_xy(centre, radius[i], ang), zg + z[i]), _row(_ring_xy(centre, radius[i + 1], ang), zg + z[i + 1]),
                   shade * band, fid, u if textured else None, (z[i] / storey / info["floors"], z[i + 1] / storey / info["floors"]))
        top_ring = _ring_xy(centre, radius[-1], ang)
        deck = shapely.Polygon(top_ring)
        soup.cap("roof" if textured else material, deck, zg + zc, lin((0.44, 0.46, 0.48)), fid, uv_size=4.0 if textured else None)
        for h, poly in core:                              # the mapped core inside the crown
            for ring in rings(poly):
                soup.walls("plain" if textured else material, ring, zg + zc, zg + h, base * 0.8, fid)
            soup.cap("plain" if textured else material, poly, zg + h, base * 0.7, fid)
        # crown: two shells centred on phi and phi + pi; a shell's top edge falls from the full height at its
        # middle to the last section at the seam, so the seam opens upwards
        half = n // 4
        for s in (0, 1):
            cols = (np.arange(-half, half + 1) + s * (n // 2)) % n
            delta = np.arange(-half, half + 1) / half                       # -1 .. 1 across the shell
            top = zc + (height - zc) * (1.0 - np.abs(delta) ** float(cfg.get("crown_notch", 3.0)))
            top[half] = height
            a = ang[cols]
            r0 = radius[-1][cols]
            uu = np.arange(len(cols)) * 2.0 / info["bays"] if textured else None
            for k in range(crown_rows):
                t0, t1 = k / crown_rows, (k + 1) / crown_rows
                z0, z1 = zc + t0 * (top - zc), zc + t1 * (top - zc)
                ra, rb = r0 * (1 - taper * (z0 - zc) / (height - zc)), r0 * (1 - taper * (z1 - zc) / (height - zc))
                lo, hi = _row(_ring_xy(centre, ra, a), zg + z0), _row(_ring_xy(centre, rb, a), zg + z1)
                _strip(soup, material, lo, hi, base, fid, uu, (z0.mean() / storey / info["floors"], z1.mean() / storey / info["floors"]), closed=False)
                lo_in, hi_in = _row(_ring_xy(centre, ra - 0.5, a), zg + z0), _row(_ring_xy(centre, rb - 0.5, a), zg + z1)
                _strip(soup, "plain" if textured else material, hi_in, lo_in, base * 0.55, fid, closed=False)

    lod0, lod1, lod2 = soups
    emit(lod2, 16, 9, 2, "far", False)
    if not far_only:
        emit(lod0, 64, 62, 6, wall, True)
        emit(lod1, 32, 26, 3, wall, True)
    return True


# ---------------------------------------------------------------------------------------------- stadium bowl
def _bowl(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Stadium from a footprint with a hole (the field). Around the field's centre: the stands rise from the
    field edge to the back of the footprint ring, the outer wall ends in a rim whose height follows the depth
    of the stands (deep stands are tall: the high sides of an oval, the infield of a ballpark), and a canopy
    hangs inwards from the rim where the stands are deep enough. Everything but the two outlines and the
    greatest height is an assumption."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    if not foot.interiors:
        return False
    hole = shapely.Polygon(max(foot.interiors, key=lambda r: shapely.Polygon(r).area))
    centre = np.asarray(hole.centroid.coords[0])
    low = float(cfg.get("low_ratio", 0.6))                # rim height at the shallowest stands / greatest height
    roof_from = float(cfg.get("roof_from", 0.0))          # canopy where the normalised stand depth exceeds this
    cover = float(cfg.get("roof_cover", 0.70))            # canopy reach inwards, as a share of the stand depth
    wall_tint = np.asarray(cfg.get("tint") or (0.80, 0.79, 0.76))
    seats = [lin(c) for c in cfg.get("seat_colours", [(0.20, 0.36, 0.62), (0.62, 0.22, 0.20), (0.82, 0.62, 0.18)])]
    roof_c = lin(cfg.get("roof_colour", (0.86, 0.86, 0.84)))
    info = ctx.tex["panel"]

    def emit(soup, n, detail):
        ang = 2 * np.pi * np.arange(n) / n
        r_in = _radial(hole.exterior, centre, ang, far=False)
        raw = _radial(foot.exterior, centre, ang)
        w = max(3, int(n * 31 / 360) | 1)
        r_out = np.minimum(raw, median_filter(raw, size=w, mode="wrap"))       # annexes stick out: not part of the bowl
        r_out = np.maximum(r_out, r_in + 3.0)
        depth = r_out - r_in
        t = uniform_filter1d(depth, size=w, mode="wrap")
        t = (t - t.min()) / max(np.ptp(t), 1e-6)
        rim = height * (low + (1 - low) * t)
        rim *= height / rim.max()
        z_rim = zg + rim
        z_seat = zg + 0.62 * rim
        r_seat = r_in + 0.80 * depth
        r_mid = r_in + 0.40 * depth
        z_mid = zg + 1.5 + 0.42 * (z_seat - zg - 1.5)
        canopy = t >= roof_from
        r_can = r_out - cover * depth
        z_can = z_rim - 0.10 * depth * cover
        P = lambda r, z: _row(_ring_xy(centre, r, ang), z)
        if detail is None:                                 # far: outer wall and the top of canopy or stands
            base = np.clip(lin(wall_tint) * np.asarray(info["mean"]) / 0.80, 0, 1)
            _strip(soup, "far", P(r_out, zb), P(r_out, z_rim), base, fid)
            _strip(soup, "far", P(r_out, z_rim), P(r_can, z_can), roof_c, fid, mask=canopy & np.roll(canopy, -1))
            _strip(soup, "far", P(r_out, z_rim), P(r_in, zg + 1.5), seats[0] * 0.8 + 0.1, fid, mask=~(canopy & np.roll(canopy, -1)))
            return
        arc = np.hypot(*(np.roll(_ring_xy(centre, r_out, ang), -1, axis=0) - _ring_xy(centre, r_out, ang)).T)
        u = np.concatenate([[0.0], np.cumsum(np.maximum(1, np.round(arc / 6.0)))]) / info.get("bays", 1)
        wall_c = lin(wall_tint)
        _strip(soup, "plain", P(r_out, zb), P(r_out, zg), lin(CONCRETE), fid)
        _strip(soup, "panel", P(r_out, zg), P(r_out, z_rim), wall_c, fid, u, (0.0, max(1.0, round(height / 8.0))))
        _strip(soup, "plain", P(r_out, z_rim), P(r_out - 0.6, z_rim), wall_c * 0.8, fid)             # top of the wall
        _strip(soup, "plain", P(r_out - 0.6, z_rim), P(r_out - 0.6, z_seat), wall_c * 0.72, fid)     # its inner face
        _strip(soup, "plain", P(r_out - 0.6, z_seat), P(r_seat, z_seat), lin((0.62, 0.62, 0.60)), fid)   # concourse
        # seats: one colour per tier, with every fourth block of the ring in the next colour of the list
        sector = (np.arange(n) * 32 // n)
        col_lo = np.array([seats[1 % len(seats)] if k % 4 == 3 else seats[0] for k in sector])
        col_hi = np.array([seats[2 % len(seats)] if k % 4 == 1 else seats[0] * 0.86 for k in sector])
        _strip(soup, "plain", P(r_seat, z_seat), P(r_mid, z_mid), col_hi, fid)
        _strip(soup, "plain", P(r_mid, z_mid), P(r_in, zg + 1.5), col_lo, fid)
        _strip(soup, "plain", P(r_in, zg + 1.5), P(r_in, zb), lin((0.34, 0.36, 0.38)), fid)          # field wall
        both = canopy & np.roll(canopy, -1)
        _strip(soup, "plain", P(r_out - 0.6, z_rim + 0.02), P(r_can, z_can), roof_c, fid, mask=both)
        if detail:
            _strip(soup, "plain", P(r_can, z_can), P(r_can, z_can - 0.9), roof_c * 0.7, fid, mask=both)
            _strip(soup, "plain", P(r_can, z_can - 0.9), P(r_out - 0.6, z_rim - 1.1), lin((0.52, 0.53, 0.54)), fid, mask=both)
        else:
            _strip(soup, "plain", P(r_can, z_can), P(r_out - 0.6, z_rim + 0.02), lin((0.52, 0.53, 0.54)), fid, mask=both)
        # field
        field = shapely.Polygon(_ring_xy(centre, r_in * 0.84, ang)) if cfg.get("track") else hole
        soup.cap("plain", field, zg + 0.35, lin(cfg.get("field_colour", (0.30, 0.50, 0.26))), fid)
        if cfg.get("track"):
            _strip(soup, "plain", P(r_in, zg + 0.35), P(r_in * 0.84, zg + 0.35), lin((0.62, 0.30, 0.24)), fid)
        # what the footprint has outside the bowl (ramps, annexes): low blocks
        rest = foot.difference(shapely.Polygon(_ring_xy(centre, r_out, ang)).buffer(1.0))
        for g in shapely.get_parts(rest):
            if g.geom_type == "Polygon" and g.area > 60.0:
                for ring in rings(g):
                    soup.walls("plain", ring, zb, zg + float(cfg.get("annex_height", 7.0)), wall_c * 0.9, fid)
                soup.cap("plain", g, zg + float(cfg.get("annex_height", 7.0)), lin((0.60, 0.60, 0.58)), fid)

    lod0, lod1, lod2 = soups
    emit(lod2, 32, None)
    if not far_only:
        emit(lod0, 120, True)
        emit(lod1, 60, False)
    return True


# ---------------------------------------------------------------------------------------------- hall under a curved roof
def _dome(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Hall: walls to the eave, then a roof that rises with the distance from the wall. The greatest height is
    the database height; the share of it that is roof ('rise_ratio') is an assumption."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    foot = shapely.Polygon(foot.exterior)                  # courtyards are ignored under one roof
    rise = height * float(cfg.get("rise_ratio", 0.35))
    eave = zg + height - rise
    st = S.STYLES.get(cfg.get("style") or rec["model_type"], S.STYLES["cultural"])
    tint = np.asarray(cfg.get("tint") or S.tint(rec["building_id"], cfg.get("style") or "cultural"))
    roof_mat = cfg.get("roof_material", "plain")
    roof_c = lin(cfg.get("roof_colour", (0.84, 0.85, 0.86)))
    lod0, lod1, lod2 = soups
    coarse = foot.simplify(1.2, preserve_topology=True)
    for ring in rings(coarse):
        lod2.walls("far", ring, zb, eave, _far_colour(ctx, tint, st["wall"]), fid)
    far_roof = roof_c if roof_mat == "plain" else np.clip(roof_c * np.asarray(ctx.tex[roof_mat]["mean"]) / 0.8, 0, 1)
    _curved_roof(lod2, "far", coarse, eave, rise, far_roof, fid, max(18.0, np.sqrt(foot.area) / 5))
    if far_only:
        return True
    fine = foot.simplify(0.15, preserve_topology=True)
    storey = max(3.5, (eave - zg) / max(1, round((eave - zg) / 5.0)))
    for soup, spacing in ((lod0, max(5.0, np.sqrt(foot.area) / 16)), (lod1, max(9.0, np.sqrt(foot.area) / 9))):
        for ring in rings(fine):
            soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
        _walls_textured(soup, ctx, fine, st["wall"], st["bay"], zg, eave - 0.6, storey, lin(tint), fid, S.rng(rec["building_id"], 2))
        for ring in rings(fine):
            soup.walls("plain", ring, eave - 0.6, eave, lin(tint) * 0.85, fid)       # eave band
        _curved_roof(soup, roof_mat, fine, eave, rise, roof_c, fid, spacing, uv_size=None if roof_mat == "plain" else 3.0)
    return True


# ---------------------------------------------------------------------------------------------- several volumes on a podium
def _complex(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Mapped volumes (building:part outlines) on a podium. Heights come from the landmark entry's 'volumes'
    (keyed by the part's OSM id; register or reference values) or else from the part itself; a volume may
    have a facade style of its own and a curved roof. Taller volumes are cut out of lower ones."""
    from .generate import _flat_roof
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    roles = cfg.get("volumes", {})
    vols = []
    for q in parts:
        role = roles.get(q["source_id"], {})
        vols.append((float(role.get("top", q["height"])), _local(q["poly"], origin).intersection(foot), role, q["source_id"]))
    if not vols:
        return False
    scale = height / max(v[0] for v in vols)               # the tallest volume is the database height
    vols.sort(key=lambda v: -v[0])
    taken = shapely.Polygon()
    pieces = []
    for top, poly, role, sid in vols:
        poly = poly.difference(taken.buffer(0.05)) if not taken.is_empty else poly
        for g in shapely.get_parts(poly):
            if g.geom_type == "Polygon" and g.area > 30.0:
                pieces.append((top * scale, g, role, sid))
        taken = taken.union(poly)
    podium = float(cfg.get("podium_height", min(v[0] for v in vols))) * scale
    for g in shapely.get_parts(foot.difference(taken.buffer(0.05))):
        if g.geom_type == "Polygon" and g.area > 30.0:
            pieces.append((podium, g, {}, "podium"))
    lod0, lod1, lod2 = soups
    base_style = rec["model_type"] if rec["model_type"] in S.STYLES else "retail_box"
    for top, g, role, sid in pieces:
        style = role.get("style", base_style)
        st = S.STYLES[style]
        tint = np.asarray(role.get("tint") or cfg.get("tint") or S.tint(rec["building_id"] + sid, style))
        curved = role.get("roof") == "curved"
        rise = float(role.get("rise", 0.0)) * scale if curved else 0.0
        eave = zg + top - rise
        coarse = g.simplify(1.2, preserve_topology=True)
        solid = shapely.Polygon(coarse.exterior)
        for ring in rings(coarse):
            lod2.walls("far", ring, zb, eave, _far_colour(ctx, tint, st["wall"]), fid)
        roof_c = lin(role.get("roof_colour", (0.60, 0.61, 0.62)))
        if curved:
            mat = role.get("roof_material", "plain")
            _curved_roof(lod2, "far", solid, eave, rise, roof_c if mat == "plain" else np.clip(roof_c * np.asarray(ctx.tex[mat]["mean"]) / 0.8, 0, 1),
                         fid, max(20.0, np.sqrt(g.area) / 5))
        else:
            lod2.cap("far", coarse, eave, roof_c, fid)
        if far_only:
            continue
        fine = g.simplify(0.15, preserve_topology=True)
        floors = max(1, int(role.get("floors", round((eave - zg) / (4.0 if style in ("hotel", "officetel") else 5.0)))))
        storey = (eave - zg) / floors
        q = dict(p, top=eave, par=0.9 if not curved else 0.0, floors=floors, storey=(eave - zg - (0.9 if not curved else 0.0)) / floors, h=eave - zg)
        from .generate import _mrr, _walls
        _, long_l, _, yaw = _mrr(fine)
        for k, soup in enumerate((lod0, lod1)):
            _walls(soup, rec, fine, st, q, ctx, S.rng(rec["building_id"] + sid, 2), tint, fid, zg, eave, bool(st["ground"]) and floors >= 2, yaw, 0.0)
            if curved:
                mat = role.get("roof_material", "plain")
                _curved_roof(soup, mat, shapely.Polygon(fine.exterior), eave, rise, roof_c, fid,
                             max(6.0, np.sqrt(g.area) / (16 if k == 0 else 9)), uv_size=None if mat == "plain" else 3.0)
            else:
                _flat_roof(soup, fine, q, role.get("roof_colour", (0.60, 0.61, 0.62)), tint, fid, detailed=(k == 0))
    return True


# ---------------------------------------------------------------------------------------------- gate
def _gate(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Monumental gate on the footprint's rectangle: two piers and a roof whose long ends sweep up to the full
    height. Only the footprint and the height are data; the pier and roof proportions are assumed."""
    from .generate import _mrr
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    centre, long_l, short_l, yaw = _mrr(shapely.Polygon(foot.exterior))
    u = np.array([np.cos(yaw), np.sin(yaw)])
    w = np.array([-np.sin(yaw), np.cos(yaw)])
    pier_c = lin(cfg.get("tint", (0.72, 0.71, 0.68)))
    roof_c = lin(cfg.get("roof_colour", (0.30, 0.42, 0.40)))
    under_c = lin(cfg.get("soffit_colour", (0.62, 0.30, 0.22)))
    z_low, n = zg + 0.62 * height, 12
    s = np.linspace(-0.5, 0.5, n + 1) * long_l
    lift = (np.abs(s) / (0.5 * long_l)) ** 2
    z_top = z_low + 1.6 + (zg + height - z_low - 1.6) * lift          # the top surface reaches the full height at the ends
    half = 0.5 * short_l * (0.75 + 0.25 * lift)                        # the wings widen towards their tips
    left = centre[None] + s[:, None] * u[None] + half[:, None] * w[None]
    right = centre[None] + s[:, None] * u[None] - half[:, None] * w[None]
    for soup, material, detailed in ((soups[2], "far", False), (soups[0], "plain", True), (soups[1], "plain", True)):
        if far_only and material != "far":
            continue
        for side in (-1, 1):
            c = centre + side * 0.27 * long_l * u
            soup.box(material, c, (0.16 * long_l, 0.46 * short_l, z_low - zb), zb, yaw, pier_c, fid)
        top_l, top_r = _row(left, z_top), _row(right, z_top)
        bot_l, bot_r = _row(left, z_top - 1.6), _row(right, z_top - 1.6)
        _strip(soup, material, top_r, top_l, roof_c, fid, closed=False)        # top (right row, then left row: faces up)
        _strip(soup, material, bot_l, bot_r, under_c, fid, closed=False)       # soffit
        _strip(soup, material, bot_r, top_r, roof_c * 0.8, fid, closed=False)  # long edges
        _strip(soup, material, top_l, bot_l, roof_c * 0.8, fid, closed=False)
        for k in (0, n):                                                        # the two tips
            quad = [bot_l[k], bot_r[k], top_r[k], top_l[k]] if k == 0 else [bot_r[k], bot_l[k], top_l[k], top_r[k]]
            soup.quads(material, np.array(quad)[None], None, roof_c * 0.8, fid)
    return True


MODELS = {"tower": _tower, "bowl": _bowl, "dome": _dome, "complex": _complex, "gate": _gate}

from .landmarks_junggu import MODELS as _JUNGGU  # noqa: E402  (중구: blob, mast_tower, wave, station, split)
MODELS.update(_JUNGGU)

from .landmarks_yongsan import MODELS as _YONGSAN  # noqa: E402  (용산구: museum, memorial, colonnade)
MODELS.update(_YONGSAN)

from .landmarks_guro import MODELS as _GURO  # noqa: E402  (구로구: skydome, podium_tower)
MODELS.update(_GURO)

from .landmarks_yeongdeungpo import MODELS as _YEONGDEUNGPO  # noqa: E402  (영등포구: gold_tower, frame_tower, crane_hall, facet_tower, assembly, fold_tower, rail_hall)
MODELS.update(_YEONGDEUNGPO)

from .landmarks_geumcheon import MODELS as _GEUMCHEON  # noqa: E402  (금천구: kic, factory, civic, arts_hall, temple)
MODELS.update(_GEUMCHEON)

from .landmarks_yeouido import MODELS as _YEOUIDO  # noqa: E402  (여의도 재설계: sixty_three ...)
MODELS.update(_YEOUIDO)
