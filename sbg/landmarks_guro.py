"""Landmark geometry of 구로구: shapes the generators of sbg.landmarks / _junggu / _yongsan do not cover.

Registered into sbg.landmarks.MODELS (a landmark entry of config/buildings_guro.json names one as 'model').

    skydome       a closed ballpark under one smooth shell (고척스카이돔): a glazed plinth, metal-clad walls that
                  curve into a metal roof ring, and a translucent membrane over the middle crossed by parallel
                  trusses. The shell is a surface of revolution about the outline's centre, scaled to the mapped
                  outline in every direction, so the plan is the OSM outline and the membrane is the same oval
                  at a share of it.
    podium_tower  a podium over the whole mapped outline and a tower over a part of it (디큐브시티 타워동:
                  the register has one row, 42 floors and 189.95 m, for a building whose OSM outline is the
                  podium; the tower plan is an estimate set in the landmark entry).

What is data and what is not (the same split as sbg.landmarks):
    position, outline, greatest height, floor count                     -> database (OSM, register, reference)
    the shell profile, the membrane share, truss spacing and bearing, the podium height, the tower plan,
    all colours                                                         -> assumptions of the model, written in
                                                                           the landmark entry's 'estimates'
The inside of the dome (field, stands) is not modelled: only the outside is.
Frame as in sbg.generate: x east, y north from the tile corner, z above the datum.
"""
import numpy as np
import shapely
import shapely.affinity
from scipy.interpolate import PchipInterpolator

from . import style as S
from .landmarks import CONCRETE, _far_colour, _layout, _local, _radial, _ring_xy, _row, _strip, _tris, _walls_textured
from .mesh import lin, rings

# (radial share s of the outline, height share t of the greatest height), from the foot of the wall to the top.
# The plinth is vertical (glazed entrance level); the wall leans in and curves into the roof; s = 0.5 is the edge
# of the membrane seen on aerial photographs. Shape read from photographs, not from drawings.
DOME_PROFILE = [(1.000, 0.000), (1.000, 0.085), (0.990, 0.200), (0.966, 0.360), (0.926, 0.500), (0.872, 0.620),
                (0.802, 0.720), (0.720, 0.800), (0.620, 0.866), (0.500, 0.915), (0.350, 0.958), (0.180, 0.988),
                (0.000, 1.000)]
METAL = (0.74, 0.76, 0.78)
MEMBRANE = (0.94, 0.94, 0.92)
GLASS = (0.30, 0.36, 0.42)
TRUSS = (0.58, 0.60, 0.62)


def _refine(profile, levels):
    """'levels' rows along the profile curve (monotone spline through the control points by their index)."""
    prof = np.asarray(profile, float)
    k = np.arange(len(prof))
    u = np.linspace(0, len(prof) - 1, levels)
    s = np.clip(PchipInterpolator(k, prof[:, 0])(u), 0.0, 1.0)
    t = np.clip(PchipInterpolator(k, prof[:, 1])(u), 0.0, 1.0)
    s[0], t[0], s[-1], t[-1] = prof[0, 0], prof[0, 1], prof[-1, 0], prof[-1, 1]
    return s, t


def _with(s, t, s_cut, profile):
    """Insert a row at radial share s_cut (the membrane edge) so the colour change falls on a row."""
    if np.any(np.isclose(s, s_cut, atol=1e-3)):
        return s, t
    prof = np.asarray(profile, float)
    order = np.argsort(prof[:, 0])
    t_cut = float(np.interp(s_cut, prof[order, 0], prof[order, 1]))
    i = int(np.searchsorted(-s, -s_cut))
    return np.insert(s, i, s_cut), np.insert(t, i, t_cut)


# ---------------------------------------------------------------------------------------------- closed ballpark
def _skydome(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    centre = np.asarray(foot.centroid.coords[0])
    profile = cfg.get("profile") or DOME_PROFILE
    s_mem = float(cfg.get("membrane_share", 0.5))
    wall_top = float(cfg.get("wall_share", 0.5))          # rows below this height share carry the wall panels
    metal = lin(cfg.get("tint") or METAL)
    membrane = lin(cfg.get("membrane_colour") or MEMBRANE)
    glass = lin(cfg.get("glass_tint") or GLASS)
    truss_c = lin(cfg.get("truss_colour") or TRUSS)
    panel = ctx.tex["panel"]
    curtain = ctx.tex["curtain"]
    prof = np.asarray(profile, float)
    order = np.argsort(prof[:, 0])

    def radius_fn(ang_grid, r_grid):
        a_ext = np.concatenate([ang_grid - 2 * np.pi, ang_grid, ang_grid + 2 * np.pi])
        r_ext = np.tile(r_grid, 3)
        return lambda a: np.interp(np.mod(a, 2 * np.pi), a_ext, r_ext)

    def emit(soup, n, levels, detail):
        ang = 2 * np.pi * np.arange(n) / n
        R = _radial(foot.exterior, centre, ang)
        s, t = _refine(profile, levels) if detail is not None else (prof[:, 0], prof[:, 1])
        s, t = _with(s, t, s_mem, profile)
        P = lambda k: _row(_ring_xy(centre, R * max(s[k], 1e-3), ang), zg + height * t[k])
        if detail is None:                                 # far: one colour per band, no texture
            _strip(soup, "far", _row(_ring_xy(centre, R, ang), zb), P(0), lin(CONCRETE), fid)
            for k in range(len(s) - 1):
                c = membrane if 0.5 * (s[k] + s[k + 1]) < s_mem else (glass if k == 0 else _far_colour(ctx, cfg.get("tint") or METAL, "panel"))
                _strip(soup, "far", P(k), P(k + 1), c, fid)
            return
        ring0 = _ring_xy(centre, R, ang)
        arc = np.hypot(*(np.roll(ring0, -1, axis=0) - ring0).T)
        u_panel = np.concatenate([[0.0], np.cumsum(np.maximum(1, np.round(arc / 3.0)))]) / panel["bays"]
        u_glass = np.concatenate([[0.0], np.cumsum(np.maximum(1, np.round(arc / 1.8)))]) / curtain["bays"]
        _strip(soup, "plain", _row(ring0, zb), P(0), lin(CONCRETE), fid)
        band = 0
        for k in range(len(s) - 1):
            mid_s, mid_t = 0.5 * (s[k] + s[k + 1]), 0.5 * (t[k] + t[k + 1])
            z0, z1 = height * t[k], height * t[k + 1]
            if k == 0:                                     # glazed plinth
                _strip(soup, "curtain", P(k), P(k + 1), glass, fid, u_glass, (0.0, max(1.0, round(z1 / 4.0)) / curtain["floors"]))
            elif mid_s < s_mem:                            # membrane
                _strip(soup, "plain", P(k), P(k + 1), membrane * (0.97 if band % 2 else 1.0), fid)
            elif mid_t < wall_top:                         # metal-clad wall: panel joints and fins
                _strip(soup, "panel", P(k), P(k + 1), metal, fid, u_panel, (z0 / 6.0 / panel["floors"], z1 / 6.0 / panel["floors"]))
            else:                                          # metal roof ring: concentric bands
                _strip(soup, "plain", P(k), P(k + 1), metal * (0.90 if band % 2 else 1.0), fid)
            band += 1
        if not detail:
            return
        # ring at the edge of the membrane, and the parallel trusses over it (bearing and spacing assumed)
        k_mem = int(np.argmin(np.abs(s - s_mem)))
        edge_in = _row(_ring_xy(centre, R * (s_mem - 0.012), ang), zg + height * t[k_mem] + 0.35)
        edge_out = _row(_ring_xy(centre, R * (s_mem + 0.012), ang), zg + height * t[k_mem] + 0.35)
        _strip(soup, "plain", edge_out, edge_in, truss_c * 0.9, fid)
        R_at = radius_fn(ang, R)
        spacing = float(cfg.get("truss_spacing_m", 7.0))
        bearing = np.radians(float(cfg.get("truss_bearing_deg", 90.0)))      # compass bearing of the truss lines
        d = np.array([np.sin(bearing), np.cos(bearing)])
        w = np.array([-d[1], d[0]])
        reach = float(R.max())
        half = 0.45
        quads = []
        for off in np.arange(-reach, reach + spacing, spacing):
            q = np.arange(-reach, reach, 2.5)
            pts = centre + off * w + q[:, None] * d
            rel = pts - centre
            sh = np.hypot(rel[:, 0], rel[:, 1]) / R_at(np.arctan2(rel[:, 1], rel[:, 0]))
            inside = sh < s_mem - 0.015
            z = zg + height * np.interp(sh, prof[order, 0], prof[order, 1]) + 0.25
            for j in range(len(q) - 1):
                if inside[j] and inside[j + 1]:
                    a, b = pts[j], pts[j + 1]
                    quads.append([[*(a - half * w), z[j]], [*(b - half * w), z[j + 1]],
                                  [*(b + half * w), z[j + 1]], [*(a + half * w), z[j]]])
        if quads:
            q4 = np.asarray(quads)
            _tris(soup, "plain", np.concatenate([q4[:, [0, 1, 2]], q4[:, [0, 2, 3]]]), None, truss_c, fid)

    lod0, lod1, lod2 = soups
    emit(lod2, 48, 0, None)
    if not far_only:
        emit(lod0, 180, 34, True)
        emit(lod1, 96, 18, False)
    return True


# ---------------------------------------------------------------------------------------------- podium and tower
def _tower_plan(foot, cfg, origin):
    """The tower's plan: the outline cut by the ellipse of the landmark entry (EPSG:5186 centre, semi-axes, bearing)."""
    t = cfg["tower"]
    cx, cy = np.asarray(t["centre"], float) - origin[:2]
    a, b = t["axes"]
    ell = shapely.affinity.scale(shapely.Point(cx, cy).buffer(1.0, quad_segs=24), a, b)
    ell = shapely.affinity.rotate(ell, -float(t.get("bearing_deg", 90.0)) + 90.0, origin=(cx, cy))
    plan = foot.intersection(ell) if t.get("clip", True) else ell
    plan = max(shapely.get_parts(plan), key=lambda g: g.area) if not plan.is_empty else plan
    return plan


def _podium_tower(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    tower = _tower_plan(foot, cfg, origin)
    if tower.is_empty or tower.area < 200.0:
        return False
    zp = float(cfg.get("podium_height_m", 40.0))
    floors = max(1, int(rec.get("above_ground_floors") or 1))
    podium_floors = int(cfg.get("podium_floors", max(1, round(zp / 5.0))))
    t_storey = (height - zp) / max(1, floors - podium_floors)
    pod_style = S.STYLES.get(cfg.get("podium_style", "retail_box"), S.STYLES["retail_box"])
    pod_tint = np.asarray(cfg.get("podium_tint") or (0.80, 0.80, 0.78))
    tw_tint = np.asarray(cfg.get("tint") or (0.52, 0.60, 0.68))
    roof_c = lin((0.52, 0.53, 0.52))
    lod0, lod1, lod2 = soups
    # far
    coarse = foot.simplify(1.2, preserve_topology=True)
    for ring in rings(coarse):
        lod2.walls("far", ring, zb, zg + zp, _far_colour(ctx, pod_tint, pod_style["wall"]), fid)
    lod2.cap("far", coarse, zg + zp, roof_c, fid)
    tc = tower.simplify(0.8, preserve_topology=True)
    for ring in rings(tc):
        lod2.walls("far", ring, zg + zp, zg + height, _far_colour(ctx, tw_tint, "curtain"), fid)
    lod2.cap("far", tc, zg + height, roof_c, fid)
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 2)
    fine = foot.simplify(0.15, preserve_topology=True)
    tfine = tower.simplify(0.15, preserve_topology=True)
    for soup in (lod0, lod1):
        for ring in rings(fine):
            soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
        _walls_textured(soup, ctx, fine, pod_style["wall"], pod_style["bay"], zg, zg + zp - 1.2, zp / podium_floors,
                        lin(pod_tint), fid, rng)
        for ring in rings(fine):
            soup.walls("plain", ring, zg + zp - 1.2, zg + zp, lin(pod_tint) * 0.82, fid)      # parapet band
        for g in shapely.get_parts(fine.difference(tfine.buffer(0.05))):
            if g.geom_type == "Polygon" and g.area > 1.0:
                soup.cap("roof", g, zg + zp, roof_c, fid, uv_size=4.0)
        _walls_textured(soup, ctx, tfine, "curtain", 1.5, zg + zp, zg + height - 2.0, t_storey, lin(tw_tint), fid, rng)
        for ring in rings(tfine):
            soup.walls("plain", ring, zg + height - 2.0, zg + height, lin(tw_tint) * 0.75, fid)  # crown band
        soup.cap("roof", tfine, zg + height, roof_c, fid, uv_size=4.0)
    pad = shapely.Point(*np.asarray(tfine.representative_point().coords[0])).buffer(min(9.0, 0.3 * np.sqrt(tfine.area)))
    if tfine.contains(pad):                                # heliport on the tower roof (seen on aerial photographs)
        lod0.cap("plain", pad, zg + height + 0.15, lin((0.80, 0.80, 0.78)), fid)
    return True


MODELS = {"skydome": _skydome, "podium_tower": _podium_tower}
