"""Landmark geometry of 용산구: shapes the generators of sbg.landmarks / sbg.landmarks_junggu do not cover.

Registered into sbg.landmarks.MODELS (a landmark entry of config/buildings_yongsan.json names one as 'model').

    museum      a long stone building in mapped volumes, one of which is a roof over an open court
                (국립중앙박물관: west wing, east wing, the roof of 열린마당 between them, the lantern of the round hall)
    memorial    a monumental hall: the mapped outline as a stone base, a stepped-back upper block, a dome on a
                drum over the centre, a pier colonnade on the front (전쟁기념관 본관)
    colonnade   an open gallery: a roof slab on piers round a dark core wall (전쟁기념관 전사자명비 회랑)
    (용산역 uses the 'station' model of sbg.landmarks_junggu.)

What is data and what is not (the same split as sbg.landmarks):
    position, outline, part outlines with their bottom and top heights, greatest height, floor count -> database
    the stair of the open court, cornice bands, how far the upper block of the hall steps back, the dome's drum
    and radius, the piers and their spacing, the gallery height, all colours                         -> assumptions
                                                                                                    of the model
Frame as in sbg.generate: x east, y north from the tile corner, z above the datum.
"""
import numpy as np
import shapely

from . import style as S
from .landmarks import _curved_roof, _far_colour, _layout, _local, _walls_textured
from .mesh import lin, rect_ring, rings

GRANITE = (0.80, 0.77, 0.71)


def _polys(geom, min_area):
    return [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > min_area]


def _prism(soup, material, poly, z0, z1, colour, fid, soffit=False, top_colour=None):
    for ring in rings(poly):
        soup.walls(material, ring, z0, z1, colour, fid)
    soup.cap(material, poly, z1, colour if top_colour is None else top_colour, fid)
    if soffit:
        soup.cap(material, poly, z0, colour * 0.7, fid, down=True)


def _piers(soup, line, spacing, size, z0, z1, colour, fid, yaw=None):
    """Square piers along a line at a regular spacing (the two ends included)."""
    n = max(1, int(round(line.length / spacing)))
    for k in range(n + 1):
        pt = line.interpolate(k * line.length / n)
        a = line.interpolate(min(line.length, k * line.length / n + 0.5))
        b = line.interpolate(max(0.0, k * line.length / n - 0.5))
        ang = np.arctan2(a.y - b.y, a.x - b.x) if yaw is None else yaw
        soup.box("plain", (pt.x, pt.y), (size, size, z1 - z0), z0, ang, colour, fid)


# ---------------------------------------------------------------------------------------------- long museum
def _museum(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Mapped volumes of a long stone museum. A part that starts on the ground is a block (stone walls, a cornice
    band, a flat roof); a part that starts above the ground is a slab from its bottom to its top (the roof over
    the open court: the building is open under it from front to back); a small round part above the roof line is
    the lantern of the round hall. Heights are the parts' own, scaled so that the roof line ('roof_line_m' of the
    parts, default their most common top) is the database height."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    if not parts:
        return False
    line = float(cfg.get("roof_line_m") or np.median([float(q["height"]) for q in parts]))
    k = height / line
    stone = lin(cfg.get("tint") or GRANITE)
    glass = lin(cfg.get("glass_tint") or (0.55, 0.66, 0.72))
    roof_c = lin(cfg.get("roof_colour") or (0.70, 0.70, 0.68))
    wall_tex = "panel"
    vols = []
    for q in parts:
        g = _local(q["poly"], origin)
        vols.append((float(q["min_height"] or 0.0) * k, float(q["height"]) * k, g, q["source_id"]))
    covered = shapely.unary_union([v[2] for v in vols])
    for g in _polys(foot.difference(covered.buffer(0.3)), 40.0):          # outline not covered by a part: a block
        vols.append((0.0, height, g, "rest"))
    lod0, lod1, lod2 = soups
    far_c = _far_colour(ctx, cfg.get("tint") or GRANITE, wall_tex)
    rng = S.rng(rec["building_id"], 2)
    for lo, hi, g, sid in vols:
        coarse = g.simplify(1.5, preserve_topology=True)
        lantern = lo > 0.5 and hi > height + 0.5
        _prism(lod2, "far", coarse, zb if lo <= 0.5 else zg + lo, zg + hi, glass if lantern else far_c, fid,
               soffit=lo > 0.5, top_colour=roof_c)
    if far_only:
        return True
    for lo, hi, g, sid in vols:
        fine = g.simplify(0.2, preserve_topology=True)
        for soup in (lod0, lod1):
            if lo > 0.5 and hi > height + 0.5:                            # lantern over the round hall
                _prism(soup, "plain", fine, zg + lo, zg + hi, glass, fid, top_colour=glass * 0.8)
            elif lo > 0.5:                                                # roof slab over the open court
                _prism(soup, "plain", fine, zg + lo, zg + hi, stone * 0.92, fid, soffit=True, top_colour=roof_c)
            else:
                cornice = min(2.4, 0.08 * (hi - 0.0))
                storey = (hi - cornice) / max(1, int(round((hi - cornice) / 7.0)))
                _walls_textured(soup, ctx, fine, wall_tex, 6.0, zg, zg + hi - cornice, storey, stone, fid, rng)
                for ring in rings(fine):
                    soup.walls("plain", ring, zb, zg, stone * 0.8, fid)                       # plinth below the ground line
                    soup.walls("plain", ring, zg + hi - cornice, zg + hi, stone * 0.86, fid)  # cornice band
                soup.cap("roof", fine, zg + hi, roof_c, fid, uv_size=4.0)
    # ---- the stair of the open court (assumed): broad steps rising to the back under the roof slab
    court = [v for v in vols if v[0] > 0.5 and v[1] <= height + 0.5 and v[2].area > 1500.0]
    steps = int(cfg.get("court_steps", 0))
    if court and steps:
        g = court[0][2]
        from .generate import _mrr
        centre, long_l, short_l, yaw = _mrr(g)
        w = np.array([-np.sin(yaw), np.cos(yaw)])                # across the building
        if w[1] < 0:
            w = -w                                               # towards the back (north)
        rise = float(cfg.get("court_stair_rise_m", 6.0))
        for s in range(steps):
            depth = short_l * 0.5 * (1.0 - s / steps)
            c = centre + w * (short_l * 0.5 - depth * 0.5 - 0.5)
            lod0.box("plain", c, (long_l * 0.62, depth, rise / steps), zg + s * rise / steps, yaw, stone * (0.92 - 0.02 * s), fid)
    return True


# ---------------------------------------------------------------------------------------------- monumental hall
def _memorial(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """A monumental hall on its mapped outline. The outline rises as a stone base to 'base_ratio' of the height, an
    upper block stepped back by 'setback_m' rises to 'upper_ratio', and a dome on a drum over the centre reaches
    the database height. On the edges that face 'front_towards' a row of piers carries a beam (the entrance
    front). Only the outline and the height are data."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    stone = lin(cfg.get("tint") or (0.82, 0.80, 0.75))
    dome_c = lin(cfg.get("dome_colour") or (0.42, 0.52, 0.50))
    roof_c = lin(cfg.get("roof_colour") or (0.66, 0.66, 0.64))
    z1 = zg + float(cfg.get("base_ratio", 0.52)) * height
    z2 = zg + float(cfg.get("upper_ratio", 0.72)) * height
    upper = foot.buffer(-float(cfg.get("setback_m", 16.0)), join_style="mitre")
    upper = max(_polys(upper, 200.0), key=lambda g: g.area, default=None)
    centre = np.asarray((upper or foot).centroid.coords[0])
    r_dome = float(cfg.get("dome_radius_m", 0.0)) or 0.17 * np.sqrt(foot.area)
    ang = np.linspace(0, 2 * np.pi, 33)[:-1]
    drum = shapely.Polygon(np.column_stack([centre[0] + r_dome * np.cos(ang), centre[1] + r_dome * np.sin(ang)]))
    z3 = z2 + 0.25 * (zg + height - z2)                          # top of the drum
    lod0, lod1, lod2 = soups
    far_c = _far_colour(ctx, cfg.get("tint") or (0.82, 0.80, 0.75), "panel")
    coarse = foot.simplify(1.5, preserve_topology=True)
    _prism(lod2, "far", coarse, zb, z1, far_c, fid, top_colour=roof_c)
    if upper is not None:
        _prism(lod2, "far", upper.simplify(1.5), z1, z2, far_c, fid, top_colour=roof_c)
    for ring in rings(drum.simplify(1.0)):
        lod2.walls("far", ring, z2, z3, far_c, fid)
    _curved_roof(lod2, "far", drum.simplify(1.0), z3, zg + height - z3, dome_c, fid, r_dome / 2)
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 2)
    fine = foot.simplify(0.2, preserve_topology=True)
    org = np.asarray(origin, float)
    front = np.asarray(cfg["front_towards"], float) - org if cfg.get("front_towards") else None
    for k, soup in enumerate((lod0, lod1)):
        cornice = 2.2
        _walls_textured(soup, ctx, fine, "panel", 6.0, zg, z1 - cornice, (z1 - cornice - zg) / 3, stone, fid, rng)
        for ring in rings(fine):
            soup.walls("plain", ring, zb, zg, stone * 0.8, fid)
            soup.walls("plain", ring, z1 - cornice, z1, stone * 0.88, fid)
        soup.cap("roof", fine, z1, roof_c, fid, uv_size=4.0)
        if upper is not None:
            _walls_textured(soup, ctx, upper, "panel", 6.0, z1, z2 - 1.4, (z2 - 1.4 - z1), stone * 0.97, fid, rng)
            for ring in rings(upper):
                soup.walls("plain", ring, z2 - 1.4, z2, stone * 0.88, fid)
            soup.cap("roof", upper, z2, roof_c, fid, uv_size=4.0)
        for ring in rings(drum):
            soup.walls("plain", ring, z2, z3, stone * 0.95, fid)
        _curved_roof(soup, "plain", drum, z3, zg + height - z3, dome_c, fid, r_dome / (8 if k == 0 else 4))
        if front is not None and k == 0:                          # pier front (assumed) on the edges facing the plaza
            ring = rings(fine)[0]
            nxt = np.roll(ring, -1, axis=0)
            for a, b in zip(ring, nxt):
                e = b - a
                length = np.hypot(*e)
                if length < 28.0:
                    continue
                normal = np.array([e[1], -e[0]]) / length          # outward for a counter-clockwise ring
                mid = (a + b) / 2
                to_front = front - mid
                if np.dot(normal, to_front / max(np.hypot(*to_front), 1e-6)) < 0.8:
                    continue
                off = 5.0
                line = shapely.LineString([a + normal * off + e / length * 2.0, b + normal * off - e / length * 2.0])
                _piers(soup, line, 7.0, 1.6, zg, z1 - 3.2, stone * 0.96, fid, yaw=np.arctan2(e[1], e[0]))
                beam = shapely.Polygon([a + e / length * 0.5, b - e / length * 0.5,
                                        b - e / length * 0.5 + normal * (off + 1.4), a + e / length * 0.5 + normal * (off + 1.4)])
                _prism(soup, "plain", beam, z1 - 3.2, z1, stone * 0.9, fid, soffit=True, top_colour=roof_c)
    return True


# ---------------------------------------------------------------------------------------------- open gallery
def _colonnade(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """An open gallery on its mapped outline: a roof slab at the database height on piers set along the outline,
    round a core wall ('core_inset_m' inside the outline) in a dark stone (the name tablets). Only the outline is
    data; the height is an estimate of the landmark entry, the piers and the core are assumed."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    stone = lin(cfg.get("tint") or (0.82, 0.80, 0.75))
    dark = lin(cfg.get("core_colour") or (0.10, 0.10, 0.11))
    slab = 1.3
    lod0, lod1, lod2 = soups
    coarse = foot.simplify(1.0, preserve_topology=True)
    _prism(lod2, "far", coarse, zb, zg + height, lin((0.42, 0.41, 0.40)), fid, top_colour=lin((0.66, 0.66, 0.64)))
    if far_only:
        return True
    fine = foot.simplify(0.2, preserve_topology=True)
    core = max(_polys(fine.buffer(-float(cfg.get("core_inset_m", 4.0)), join_style="mitre"), 20.0), key=lambda g: g.area, default=None)
    row = max(_polys(fine.buffer(-0.9, join_style="mitre"), 20.0), key=lambda g: g.area, default=None)
    for k, soup in enumerate((lod0, lod1)):
        _prism(soup, "plain", fine, zg + height - slab, zg + height, stone * 0.92, fid, soffit=True, top_colour=lin((0.66, 0.66, 0.64)))
        for ring in rings(fine):
            soup.walls("plain", ring, zb, zg + 0.45, stone * 0.8, fid)       # floor edge
        soup.cap("plain", fine, zg + 0.45, stone * 0.85, fid)
        if core is not None:
            for ring in rings(core):
                soup.walls("plain", ring, zg + 0.45, zg + height - slab, dark, fid)
        if row is not None and k == 0:
            _piers(soup, row.exterior, float(cfg.get("pier_spacing_m", 6.0)), 0.9, zg + 0.45, zg + height - slab, stone, fid)
    return True


MODELS = {"museum": _museum, "memorial": _memorial, "colonnade": _colonnade}
