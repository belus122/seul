"""Landmark geometry of 영등포구: shapes the generators of sbg.landmarks / _junggu / _yongsan do not cover.

Registered into sbg.landmarks.MODELS (a landmark entry of config/buildings_yeongdeungpo.json names one as 'model').

    gold_tower     a slab whose two broad faces flare outwards towards the ground in a curve, lift shafts on the
                   narrow ends, a plant cap and a mast (63스퀘어)
    frame_tower    a glass tower with full-height coloured columns outside its corners that rise past the roof and
                   are tied by ring beams (파크원 타워 1·2)
    crane_hall     a large hall whose roof hangs from masts standing on it, with pitched skylights (더현대 서울)
    facet_tower    a prism of the mapped outline whose top is cut by a sloping plane from a line to the tip
                   (One / Two / Three IFC)
    assembly       a podium, a block inside a ring of octagonal columns under a roof slab, a drum and a dome,
                   a broad stair on the front (국회의사당)
    fold_tower     a tower whose wall is folded storey by storey: glass leaning outwards, a panel leaning back
                   (FKI타워)
    rail_hall      the over-track station of sbg.landmarks_junggu ('station') with one mapped part standing higher
                   on it (영등포역 민자역사: 역사 + 백화점)

What is data and what is not (the same split as sbg.landmarks):
    position, outline, part outlines with their bottom and top heights, greatest height, floor count,
    dimensions quoted in the landmark entry's 'reference.data'                                  -> data
    everything listed in the entry's 'reference.estimates' (curve of a flare, column sizes and exact places,
    a dome's rise, the direction of a facet where no source gives it, mast heights, all colours) -> assumptions
Only the shared materials of sbg.facade are used (no texture of its own), so the web viewer's shared material
table serves these buildings too. Frame as in sbg.generate: x east, y north from the tile corner, z above datum.
"""
import numpy as np
import shapely

from . import style as S
from .landmarks import _far_colour, _layout, _local, _row, _strip, _walls_textured
from .mesh import lin, rings, triangulate

CONCRETE = (0.58, 0.58, 0.57)
ROOF = (0.50, 0.51, 0.52)


# ---------------------------------------------------------------------------------------------- helpers
def _axes(poly):
    """Centre, unit vector along the long side, unit vector across (90 deg counter-clockwise), long, short."""
    from .generate import _mrr
    c, long_l, short_l, yaw = _mrr(poly)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    return np.asarray(c, float), u, np.array([-u[1], u[0]]), long_l, short_l


def _rect(c, u, w, a, b):
    """Counter-clockwise corners of the rectangle c +- a u +- b w."""
    return np.array([c - a * u - b * w, c + a * u - b * w, c + a * u + b * w, c - a * u + b * w])


def _ngon(c, r, n, phase=0.0):
    ang = phase + 2 * np.pi * np.arange(n) / n
    return np.column_stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)])


def _outer(geom, origin, tolerance=0.3):
    g = shapely.Polygon(_local(geom, origin).exterior)
    s = g.simplify(tolerance, preserve_topology=True)
    return s if s.is_valid and not s.is_empty else g


def _prism(soup, material, poly, z0, z1, colour, fid, soffit=False, top_colour=None):
    for ring in rings(poly):
        soup.walls(material, ring, z0, z1, colour, fid)
    soup.cap(material, poly, z1, colour if top_colour is None else top_colour, fid)
    if soffit:
        soup.cap(material, poly, z0, np.asarray(colour) * 0.7, fid, down=True)


def _bar(soup, material, p0, p1, size, colour, fid):
    """Square tube between two points (x, y, z); the ends are left open."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = np.linalg.norm(d)
    if length < 1e-6:
        return
    d = d / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    s = np.cross(d, ref)
    s /= np.linalg.norm(s)
    t = np.cross(d, s)
    h = size / 2.0
    cs = [s * h + t * h, -s * h + t * h, -s * h - t * h, s * h - t * h]
    quads = [[p0 + cs[i], p0 + cs[(i + 1) % 4], p1 + cs[(i + 1) % 4], p1 + cs[i]] for i in range(4)]
    soup.quads(material, np.array(quads), None, colour, fid)


def _quads_uv(soup, ctx, material, pos, u, z_ref, storey, colour, fid):
    """Quads (k, 4, 3) with texture u per vertex (k, 4) in bays and v from the height above z_ref."""
    if material in ("plain", "far"):
        soup.quads(material, pos, None, colour, fid)
        return
    info = ctx.tex[material]
    uv = np.zeros(pos.shape[:2] + (2,))
    uv[..., 0] = np.asarray(u) / info["bays"]
    uv[..., 1] = -(pos[..., 2] - z_ref) / (storey * info["floors"])
    soup.quads(material, pos, uv, colour, fid)


def _var_walls(soup, ctx, material, ring, z0, ztop, bay, storey, colour, fid):
    """Walls along a counter-clockwise ring from z0 to a top height given per ring vertex (a sloping top edge
    cuts through the texture instead of stretching it)."""
    ring = np.asarray(ring, float)
    m = len(ring)
    a, b = ring, np.roll(ring, -1, axis=0)
    za = np.broadcast_to(np.asarray(ztop, float), (m,))
    zb = np.roll(za, -1)
    pos = np.empty((m, 4, 3))
    pos[:, 0, :2], pos[:, 1, :2], pos[:, 2, :2], pos[:, 3, :2] = a, b, b, a
    pos[:, 0, 2] = pos[:, 1, 2] = z0
    pos[:, 2, 2], pos[:, 3, 2] = zb, za
    bays = np.maximum(1.0, np.round(np.hypot(*(b - a).T) / bay))
    u = np.zeros((m, 4))
    u[:, 1] = u[:, 2] = bays
    _quads_uv(soup, ctx, material, pos, u, z0, storey, colour, fid)


def _sloped_cap(soup, material, poly, zfn, colour, fid):
    tri = triangulate(poly)
    if len(tri):
        soup.tris(material, np.dstack([tri, zfn(tri[..., 0], tri[..., 1])]), None, colour, fid)


def _part(parts, osm_id):
    return next((q for q in parts if q["source_id"] == osm_id), None)


# ---------------------------------------------------------------------------------------------- flared slab
def _gold_tower(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """A slab tower whose broad faces flare outwards below 'flare_top_m'. From the mapped parts: the full-height
    slab (its rectangle gives the axes, the length and the width at the top), the two low parts along its broad
    sides (their width is how far the faces stand out at the ground, their height where the flare ends), the two
    small full-height parts on the narrow ends (lift shafts) and the part above the roof (plant cap). The broad
    faces follow width(z) = top + (base - top) * (1 - z / flare_top) ^ 'flare_power': only the two end widths and
    the height of the flare are data, the curve between them is assumed. A mast reaches 'antenna_top_m'."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    if not parts:
        return False
    top = max(float(q["height"]) for q in parts)
    ground = [q for q in parts if float(q["min_height"] or 0.0) < 1.0]
    tall = [q for q in ground if float(q["height"]) >= 0.9 * top]
    slab = max((q for q in tall if q["poly"].area > 400.0), key=lambda q: q["poly"].area, default=None)
    if slab is None:
        return False
    c, u, w, long_l, short_l = _axes(_local(slab["poly"], origin))
    a, b_top = long_l / 2.0, short_l / 2.0
    flanks = [q for q in ground if 0.2 * top < float(q["height"]) < 0.8 * top and q["poly"].area > 100.0]
    if flanks:
        b_base = b_top + float(np.mean([_axes(q["poly"])[4] for q in flanks]))
        zc = float(cfg.get("flare_top_m") or np.mean([float(q["height"]) for q in flanks]))
    else:
        b_base, zc = _axes(_local(rec["poly"], origin))[4] / 2.0, float(cfg.get("flare_top_m", 0.45 * height))
    zc = min(zc, 0.8 * height)
    power = float(cfg.get("flare_power", 1.8))
    tint = cfg.get("tint") or (0.98, 0.72, 0.28)
    storey = height / max(int(rec["above_ground_floors"] or 1), 1)
    bay = 1.5

    def half(z):
        return b_top + (b_base - b_top) * np.clip(1.0 - np.asarray(z, float) / zc, 0.0, 1.0) ** power

    def shell(soup, zs, material, colour):
        zs = np.asarray(zs, float)
        bs = half(zs)
        n_long = max(1.0, round(2 * a / bay))
        quads, us = [], []
        for i in range(len(zs) - 1):
            z0, z1, b0, b1 = zg + zs[i], zg + zs[i + 1], bs[i], bs[i + 1]
            for sgn in (-1.0, 1.0):                       # broad faces, then narrow ends
                e, f = c - sgn * a * u, c + sgn * a * u
                quads.append([[*(e - sgn * b0 * w), z0], [*(f - sgn * b0 * w), z0], [*(f - sgn * b1 * w), z1], [*(e - sgn * b1 * w), z1]])
                us.append([0.0, n_long, n_long, 0.0])
                g = c + sgn * a * u
                quads.append([[*(g - sgn * b0 * w), z0], [*(g + sgn * b0 * w), z0], [*(g + sgn * b1 * w), z1], [*(g - sgn * b1 * w), z1]])
                us.append([-b0 / bay, b0 / bay, b1 / bay, -b1 / bay])
        _quads_uv(soup, ctx, material, np.array(quads), np.array(us), zg, storey, colour, fid)
        base = _rect(c, u, w, a, bs[0])
        soup.walls("plain" if material != "far" else "far", base, zb, zg, lin(CONCRETE) if material != "far" else colour, fid)
        soup.cap("roof" if material != "far" else "far", shapely.Polygon(_rect(c, u, w, a, bs[-1])), zg + height, lin(ROOF), fid,
                 uv_size=4.0 if material != "far" else None)

    shafts = [q for q in tall if q["poly"].area < 60.0]
    cap = max((q for q in parts if float(q["min_height"] or 0.0) > 0.9 * top), key=lambda q: q["poly"].area, default=None)
    cap_top = zg + height + (float(cap["height"]) - float(cap["min_height"]) if cap is not None else 0.0)
    mast_top = zg + float(cfg.get("antenna_top_m", 0.0))

    def extras(soup, material, colour, detailed):
        for q in shafts:
            sc, su, _, sl, ss = _axes(_local(q["poly"], origin))
            soup.box(material, sc, (sl, ss, zg + height - zb), zb, float(np.arctan2(su[1], su[0])), colour * 0.72, fid)
        if cap is not None:
            cc, cu, _, cl, cs_ = _axes(_local(cap["poly"], origin))
            soup.box(material, cc, (cl, cs_, cap_top - (zg + height)), zg + height, float(np.arctan2(cu[1], cu[0])),
                     lin((0.90, 0.90, 0.88)), fid)
        if mast_top > cap_top + 1.0:
            if detailed:
                mid = cap_top + 0.35 * (mast_top - cap_top)
                soup.box(material, c, (3.0, 3.0, mid - cap_top), cap_top, 0.0, lin((0.82, 0.82, 0.80)), fid)
                soup.box(material, c, (1.0, 1.0, mast_top - mid), mid, 0.0, lin((0.86, 0.30, 0.24)), fid)
            else:
                soup.box(material, c, (2.0, 2.0, mast_top - cap_top), cap_top, 0.0, lin((0.82, 0.70, 0.66)), fid)

    lod0, lod1, lod2 = soups
    far_c = _far_colour(ctx, tint, "curtain")
    shell(lod2, [0.0, 0.33 * zc, 0.66 * zc, zc, height], "far", far_c)
    extras(lod2, "far", far_c, False)
    if far_only:
        return True
    upper = np.linspace(zc, height, 5)[1:]
    shell(lod0, np.concatenate([zc * (1.0 - np.linspace(1.0, 0.0, 15) ** 1.3), upper]), "curtain", lin(tint))
    shell(lod1, np.concatenate([np.linspace(0.0, zc, 6), upper[-1:]]), "curtain", lin(tint))
    extras(lod0, "plain", lin(tint) * 0.8, True)
    extras(lod1, "plain", lin(tint) * 0.8, False)
    return True


# ---------------------------------------------------------------------------------------------- tower in a frame
def _corner_columns(ring, offset):
    """Points 'offset' outside the convex corners of a counter-clockwise ring, and the direction of the edge
    arriving at each."""
    prev, nxt = np.roll(ring, 1, axis=0), np.roll(ring, -1, axis=0)
    e1, e2 = ring - prev, nxt - ring
    l1, l2 = np.hypot(*e1.T), np.hypot(*e2.T)
    convex = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > 1e-6) & (l1 > 3.0) & (l2 > 3.0)
    n1 = np.column_stack([e1[:, 1], -e1[:, 0]]) / l1[:, None]
    n2 = np.column_stack([e2[:, 1], -e2[:, 0]]) / l2[:, None]
    d = n1 + n2
    d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    return (ring + d * offset)[convex], np.arctan2(e1[:, 1], e1[:, 0])[convex]


def _frame_tower(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """A glass tower on its mapped outline with coloured columns outside every convex corner of the outline,
    from the ground to 'crown_top_m' (the architectural height; the roof is the database height), tied by ring
    beams at the roof line and at the top. Outline, roof height and top height are data; that the columns stand
    at the outline's corners, their size and the two ring beams are assumed."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _outer(rec["poly"], origin)
    ring = rings(foot)[0]
    roof = zg + height
    crown = max(roof, zg + float(cfg.get("crown_top_m", height)))
    tint = cfg.get("tint") or (0.62, 0.74, 0.84)
    frame = lin(cfg.get("frame_colour") or (0.80, 0.14, 0.10))
    size = float(cfg.get("column_size_m", 2.6))
    cols, yaws = _corner_columns(ring, 0.5 * size + 0.4)
    storey = height / max(int(rec["above_ground_floors"] or 1), 1)
    lod0, lod1, lod2 = soups
    far_c = _far_colour(ctx, tint, "curtain")
    _prism(lod2, "far", foot.simplify(1.0, preserve_topology=True), zb, roof, far_c, fid, top_colour=lin(ROOF))
    for pt, yaw in zip(cols, yaws):
        lod2.box("far", pt, (size, size, crown - zb), zb, float(yaw), frame, fid)
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 2)
    for k, soup in enumerate((lod0, lod1)):
        for r in rings(foot):
            soup.walls("plain", r, zb, zg, lin(CONCRETE), fid)
        lobby = min(2.0 * storey, 12.0)
        _walls_textured(soup, ctx, foot, "lobby", 3.0, zg, zg + lobby, lobby, lin(tint), fid, rng)
        _walls_textured(soup, ctx, foot, "curtain", 1.5, zg + lobby, roof, storey, lin(tint), fid, rng)
        soup.cap("roof", foot, roof, lin(ROOF), fid, uv_size=4.0)
        for pt, yaw in zip(cols, yaws):
            soup.box("plain", pt, (size, size, crown - zb), zb, float(yaw), frame, fid)
        for z in ((roof, crown - 0.8) if crown > roof + 3.0 else (roof,)):
            for i in range(len(cols)):
                a, b = cols[i], cols[(i + 1) % len(cols)]
                _bar(soup, "plain", (a[0], a[1], z), (b[0], b[1], z), 1.6 if k == 0 else 1.8, frame, fid)
        if crown > roof + 3.0:                                   # plant screen inside the open crown frame
            inner = foot.buffer(-3.0, join_style="mitre")
            if not inner.is_empty and inner.geom_type == "Polygon":
                _prism(soup, "plain", inner, roof, roof + 0.55 * (crown - roof), lin((0.70, 0.72, 0.74)), fid)
    return True


# ---------------------------------------------------------------------------------------------- hall hung from masts
def _crane_hall(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """A large hall on its mapped outline. 'masts' masts stand on the roof in two rows along the long sides and
    carry it with cables; 'skylights' pitched glass ridges run across the roof. Outline, height, floor count and
    the two counts are data; where the masts and ridges stand, their sizes and the colours are assumed."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _outer(rec["poly"], origin)
    c, u, w, long_l, short_l = _axes(foot)
    tint = cfg.get("tint") or (0.92, 0.92, 0.90)
    frame = lin(cfg.get("frame_colour") or (0.80, 0.14, 0.10))
    glass = lin((0.55, 0.68, 0.76))
    eave = zg + height
    n_mast = int(cfg.get("masts", 8))
    mast_h = float(cfg.get("mast_height_m", 22.0))
    per_row = max(1, n_mast // 2)
    along = (np.arange(per_row) + 0.5) / per_row - 0.5
    masts = [c + s * long_l * 0.92 * u + side * (0.5 * short_l - 7.0) * w for side in (-1.0, 1.0) for s in along]
    n_sky = int(cfg.get("skylights", 3))
    sky = [(c + ((k + 0.5) / n_sky - 0.5) * long_l * 0.8 * u) for k in range(n_sky)]
    sky_half, sky_len, sky_rise = 9.0, 0.5 * short_l, 5.0
    lod0, lod1, lod2 = soups
    far_c = _far_colour(ctx, tint, "panel")
    _prism(lod2, "far", foot.simplify(1.5, preserve_topology=True), zb, eave, far_c, fid, top_colour=lin((0.80, 0.80, 0.78)))
    for m in masts:
        lod2.box("far", m, (1.8, 1.8, mast_h), eave, 0.0, frame, fid)
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 2)
    for k, soup in enumerate((lod0, lod1)):
        for r in rings(foot):
            soup.walls("plain", r, zb, zg, lin(CONCRETE), fid)
            soup.walls("plain", r, eave - 1.2, eave, lin(tint) * 0.9, fid)
        _walls_textured(soup, ctx, foot, "storefront", 4.0, zg, zg + 6.0, 6.0, lin(tint), fid, rng)
        _walls_textured(soup, ctx, foot, "panel", 6.0, zg + 6.0, eave - 1.2, (eave - 7.2 - zg) / max(1, int(rec["above_ground_floors"] or 2) - 1),
                        lin(tint), fid, rng)
        soup.cap("roof", foot, eave, lin((0.80, 0.80, 0.78)), fid, uv_size=4.0)
        for s in sky:                                             # pitched glass ridge across the roof
            e0, e1 = s - sky_len * w, s + sky_len * w
            ridge0, ridge1 = np.array([*e0, eave + sky_rise]), np.array([*e1, eave + sky_rise])
            for sgn in (-1.0, 1.0):
                a0 = np.array([*(e0 + sgn * sky_half * u), eave + 0.2])
                a1 = np.array([*(e1 + sgn * sky_half * u), eave + 0.2])
                quad = [a0, a1, ridge1, ridge0] if sgn < 0 else [a1, a0, ridge0, ridge1]
                soup.quads("plain", np.array([quad]), None, glass, fid)
            for e, sgn in ((e0, -1.0), (e1, 1.0)):                # gable ends
                tri = [np.array([*(e - sky_half * u), eave + 0.2]), np.array([*(e + sky_half * u), eave + 0.2]), np.array([*e, eave + sky_rise])]
                soup.tris("plain", np.array([tri if sgn < 0 else tri[::-1]]), None, glass * 0.9, fid)
        for m in masts:
            top = np.array([m[0], m[1], eave + mast_h])
            soup.box("plain", m, (1.6, 1.6, mast_h), eave, float(np.arctan2(u[1], u[0])), frame, fid)
            if k == 0:
                inward = c - m
                inward = inward / max(np.hypot(*inward), 1e-6)
                for reach, side in ((0.32 * short_l, 0.0), (0.2 * short_l, 12.0), (0.2 * short_l, -12.0)):
                    foot_pt = m + inward * reach + side * u
                    _bar(soup, "plain", top, (foot_pt[0], foot_pt[1], eave + 0.3), 0.35, frame, fid)
    return True


# ---------------------------------------------------------------------------------------------- facetted prism
def _insert_crossings(ring, proj, d0):
    """The ring with a point added wherever an edge crosses the line proj = d0."""
    out = []
    m = len(ring)
    for i in range(m):
        a, b = ring[i], ring[(i + 1) % m]
        pa, pb = proj(a), proj(b)
        out.append(a)
        if (pa - d0) * (pb - d0) < 0:
            t = (d0 - pa) / (pb - pa)
            out.append(a + t * (b - a))
    return np.array(out)


def _facet_tower(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """A glass prism on its mapped outline whose top is cut by one sloping plane ('facet'): flat at the database
    height up to a line across the plan, then falling by 'drop_m' to the outline's far end in the compass
    direction 'bearing_deg'. The line is where the mapped part 'part' begins, or 'fraction' of the plan's length
    from the far end. The walls follow the cut. Without a facet the top is flat."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _outer(rec["poly"], origin)
    ring = rings(foot)[0]
    roof = zg + height
    tint = cfg.get("tint") or (0.52, 0.66, 0.82)
    storey = height / max(int(rec["above_ground_floors"] or 1), 1)
    facet = cfg.get("facet")
    flat, cut = foot, None
    zfn = lambda x, y: np.full(np.shape(x), roof)
    if facet:
        b = np.radians(float(facet["bearing_deg"]))
        dirv = np.array([np.sin(b), np.cos(b)])
        proj = lambda q: np.asarray(q) @ dirv
        d_min, d_max = proj(ring).min(), proj(ring).max()
        part = _part(parts, facet.get("part"))
        if part is not None:
            d0 = proj(np.asarray(_local(part["poly"], origin).exterior.coords)).min()
        else:
            d0 = d_max - float(facet.get("fraction", 0.35)) * (d_max - d_min)
        d0 = float(np.clip(d0, d_min + 1.0, d_max - 1.0))
        slope = float(facet["drop_m"]) / (d_max - d0)
        zfn = lambda x, y: roof - slope * np.maximum(0.0, np.asarray(x) * dirv[0] + np.asarray(y) * dirv[1] - d0)
        ring = _insert_crossings(ring, proj, d0)
        t = np.array([-dirv[1], dirv[0]])
        o, big = dirv * d0, 1.0e4
        near = shapely.Polygon([o - t * big - dirv * big, o + t * big - dirv * big, o + t * big, o - t * big])
        flat, cut = foot.intersection(near), foot.difference(near)
    ztop = zfn(ring[:, 0], ring[:, 1])
    lod0, lod1, lod2 = soups
    far_c = _far_colour(ctx, tint, "curtain")

    def roofs(soup, flat_material, cut_material, cut_colour):
        if not flat.is_empty:
            soup.cap(flat_material, flat, roof, lin(ROOF), fid, uv_size=4.0 if flat_material == "roof" else None)
        if cut is not None and not cut.is_empty:
            _sloped_cap(soup, cut_material, cut, zfn, cut_colour, fid)

    lod2.walls("far", ring, zb, zg, far_c, fid)
    _var_walls(lod2, ctx, "far", ring, zg, ztop, 1.5, storey, far_c, fid)
    roofs(lod2, "far", "far", far_c * 1.1)
    if far_only:
        return True
    for soup in (lod0, lod1):
        soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
        lobby = min(2.0 * storey, 10.0)
        _var_walls(soup, ctx, "lobby", ring, zg, np.full(len(ring), zg + lobby), 3.0, lobby, lin(tint), fid)
        _var_walls(soup, ctx, "curtain", ring, zg + lobby, np.maximum(ztop, zg + lobby), 1.5, storey, lin(tint), fid)
        roofs(soup, "roof", "plain", far_c * 1.15)
    return True


# ---------------------------------------------------------------------------------------------- columned hall under a dome
def _dome_cap(soup, material, c, radius, z_spring, rise, colour, fid, segments, bands):
    """Spherical cap of base radius 'radius' and height 'rise' standing at z_spring."""
    rho = (radius ** 2 + rise ** 2) / (2.0 * rise)
    theta0 = np.arcsin(min(1.0, radius / rho))
    rows = []
    for th in np.linspace(theta0, 0.0, bands + 1):
        rows.append(_row(_ngon(c, max(rho * np.sin(th), 1e-3), segments), z_spring + rho * np.cos(th) - (rho - rise)))
    for lo, hi in zip(rows[:-1], rows[1:]):
        _strip(soup, material, lo, hi, colour, fid)


def _assembly(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """국회의사당. From mapped parts named in the entry: the podium outline ('podium_part'), the rectangle the
    columns stand on ('column_part'), the roof slab outline ('roof_part') and the dome's circle ('dome_part').
    From the cited reference ('dims'): podium height, column height and count, the plan of the block inside the
    columns, the dome's base diameter, the greatest height (the database height) and the width of the front
    stair. Assumed: the thickness of the roof slab, the dome's rise (so the height of the drum under it), the
    width of a column, the stair's steps, all colours."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    dims = cfg.get("dims", {})
    col_part, roof_part = _part(parts, cfg.get("column_part")), _part(parts, cfg.get("roof_part"))
    pod_part, dome_part = _part(parts, cfg.get("podium_part")), _part(parts, cfg.get("dome_part"))
    if col_part is None:
        return False
    c, u, w, col_l, col_s = _axes(_local(col_part["poly"], origin))
    podium = _outer(pod_part["poly"], origin) if pod_part is not None else _outer(rec["poly"], origin)
    slab = _outer(roof_part["poly"], origin) if roof_part is not None else shapely.Polygon(_rect(c, u, w, col_l / 2 + 8, col_s / 2 + 8))
    block_l, block_s = dims.get("block_m", (col_l - 14.0, col_s - 14.0))
    block = shapely.Polygon(_rect(c, u, w, block_l / 2.0, block_s / 2.0))
    z_pod = zg + float(dims.get("podium_height_m", 5.0))
    z_under = z_pod + float(dims.get("column_height_m", 32.0))
    z_slab = z_under + float(cfg.get("slab_thickness_m", 3.5))
    top = zg + height
    dc = np.asarray(_local(dome_part["poly"], origin).centroid.coords[0]) if dome_part is not None else c
    radius = float(dims.get("dome_diameter_m", 64.0)) / 2.0
    rise = min(float(cfg.get("dome_rise_m", 20.0)), top - z_slab - 1.0)
    z_spring = top - rise
    stone = lin(cfg.get("tint") or (0.86, 0.85, 0.81))
    dome_c = lin(cfg.get("dome_colour") or (0.58, 0.71, 0.68))
    n_long, n_short = dims.get("columns_long_short", (8, 6))
    col_r = float(cfg.get("column_width_m", 2.8)) / 2.0
    cols = []
    for i in range(n_long):
        s = (i / (n_long - 1) - 0.5) * col_l
        cols += [c + s * u - 0.5 * col_s * w, c + s * u + 0.5 * col_s * w]
    for j in range(1, n_short - 1):
        s = (j / (n_short - 1) - 0.5) * col_s
        cols += [c - 0.5 * col_l * u + s * w, c + 0.5 * col_l * u + s * w]
    front = None
    if cfg.get("front_towards"):
        to = np.asarray(cfg["front_towards"], float) - np.asarray(origin, float) - c
        front = w if to @ w > 0 else -w
    yaw = float(np.arctan2(u[1], u[0]))
    pod_half = _axes(podium)[4] / 2.0
    lod0, lod1, lod2 = soups
    far_c = np.clip(stone * 0.92, 0, 1)

    # ---- far
    _prism(lod2, "far", podium.simplify(1.5, preserve_topology=True), zb, z_pod, far_c * 0.9, fid)
    _prism(lod2, "far", block, z_pod, z_under, far_c * 0.8, fid)
    _prism(lod2, "far", slab, z_under, z_slab, far_c, fid, soffit=True, top_colour=far_c * 0.9)
    for pt in cols:
        lod2.box("far", pt, (2 * col_r, 2 * col_r, z_under - z_pod), z_pod, yaw, far_c, fid)
    lod2.walls("far", _ngon(dc, radius, 16), z_slab, z_spring, far_c, fid)
    _dome_cap(lod2, "far", dc, radius, z_spring, rise, dome_c, fid, 16, 4)
    if far_only:
        return True

    rng = S.rng(rec["building_id"], 2)
    for k, soup in enumerate((lod0, lod1)):
        _prism(soup, "plain", podium, zb, z_pod, stone * 0.86, fid, top_colour=stone * 0.78)
        _walls_textured(soup, ctx, block, "punched", 3.2, z_pod, z_under, (z_under - z_pod) / 6.0, stone, fid, rng)
        _prism(soup, "plain", slab, z_under, z_slab, stone, fid, soffit=True, top_colour=lin((0.66, 0.66, 0.64)))
        seg = 8
        for pt in cols:
            ring = _ngon(pt, col_r / np.cos(np.pi / 8), seg, yaw + np.pi / 8)
            soup.walls("plain", ring, z_pod, z_under, stone * 0.97, fid)
            if k == 0:                                         # base and head blocks
                soup.box("plain", pt, (2.6 * col_r, 2.6 * col_r, 0.9), z_pod, yaw, stone * 0.9, fid)
        n_seg, n_band = (48, 10) if k == 0 else (24, 5)
        soup.walls("plain", _ngon(dc, radius, n_seg), z_slab, z_spring, stone * 0.95, fid)
        _dome_cap(soup, "plain", dc, radius, z_spring, rise, dome_c, fid, n_seg, n_band)
        if front is not None:                                  # the broad stair on the front
            width = float(dims.get("stair_width_m", 50.0))
            steps = 8 if k == 0 else 4
            tread = 14.0 / steps
            for s in range(steps):
                centre = c + front * (pod_half + (s + 0.5) * tread)
                h = (z_pod - zg) * (1.0 - (s + 0.5) / steps)
                soup.box("plain", centre, (width, tread, zg + h - zb), zb, yaw, stone * (0.84 - 0.01 * s), fid)
    return True


# ---------------------------------------------------------------------------------------------- folded wall
def _fold_tower(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """A tower on its mapped rectangle whose wall is folded at every storey: the glass leans outwards by
    'glass_tilt_deg' from the floor line up, then a panel leans back by 'panel_tilt_deg' to the next floor line
    (cited angles). The fold is built on all four faces between a vertical lobby and a vertical top storeys
    ('crown_storeys'); on which faces it really is, the lobby and crown heights and the colours are assumed.
    The mid LOD has flat textured walls."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _outer(rec["poly"], origin)
    c, u, w, long_l, short_l = _axes(foot)
    a, b = long_l / 2.0, short_l / 2.0
    floors = max(int(rec["above_ground_floors"] or 1), 1)
    storey = height / floors
    tint = cfg.get("tint") or (0.50, 0.62, 0.76)
    panel_c = lin(cfg.get("panel_colour") or (0.10, 0.13, 0.22))
    roof = zg + height
    lod0, lod1, lod2 = soups
    far_c = _far_colour(ctx, tint, "curtain") * 0.9
    base = _rect(c, u, w, a, b)
    _prism(lod2, "far", shapely.Polygon(base), zb, roof, far_c, fid, top_colour=lin(ROOF))
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 2)
    for soup in (lod0, lod1):
        soup.walls("plain", base, zb, zg, lin(CONCRETE), fid)
        soup.cap("roof", shapely.Polygon(base), roof, lin(ROOF), fid, uv_size=4.0)
    _walls_textured(lod1, ctx, shapely.Polygon(base), "curtain", 1.5, zg, roof, storey, lin(tint) * 0.85, fid, rng)
    lobby_n, crown_n = int(cfg.get("lobby_storeys", 2)), int(cfg.get("crown_storeys", 3))
    z_lo, z_hi = zg + lobby_n * storey, roof - crown_n * storey
    _walls_textured(lod0, ctx, shapely.Polygon(base), "lobby", 3.0, zg, z_lo, z_lo - zg, lin(tint), fid, rng)
    _walls_textured(lod0, ctx, shapely.Polygon(base), "curtain", 1.5, z_hi, roof, storey, lin(tint) * 1.05, fid, rng)
    tg, tp = np.tan(np.radians(float(cfg.get("glass_tilt_deg", 15.0)))), np.tan(np.radians(float(cfg.get("panel_tilt_deg", 30.0))))
    hv = storey * tp / (tg + tp)                               # height of the leaning glass; the panel takes the rest
    out = hv * tg
    wide = _rect(c, u, w, a + out, b + out)
    info = ctx.tex["curtain"]
    edge = np.hypot(*(np.roll(base, -1, axis=0) - base).T)
    bays = np.maximum(1.0, np.round(edge / 1.5))
    glass, guv, panel = [], [], []
    for z in np.arange(z_lo, z_hi - 0.5 * storey, storey):
        for i in range(4):
            j = (i + 1) % 4
            glass.append([[*base[i], z], [*base[j], z], [*wide[j], z + hv], [*wide[i], z + hv]])
            guv.append([[0.0, -0.07], [bays[i] / info["bays"], -0.07], [bays[i] / info["bays"], -0.49], [0.0, -0.49]])
            panel.append([[*wide[i], z + hv], [*wide[j], z + hv], [*base[j], z + storey], [*base[i], z + storey]])
    if glass:
        lod0.quads("curtain", np.array(glass), np.array(guv), lin(tint), fid)
        lod0.quads("plain", np.array(panel), None, panel_c, fid)
    return True


# ---------------------------------------------------------------------------------------------- station with a store on it
def _rail_hall(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """The over-track station of sbg.landmarks_junggu, then the mapped part 'store_part' raised from the station's
    roof line to 'store_height_m' (a department store standing on the station building). The part outline is
    data; its height is the entry's (floor count x an assumed storey height)."""
    from .landmarks_junggu import _station
    if not _station(rec, parts, cfg, ctx, soups, fid, origin, far_only):
        return False
    part = _part(parts, cfg.get("store_part"))
    if part is None or not cfg.get("store_height_m"):
        return True
    p = _layout(rec)
    zg, base = p["zg"], p["zg"] + p["h"]
    top = zg + float(cfg["store_height_m"])
    if top <= base + 3.0:
        return True
    poly = _outer(part["poly"], origin)
    tint = cfg.get("store_tint") or cfg.get("tint") or (0.84, 0.82, 0.78)
    lod0, lod1, lod2 = soups
    _prism(lod2, "far", poly.simplify(1.5, preserve_topology=True), base, top, _far_colour(ctx, tint, "panel"), fid, top_colour=lin(ROOF))
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 5)
    storeys = max(1, int(round((top - base) / 5.0)))
    for soup in (lod0, lod1):
        _walls_textured(soup, ctx, poly, "panel", 6.0, base, top - 1.0, (top - 1.0 - base) / storeys, lin(tint), fid, rng)
        for r in rings(poly):
            soup.walls("plain", r, top - 1.0, top, lin(tint) * 0.88, fid)
        soup.cap("roof", poly, top, lin(ROOF), fid, uv_size=4.0)
    return True


MODELS = {"gold_tower": _gold_tower, "frame_tower": _frame_tower, "crane_hall": _crane_hall, "facet_tower": _facet_tower,
          "assembly": _assembly, "fold_tower": _fold_tower, "rail_hall": _rail_hall}
