"""Landmark and building-type geometry of 금천구: shapes the generators of sbg.landmarks / _junggu / _yongsan /
_guro / _yeongdeungpo do not cover. Registered into sbg.landmarks.MODELS (a landmark entry of
config/buildings_geumcheon.json names one as 'model').

    kic        지식산업센터 (knowledge-industry centre, the building type of G밸리): a podium whose ground storey
               has a lobby on the street side, shops on the other street-facing sides and loading docks with
               roller shutters and a vehicle entrance on the back, a shaft of whole storeys above it (set back on
               large recent buildings) and a roof with a plant core. Three generations by approval year:
               1 (before 2006) aluminium panels with punched or ribbon windows, 2 (2006-2014) mixed,
               3 (2015 on) curtain walls with fins. Glass and panel colours vary by building id.
    factory    기존 제조업 건물·창고 (low factories and warehouses): corrugated metal walls, roller shutters on
               the street side, and a metal gable roof (a row of gables on wide sheds) or a flat roof.
    civic      금천구청 본관: stone ground storey with a lobby, glazed office floors, a roof garden
               (the published 12층 하늘공원) behind a parapet, plant core, entrance canopy.
    arts_hall  금나래아트홀: a glazed foyer in front of a closed auditorium with a stage tower.
    temple     호압사 전각: the timber engine with painted temple materials (sbg/temple.py).

What is data and what is not (the same split as sbg.landmarks):
    position, outline, greatest height, floor count, approval year      -> database (OSM, register, reference)
    which side faces the street                                         -> the road model (nearest road)
    podium height, setback, facade pattern and colours, dock and canopy positions, roof pitch and form,
    roof garden layout, foyer / stage tower split                       -> assumptions of the model, written in
                                                                           the landmark entry's 'estimates'
The gv_* facade textures these generators use are drawn in sbg/facade_geumcheon.py.
Frame as in sbg.generate: x east, y north from the tile corner, z above the datum.
"""
import numpy as np
import shapely
import shapely.affinity

from . import style as S
from .landmarks import CONCRETE, _far_colour, _layout, _local, _tris, _walls_textured
from .mesh import lin, rect_ring, rings

GLASS_TINTS = [(0.50, 0.62, 0.74), (0.42, 0.50, 0.58), (0.56, 0.70, 0.72), (0.36, 0.42, 0.50), (0.62, 0.72, 0.82),
               (0.46, 0.56, 0.52), (0.58, 0.60, 0.66)]
ALU_TINTS = [(0.86, 0.87, 0.88), (0.78, 0.79, 0.80), (0.90, 0.88, 0.82), (0.70, 0.72, 0.75), (0.84, 0.80, 0.74),
             (0.74, 0.70, 0.66)]
METAL_WALLS = [(0.62, 0.70, 0.78), (0.78, 0.78, 0.76), (0.86, 0.84, 0.76), (0.56, 0.62, 0.58), (0.70, 0.66, 0.62),
               (0.50, 0.58, 0.68), (0.82, 0.80, 0.80)]
METAL_ROOFS = [(0.30, 0.42, 0.58), (0.52, 0.54, 0.56), (0.36, 0.46, 0.42), (0.58, 0.36, 0.30), (0.44, 0.50, 0.58),
               (0.62, 0.62, 0.60)]
ROOF_GREY = (0.52, 0.53, 0.52)
GARDEN = (0.33, 0.47, 0.27)


# ---------------------------------------------------------------------------------------------- helpers
def _foot(rec, origin, tolerance=0.25):
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    fine = foot.simplify(tolerance, preserve_topology=True)
    if fine.is_empty or not fine.is_valid or fine.geom_type != "Polygon" or fine.area < 0.6 * foot.area:
        fine = foot
    return shapely.geometry.polygon.orient(fine)


def _edges(ring, ctx, origin):
    """Per edge of a ring: vector, length, midpoint, outward normal, distance of the midpoint to the nearest road."""
    edge = np.roll(ring, -1, axis=0) - ring
    length = np.hypot(edge[:, 0], edge[:, 1])
    mid = ring + edge / 2
    normal = np.column_stack([edge[:, 1], -edge[:, 0]]) / np.maximum(length, 1e-6)[:, None]
    return edge, length, mid, normal, ctx.road_distance(mid + origin[:2] + normal)


def _front_edge(length, dist, min_len=5.0):
    ok = length >= min_len
    return int(np.argmin(np.where(ok, dist - 0.15 * length, 1e9))) if ok.any() else int(np.argmax(length))


def _edge_walls(soup, ctx, ring, mask, texture, bay, z0, z1, floors, colour, fid, rng, length):
    """Textured wall on the masked edges of a ring: whole bays along, 'floors' storeys up."""
    from .generate import _edge_u, _subset_walls
    if not mask.any():
        return
    info = ctx.tex[texture]
    _subset_walls(soup, texture, ring, mask, z0, z1, colour, fid, _edge_u(length, bay, info["bays"], rng, short=1.8),
                  (0.0, floors / info["floors"]))


def _slab(soup, ring4, z, thickness, colour, fid):
    """A thin horizontal slab over a 4-corner ring (canopy, pergola): sides, top and underside."""
    soup.walls("plain", ring4, z, z + thickness, colour, fid)
    soup.quads("plain", np.column_stack([ring4, np.full(4, z + thickness)])[None], None, colour, fid)
    soup.quads("plain", np.column_stack([ring4[::-1], np.full(4, z)])[None], None, colour * 0.8, fid)


def _canopy(soup, ring, edge, normal, i, t, width, depth, z, colour, fid, posts=True, z_ground=None):
    d = edge[i] / max(np.hypot(*edge[i]), 1e-6)
    c = ring[i] + edge[i] * t + normal[i] * depth / 2
    yaw = float(np.arctan2(d[1], d[0]))
    _slab(soup, rect_ring(c, width, depth, yaw), z, 0.3, colour, fid)
    if posts and z_ground is not None:
        for s in (-1, 1):
            at = c + d * s * (width / 2 - 0.4) + normal[i] * (depth / 2 - 0.4)
            soup.box("plain", at, (0.35, 0.35, z - z_ground), z_ground, yaw, colour * 0.9, fid)


def _largest(geom):
    parts = [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and not g.is_empty]
    return max(parts, key=lambda g: g.area) if parts else None


# ---------------------------------------------------------------------------------------------- 지식산업센터
def _kic(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    if "gv_fin" not in ctx.tex:
        return False
    p = _layout(rec)
    zg, zb, h, floors, storey, par = p["zg"], p["zb"], p["h"], p["floors"], p["storey"], p["par"]
    if floors < int(cfg.get("min_floors", 5)) or h < 16.0:
        return False                                       # a low building is not this type: ordinary generator
    fine = _foot(rec, origin)
    area = fine.area
    bid = rec["building_id"]
    r = S.seed(bid)
    year = rec.get("approved_year") or 0
    gen = int(cfg.get("generation") or (1 if 0 < year < 2006 else 2 if 0 < year < 2015 else 3 if year else 2))
    pod_fl = int(cfg.get("podium_floors") or (3 if floors >= 18 else 2 if floors >= 9 else 1))
    zp = zg + pod_fl * storey
    top = zg + h
    shaft, setback = fine, 0.0
    if gen >= 2 and area >= 1400.0 and floors >= 10:
        setback = float(np.clip(0.03 * np.sqrt(area), 1.0, 3.0))
        inner = _largest(fine.buffer(-setback, join_style="mitre"))
        if inner is not None and inner.area > 0.55 * area:
            shaft = shapely.geometry.polygon.orient(inner.simplify(0.2, preserve_topology=True))
        else:
            setback = 0.0
    if gen == 1:
        wall_tex, bay = ("gv_alu", 3.6) if r % 3 else ("ribbon", 3.0)
        tint = ALU_TINTS[(r >> 4) % len(ALU_TINTS)]
    elif gen == 2:
        wall_tex, bay = [("gv_fin", 1.5), ("curtain", 1.5), ("gv_alu", 3.6)][r % 3]
        tint = (ALU_TINTS if wall_tex == "gv_alu" else GLASS_TINTS)[(r >> 4) % 6]
    else:
        wall_tex, bay = [("gv_fin", 1.5), ("curtain", 1.5), ("gv_fin", 1.5), ("curtain", 1.6)][r % 4]
        tint = GLASS_TINTS[(r >> 4) % len(GLASS_TINTS)]
    tint = np.asarray(rec.get("tint") or cfg.get("tint") or tint, float)
    pod_tint = np.asarray(cfg.get("podium_tint") or ALU_TINTS[(r >> 9) % len(ALU_TINTS)], float) * 0.92
    roof_c = lin(ROOF_GREY)
    lod0, lod1, lod2 = soups

    # far: the podium and the shaft as plain prisms
    coarse = fine.simplify(1.2, preserve_topology=True)
    for ring in rings(coarse):
        lod2.walls("far", ring, zb, zp if setback else top, _far_colour(ctx, pod_tint if setback else tint, wall_tex), fid)
    if setback:
        lod2.cap("far", coarse, zp, roof_c, fid)
        sc = shaft.simplify(1.0, preserve_topology=True)
        for ring in rings(sc):
            lod2.walls("far", ring, zp, top, _far_colour(ctx, tint, wall_tex), fid)
        lod2.cap("far", sc, top, roof_c, fid)
    else:
        lod2.cap("far", coarse, top, roof_c, fid)
    if far_only:
        return True

    from .generate import _flat_roof, _mrr, _roof_objects
    centre, long_l, short_l, yaw = _mrr(shaft)
    for k, soup in enumerate((lod0, lod1)):
        rng = S.rng(bid, 5)
        for ring in rings(fine):
            soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
            edge, length, mid, normal, dist = _edges(ring, ctx, origin)
            front = _front_edge(length, dist)
            kind = np.where(dist < 28.0, 1, 2)
            kind[front] = 0
            base_c = lin(pod_tint * 0.80 + 0.10)
            _edge_walls(soup, ctx, ring, kind == 0, "lobby", 4.0, zg, zg + storey, 1, base_c, fid, rng, length)
            _edge_walls(soup, ctx, ring, kind == 1, "storefront", 4.0, zg, zg + storey, 1, base_c, fid, rng, length)
            _edge_walls(soup, ctx, ring, kind == 2, "gv_dock", 7.0, zg, zg + storey, 1, lin(pod_tint), fid, rng, length)
            if k == 0:                                     # canopies: over the entrance and over one dock
                _canopy(soup, ring, edge, normal, front, 0.5, float(np.clip(0.35 * length[front], 4.0, 14.0)), 3.2,
                        zg + storey - 0.5, lin((0.32, 0.33, 0.35)), fid, True, zg)
                docks = np.flatnonzero((kind == 2) & (length >= 9.0))
                if len(docks):
                    i = int(docks[np.argmax(length[docks])])
                    _canopy(soup, ring, edge, normal, i, 0.5, float(min(0.6 * length[i], 18.0)), 2.6, zg + storey - 0.3,
                            lin((0.55, 0.57, 0.60)), fid, False)
        if pod_fl > 1:
            pod_tex, pod_bay = ("gv_alu", 3.6) if gen < 3 else (wall_tex, bay)
            _walls_textured(soup, ctx, fine, pod_tex, pod_bay, zg + storey, zp, storey,
                            lin(pod_tint if pod_tex == "gv_alu" else tint), fid, rng)
        if setback:
            for g in shapely.get_parts(fine.difference(shaft.buffer(0.05))):
                if g.geom_type == "Polygon" and g.area > 1.0:
                    soup.cap("roof", g, zp, roof_c, fid, uv_size=4.0)
        z_wall = top - par
        _walls_textured(soup, ctx, shaft, wall_tex, bay, zp, z_wall, storey, lin(tint), fid, rng)
        if par > 0.02:
            for ring in rings(shaft):
                soup.walls("plain", ring, z_wall, top, lin(tint) * 0.78, fid)
        roof_poly, roof_z = _flat_roof(soup, shaft, p, ROOF_GREY, tint, fid, k == 0)
        if k == 0:
            _roof_objects(lod0, lod1, rec, shaft, roof_poly, roof_z, p, tint, rng, fid, centre, long_l, short_l, yaw)
            u = np.array([np.cos(yaw), np.sin(yaw)])
            w = np.array([-np.sin(yaw), np.cos(yaw)])
            safe = roof_poly.buffer(-1.8)
            for j in range(int(np.clip(area / 900.0, 1, 5))):          # cooling towers beside the plant core
                at = centre + u * (0.32 * long_l * (1 if j % 2 else -1)) + w * (0.22 * short_l * (j // 2 - 0.5))
                if not safe.is_empty and safe.contains(shapely.Point(at)):
                    lod0.box("plain", at, (2.6, 2.6, 2.3), roof_z, yaw, lin((0.70, 0.71, 0.72)), fid, lin((0.30, 0.31, 0.33)))
    return True


# ---------------------------------------------------------------------------------------------- old factory
def _ridged_roof(soup, material, poly, yaw, eave, rise, span, colour, fid, uv_size=None):
    """Metal roof over a footprint: gables whose ridges run along 'yaw'. One gable when 'span' covers the whole
    width, a row of gables (a wide shed) otherwise. Each strip between a ridge and a valley is planar, so the
    footprint is cut into strips and each strip triangulated. Returns the roof height function z(xy)."""
    from .mesh import triangulate
    c, s = np.cos(yaw), np.sin(yaw)
    centre = np.asarray(poly.centroid.coords[0])
    xy = np.asarray(poly.exterior.coords) - centre
    v = -xy[:, 0] * s + xy[:, 1] * c
    v0, v1 = float(v.min()), float(v.max())
    n = max(1, int(round((v1 - v0) / span)))
    half = (v1 - v0) / (2 * n)
    reach = 4.0 * max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1.0)

    def height(pts):
        q = np.asarray(pts, float) - centre
        t = (-q[:, 0] * s + q[:, 1] * c - v0) / half
        return eave + rise * (1.0 - np.abs((t % 2.0) - 1.0))

    for k in range(2 * n):
        a, b = v0 + k * half, v0 + (k + 1) * half
        strip = shapely.Polygon([centre + np.array([-reach * c - q * s, -reach * s + q * c]) for q in (a, b)]
                                + [centre + np.array([reach * c - q * s, reach * s + q * c]) for q in (b, a)])
        piece = poly.intersection(strip)
        tri = triangulate(piece)
        if not len(tri):
            continue
        z = height(tri.reshape(-1, 2)).reshape(-1, 3)
        _tris(soup, material, np.dstack([tri, z]), None if uv_size is None else tri / uv_size, colour, fid)     # slivers of the cut are dropped
    return height


def _factory(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    if "gv_corrugated" not in ctx.tex:
        return False
    p = _layout(rec)
    zg, zb, h, floors = p["zg"], p["zb"], p["h"], p["floors"]
    fine = _foot(rec, origin, 0.2)
    bid = rec["building_id"]
    r = S.seed(bid)
    wall_t = np.asarray(rec.get("tint") or cfg.get("tint") or METAL_WALLS[r % len(METAL_WALLS)], float)
    roof_t = np.asarray(METAL_ROOFS[(r >> 5) % len(METAL_ROOFS)], float)
    from .generate import _mrr
    centre, long_l, short_l, yaw = _mrr(fine)
    pitched = floors <= 2 or str(rec.get("roof_type") or "").startswith(("pitched", "metal_deck"))
    if floors > 3:
        pitched = False
    rise = float(np.clip(0.16 * min(short_l, 18.0), 0.8, 3.2)) if pitched else 0.0
    eave = zg + max(h - rise, 2.6)
    span = short_l if short_l <= 26.0 else 13.0
    lod0, lod1, lod2 = soups
    coarse = fine.simplify(1.0, preserve_topology=True)
    for ring in rings(coarse):
        lod2.walls("far", ring, zb, eave, _far_colour(ctx, wall_t, "gv_corrugated"), fid)
    if pitched:
        _ridged_roof(lod2, "far", coarse, yaw, eave, rise, span if short_l > 26.0 else 1e9, lin(roof_t), fid)
    else:
        lod2.cap("far", coarse, eave, lin(ROOF_GREY), fid)
    if far_only:
        return True
    g_storey = float(min(4.6, eave - zg))
    upper = max(eave - zg - g_storey, 0.0)
    for k, soup in enumerate((lod0, lod1)):
        rng = S.rng(bid, 6)
        for ring in rings(fine):
            soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
            edge, length, mid, normal, dist = _edges(ring, ctx, origin)
            street = (dist < 26.0) & (length >= 5.0)
            if not street.any():
                street[_front_edge(length, dist)] = True
            _edge_walls(soup, ctx, ring, street, "gv_shutter", 6.0, zg, zg + g_storey, 1, lin(wall_t), fid, rng, length)
            _edge_walls(soup, ctx, ring, ~street, "gv_corrugated", 6.0, zg, zg + g_storey, 1, lin(wall_t), fid, rng, length)
            if upper > 0.3:
                _edge_walls(soup, ctx, ring, np.ones(len(ring), bool), "gv_corrugated", 6.0, zg + g_storey, eave,
                            max(1, round(upper / 4.0)), lin(wall_t), fid, rng, length)
        if pitched:
            height = _ridged_roof(soup, "plain", fine, yaw, eave, rise, span if short_l > 26.0 else 1e9, lin(roof_t), fid)
            for ring in rings(fine):                       # gable ends: the wall between the eave line and the roof
                a, b = ring, np.roll(ring, -1, axis=0)
                for q in np.linspace(0.0, 1.0, 9)[:-1]:
                    p0, p1 = a + (b - a) * q, a + (b - a) * (q + 0.125)
                    z0, z1 = height(p0), height(p1)
                    pos = np.stack([np.column_stack([p0, np.full(len(p0), eave)]), np.column_stack([p1, np.full(len(p1), eave)]),
                                    np.column_stack([p1, z1]), np.column_stack([p0, z0])], axis=1)
                    keep = np.maximum(z0, z1) > eave + 0.03
                    if keep.any():
                        tri = np.concatenate([pos[keep][:, [0, 1, 2]], pos[keep][:, [0, 2, 3]]])
                        ok = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-4
                        if ok.any():
                            soup.tris("plain", tri[ok], None, lin(wall_t) * 0.9, fid)
            if k == 0 and long_l > 14.0:                   # ridge ventilators
                u = np.array([np.cos(yaw), np.sin(yaw)])
                for t in np.arange(-0.3, 0.31, 0.3):
                    at = centre + u * t * long_l
                    if fine.contains(shapely.Point(at)):
                        lod0.box("plain", at, (1.6, 0.9, 0.7), float(height(at[None])[0]) - 0.1, yaw, lin((0.62, 0.63, 0.64)), fid)
        else:
            soup.cap("roof", fine, eave, lin(ROOF_GREY), fid, uv_size=4.0)
            for ring in rings(fine):
                soup.walls("plain", ring, eave, eave + 0.5, lin(wall_t) * 0.85, fid)
            if k == 0 and fine.area > 150.0:
                lod0.box("plain", centre, (2.4, 2.4, 2.2), eave, yaw, lin((0.80, 0.78, 0.60)), fid)     # roof water tank
    return True


# ---------------------------------------------------------------------------------------------- 금천구청
def _civic(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    if "gv_fin" not in ctx.tex:
        return False
    p = _layout(rec)
    zg, zb, h, floors, storey, par = p["zg"], p["zb"], p["h"], p["floors"], p["storey"], max(p["par"], 1.2)
    fine = _foot(rec, origin)
    bid = rec["building_id"]
    glass = np.asarray(rec.get("tint") or cfg.get("tint") or (0.52, 0.66, 0.74), float)
    stone = np.asarray(cfg.get("base_tint") or (0.80, 0.79, 0.76), float)
    top = zg + h
    lod0, lod1, lod2 = soups
    coarse = fine.simplify(1.0, preserve_topology=True)
    for ring in rings(coarse):
        lod2.walls("far", ring, zb, top, _far_colour(ctx, glass, "gv_fin"), fid)
    lod2.cap("far", coarse, top, lin(GARDEN) * 0.8 + lin(ROOF_GREY) * 0.2, fid)
    if far_only:
        return True
    from .generate import _mrr
    centre, long_l, short_l, yaw = _mrr(fine)
    for k, soup in enumerate((lod0, lod1)):
        rng = S.rng(bid, 7)
        for ring in rings(fine):
            soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
            edge, length, mid, normal, dist = _edges(ring, ctx, origin)
            front = _front_edge(length, dist, 8.0)
            _edge_walls(soup, ctx, ring, np.ones(len(ring), bool), "lobby", 4.5, zg, zg + storey, 1, lin(stone), fid, rng, length)
            short = (length < 0.45 * short_l) | (length < 6.0)      # narrow faces: solid panels (cores), the rest glass
            _edge_walls(soup, ctx, ring, ~short, "gv_fin", 1.5, zg + storey, top - par, floors - 1, lin(glass), fid, rng, length)
            _edge_walls(soup, ctx, ring, short, "gv_alu", 3.6, zg + storey, top - par, floors - 1, lin(stone * 1.04), fid, rng, length)
            soup.walls("plain", ring, top - par, top, lin(stone) * 0.9, fid)
            if k == 0:
                _canopy(soup, ring, edge, normal, front, 0.5, float(np.clip(0.5 * length[front], 8.0, 20.0)), 5.0,
                        zg + storey + 0.6, lin((0.78, 0.80, 0.82)), fid, True, zg)
        inner = _largest(fine.buffer(-0.4, join_style="mitre")) or fine
        garden = _largest(fine.buffer(-2.2, join_style="mitre"))
        soup.cap("roof", inner, top - par, lin(ROOF_GREY), fid, uv_size=4.0)
        for ring in rings(inner):
            soup.walls("plain", ring[::-1], top - par, top, lin(stone) * 0.8, fid)
        soup.cap("plain", fine.difference(inner), top, lin((0.74, 0.74, 0.72)), fid)
        if garden is not None and garden.area > 100.0:               # 하늘공원: planting beds on the roof
            soup.cap("plain", garden, top - par + 0.25, lin(GARDEN), fid)
            for ring in rings(garden):
                soup.walls("plain", ring, top - par, top - par + 0.25, lin((0.50, 0.44, 0.36)), fid)
        u = np.array([np.cos(yaw), np.sin(yaw)])
        core = shapely.Polygon(rect_ring(centre - u * 0.22 * long_l, 0.26 * long_l, 0.5 * short_l, yaw))
        if fine.buffer(-1.0).contains(core):                         # plant and lift core
            for ring in rings(core):
                soup.walls("blank", ring, top - par, top + 4.2, lin(stone) * 0.9, fid,
                           np.column_stack([np.zeros(len(ring)), np.ones(len(ring))]), (0.0, 1.0))
            soup.cap("roof", core, top + 4.2, lin((0.42, 0.43, 0.44)), fid, uv_size=4.0)
        if k == 0:                                                   # pergola in the roof garden
            at = centre + u * 0.2 * long_l
            if fine.buffer(-3.0).contains(shapely.Point(at)):
                _slab(lod0, rect_ring(at, 6.0, 3.6, yaw), top - par + 2.9, 0.18, lin((0.56, 0.44, 0.32)), fid)
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        w = np.array([-np.sin(yaw), np.cos(yaw)])
                        lod0.box("plain", at + u * sx * 2.7 + w * sy * 1.5, (0.2, 0.2, 2.65), top - par + 0.25, yaw,
                                 lin((0.50, 0.40, 0.30)), fid)
    return True


# ---------------------------------------------------------------------------------------------- 금나래아트홀
def _arts_hall(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    p = _layout(rec)
    zg, zb, h = p["zg"], p["zb"], p["h"]
    fine = _foot(rec, origin)
    bid = rec["building_id"]
    from .generate import _mrr
    centre, long_l, short_l, yaw = _mrr(fine)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    ends = [centre + u * 0.5 * long_l, centre - u * 0.5 * long_l]
    d = ctx.road_distance(np.asarray(ends) + origin[:2])
    if d[1] < d[0]:                                                  # the foyer end is the one nearer a road
        u, yaw = -u, yaw + np.pi
    body_t = np.asarray(rec.get("tint") or cfg.get("tint") or (0.78, 0.76, 0.72), float)
    glass_t = np.asarray(cfg.get("glass_tint") or (0.56, 0.68, 0.74), float)
    foyer_share = float(cfg.get("foyer_share", 0.28))
    fly_share = float(cfg.get("fly_share", 0.30))
    h_fly = float(cfg.get("fly_extra_m", 6.0))
    h_foyer = float(min(cfg.get("foyer_height_m", 0.68 * h), h))

    def strip(a, b, inset=0.0):
        c = centre + u * ((1.0 - (a + b)) * 0.5) * long_l           # a, b: shares measured from the foyer end
        box = shapely.Polygon(rect_ring(c, (b - a) * long_l, short_l + 4.0, yaw))
        g = _largest(fine.intersection(box))
        if g is not None and inset:
            g = _largest(g.buffer(-inset, join_style="mitre"))
        return None if g is None or g.area < 20.0 else shapely.geometry.polygon.orient(g)

    foyer, body, fly = strip(0.0, foyer_share), strip(foyer_share, 1.0), strip(1.0 - fly_share, 1.0, 1.2)
    if body is None:
        return False
    lod0, lod1, lod2 = soups
    volumes = [(body, zg + h, "panel", body_t)]
    if foyer is not None:
        volumes.append((foyer, zg + h_foyer, "curtain", glass_t))
    if fly is not None:
        volumes.append((fly, zg + h + h_fly, "blank", body_t * 0.9))
    for poly, z1, tex, tint in volumes:
        sc = poly.simplify(0.8, preserve_topology=True)
        z0 = zb if tex != "blank" else zg + h - 0.1
        for ring in rings(sc):
            lod2.walls("far", ring, z0, z1, _far_colour(ctx, tint, tex), fid)
        lod2.cap("far", sc, z1, lin(ROOF_GREY), fid)
    if far_only:
        return True
    for k, soup in enumerate((lod0, lod1)):
        rng = S.rng(bid, 8)
        for poly, z1, tex, tint in volumes:
            z0 = zg if tex != "blank" else zg + h - 0.1
            if tex != "blank":
                for ring in rings(poly):
                    soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
            if tex == "curtain":
                _walls_textured(soup, ctx, poly, "curtain", 1.6, z0, z1 - 0.8, (z1 - 0.8 - z0) / 2.0, lin(tint), fid, rng)
                for ring in rings(poly):
                    soup.walls("plain", ring, z1 - 0.8, z1, lin(body_t) * 0.95, fid)
            elif tex == "panel":
                _walls_textured(soup, ctx, poly, "panel", 6.0, z0, z1, 6.0, lin(tint), fid, rng)
            else:
                for ring in rings(poly):
                    soup.walls("blank", ring, z0, z1, lin(tint), fid, np.column_stack([np.zeros(len(ring)), np.ones(len(ring))]), (0.0, 1.0))
            soup.cap("roof", poly, z1, lin(ROOF_GREY), fid, uv_size=4.0)
        if k == 0 and foyer is not None:                              # entrance canopy across the foyer front
            c = centre + u * (0.5 * long_l + 1.6)
            _slab(lod0, rect_ring(c, 3.2, 0.6 * short_l, yaw), zg + 4.2, 0.3, lin((0.32, 0.33, 0.35)), fid)
    return True


# ---------------------------------------------------------------------------------------------- 호압사
def _temple(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    from . import temple
    return temple.build(rec, cfg, ctx, soups, fid, origin, far_only)


MODELS = {"kic": _kic, "factory": _factory, "civic": _civic, "arts_hall": _arts_hall, "temple": _temple}
