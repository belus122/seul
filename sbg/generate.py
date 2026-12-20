"""Building geometry from a database record: three levels of detail.

    lod 0 (close)   textured walls in bands (foundation, ground floor, upper storeys, parapet), roof slab behind a
                    parapet, hip roofs where the register records a pitched roof, stair bulkheads, lift machine
                    rooms, tower plant rooms, roof units, entrance canopies, shop sign bands and projecting signs
    lod 1 (mid)     the same walls and roofs without parapet depth and small objects; silhouette pieces
                    (plant rooms, machine rooms, pitched roofs) are kept
    lod 2 (far)     the simplified footprint extruded to the building height, vertex colours only

What is data and what is not:
    footprint, height, floor count, roof kind, use, year, which floors hold shops  -> database (see its sources)
    storey height = (height - parapet) / floors                                     -> derived from the data
    facade pattern, colours, roof objects, canopies, signs                          -> generic to the building TYPE,
                                                                                       seeded by the building id
Local frame: x east, y north from the tile's south-west corner, z = height above the datum.
"""
import numpy as np
import shapely
import shapely.affinity

from . import style as S
from .mesh import lin, rect_ring, rings

FOUNDATION = 0.6
ROOF_GREY = [(0.62, 0.62, 0.60), (0.55, 0.55, 0.54), (0.70, 0.69, 0.66), (0.48, 0.49, 0.50)]
ROOF_GREEN = [(0.22, 0.42, 0.32), (0.26, 0.46, 0.34), (0.20, 0.38, 0.30)]
ROOF_TILE = [(0.30, 0.30, 0.33), (0.62, 0.34, 0.24), (0.24, 0.33, 0.48), (0.42, 0.24, 0.20), (0.28, 0.40, 0.32)]
ROOF_METAL = [(0.35, 0.48, 0.62), (0.60, 0.62, 0.64), (0.46, 0.50, 0.46)]
SIGN = [(0.92, 0.92, 0.90), (0.84, 0.16, 0.14), (0.12, 0.32, 0.66), (0.96, 0.78, 0.12), (0.10, 0.48, 0.30),
        (0.12, 0.12, 0.13), (0.94, 0.48, 0.12), (0.52, 0.22, 0.56), (0.20, 0.62, 0.74), (0.98, 0.98, 0.98)]
CANOPY = (0.30, 0.31, 0.33)
CONCRETE = (0.58, 0.58, 0.57)
NO_PARAPET = {"greenhouse", "canopy", "shed", "gas_station"}
ENTRANCE = {"office", "office_tower", "officetel", "commercial", "hotel", "public", "school", "apartment",
            "hospital", "retail", "cultural", "religious"}
TOWERS = {"office_tower", "officetel", "hotel"}


class Context:
    """Per-run inputs shared by all buildings: texture info and the road stations (to find the street side)."""

    def __init__(self, tex_info, road_xy=None):
        self.tex = tex_info
        self.road_tree = None
        if road_xy is not None and len(road_xy):
            from scipy.spatial import cKDTree
            self.road_tree = cKDTree(road_xy)

    def road_distance(self, xy):
        if self.road_tree is None:
            return np.full(len(xy), 1e9)
        return self.road_tree.query(xy)[0]


def _clean(poly, tolerance):
    p = poly.simplify(tolerance, preserve_topology=True)
    if p.is_empty or not p.is_valid or p.geom_type != "Polygon" or p.area < 0.6 * poly.area:
        return poly
    return p


def _mrr(poly):
    """Minimum rotated rectangle as (centre, long, short, yaw of the long side)."""
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    l0, l1 = np.hypot(*e0), np.hypot(*e1)
    long_v, long_l, short_l = (e0, l0, l1) if l0 >= l1 else (e1, l1, l0)
    return c.mean(axis=0), float(long_l), float(short_l), float(np.arctan2(long_v[1], long_v[0]))


def _edge_u(lengths, bay, tex_bays, rng, short=None):
    """Texture u range of each wall edge: a whole number of bays; facets too short for a bay sample the pier."""
    n = np.maximum(1, np.round(lengths / bay))
    start = rng.integers(0, tex_bays, len(lengths)).astype(float)
    u = np.column_stack([start, start + n]) / tex_bays
    tiny = lengths < (0.55 * bay if short is None else short)
    u[tiny] = [0.0, 0.012]
    return u


def params(rec):
    """Vertical layout of a building: all heights relative to the datum."""
    cat, floors = rec["building_category"], max(int(rec["above_ground_floors"] or 1), 1)
    h = float(rec["building_height"])
    zg = float(rec["ground_elevation"])
    par = 0.0 if cat in NO_PARAPET or floors < 2 else 0.9
    storey = (h - par) / floors
    if storey < 2.5:
        par, storey = max(0.0, min(par, h - 2.5 * floors)), max((h - max(0.0, min(par, h - 2.5 * floors))) / floors, 2.2)
    elif storey > 6.5 and floors >= 2:
        storey = 6.5
        par = h - storey * floors                       # the rest is a tall crown wall (plant screens on towers)
    return {"zg": zg, "zb": float(rec["ground_min"]) - FOUNDATION, "top": zg + h, "par": par, "storey": storey,
            "floors": floors, "h": h}


def roof_colour(rec, rng):
    cat, year = rec["building_category"], rec["approved_year"] or 2000
    if rec["roof_type"] == "metal_deck":
        return ROOF_METAL[int(rng.integers(len(ROOF_METAL)))]
    if cat in ("villa", "house", "commercial", "office", "school") and year < 2015 and rng.random() < 0.55:
        return ROOF_GREEN[int(rng.integers(len(ROOF_GREEN)))]     # green waterproofing paint
    return ROOF_GREY[int(rng.integers(len(ROOF_GREY)))]


def _hip_roof(soup, poly, eave, rise, colour, fid):
    """Hip roof over the footprint's minimum rotated rectangle, 0.35 m overhang."""
    centre, long_l, short_l, yaw = _mrr(poly)
    long_l, short_l = long_l + 0.7, short_l + 0.7
    c = rect_ring(centre, long_l, short_l, yaw)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    half = max((long_l - short_l) / 2, 0.0)
    r0, r1 = centre - u * half, centre + u * half
    z = lambda p, h: np.array([p[0], p[1], h])
    ridge = eave + rise
    slope = float(np.hypot(short_l / 2, rise))
    tri_uv = [[0, 0], [short_l / 2, 0], [short_l / 4, slope / 2]]
    soup.quads("roof_tile", [z(c[0], eave), z(c[1], eave), z(r1, ridge), z(r0, ridge)],
               [[0, 0], [long_l / 2, 0], [(long_l - short_l / 2) / 2, slope / 2], [short_l / 4, slope / 2]], colour, fid)
    soup.quads("roof_tile", [z(c[2], eave), z(c[3], eave), z(r0, ridge), z(r1, ridge)],
               [[0, 0], [long_l / 2, 0], [(long_l - short_l / 2) / 2, slope / 2], [short_l / 4, slope / 2]], colour, fid)
    soup.tris("roof_tile", [z(c[1], eave), z(c[2], eave), z(r1, ridge)], tri_uv, colour, fid)
    soup.tris("roof_tile", [z(c[3], eave), z(c[0], eave), z(r0, ridge)], tri_uv, colour, fid)


def _walls(soup, rec, poly, st, p, ctx, rng, tint, fid, z_low, z_high, with_ground, long_yaw, long_l):
    """Banded, textured walls of one volume from z_low to z_high. Returns the ring list used."""
    tex = ctx.tex
    wall_tex, ground_tex = st["wall"], st["ground"] if with_ground else None
    wi = tex[wall_tex]
    wall_c, base_c = lin(tint), lin(np.asarray(tint) * 0.62 + 0.20)
    storey, floors = p["storey"], p["floors"]
    upper_floors = floors - (1 if ground_tex else 0)
    z_ground_top = z_low + storey if ground_tex else z_low
    z_wall_top = min(z_ground_top + upper_floors * storey, z_high)
    ring_list = rings(poly)
    for ring in ring_list:
        edge = np.roll(ring, -1, axis=0) - ring
        length = np.hypot(edge[:, 0], edge[:, 1])
        if p["zb"] < z_low - 0.01 and z_low <= p["zg"] + 0.01:
            soup.walls("plain", ring, p["zb"], z_low, lin(CONCRETE), fid)
        if ground_tex:
            gi = tex[ground_tex]
            gbay = 4.0
            ug = _edge_u(length, gbay, gi["bays"], rng, short=1.8)
            gcol = wall_c if ground_tex in ("pilotis", "apt_base", "apt_base_stone", "villa_base") else base_c
            soup.walls(ground_tex, ring, z_low, z_ground_top, gcol, fid, ug, (0.0, 1.0))
        if upper_floors > 0 and z_wall_top > z_ground_top + 0.2:
            u = _edge_u(length, st["bay"], wi["bays"], rng)
            v = (0.0, upper_floors / wi["floors"])
            side = st.get("side")
            if side and long_l > 0:
                along = np.abs(edge[:, 0] * np.cos(long_yaw) + edge[:, 1] * np.sin(long_yaw)) / np.maximum(length, 1e-6)
                gable = (along < 0.5) & (length < 0.6 * long_l)
                if gable.any():
                    bi = tex["blank"]
                    ub = np.column_stack([np.zeros(len(length)), length / 8.0])
                    _subset_walls(soup, "blank", ring, gable, z_ground_top, z_wall_top, wall_c, fid, ub,
                                  (0.0, upper_floors / bi["floors"]))
                    _subset_walls(soup, wall_tex, ring, ~gable, z_ground_top, z_wall_top, wall_c, fid, u, v)
                else:
                    soup.walls(wall_tex, ring, z_ground_top, z_wall_top, wall_c, fid, u, v)
            else:
                soup.walls(wall_tex, ring, z_ground_top, z_wall_top, wall_c, fid, u, v)
        if z_high > z_wall_top + 0.02:
            soup.walls("plain", ring, z_wall_top, z_high, wall_c * 0.94, fid)
    return ring_list, z_ground_top


def _subset_walls(soup, material, ring, mask, z0, z1, colour, fid, u, v):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return
    a, b = ring[idx], np.roll(ring, -1, axis=0)[idx]
    pos = np.empty((len(idx), 4, 3))
    pos[:, 0, :2], pos[:, 1, :2], pos[:, 2, :2], pos[:, 3, :2] = a, b, b, a
    pos[:, 0, 2] = pos[:, 1, 2] = z0
    pos[:, 2, 2] = pos[:, 3, 2] = z1
    uv = np.zeros((len(idx), 4, 2))
    uv[:, 0, 0] = uv[:, 3, 0] = u[idx, 0]
    uv[:, 1, 0] = uv[:, 2, 0] = u[idx, 1]
    uv[:, 0, 1] = uv[:, 1, 1] = -v[0]
    uv[:, 2, 1] = uv[:, 3, 1] = -v[1]
    soup.quads(material, pos, uv, colour, fid)


def _flat_roof(soup, poly, p, colour, tint, fid, detailed):
    """Roof slab; with 'detailed', sunk behind a parapet (inner wall faces and a coping ring)."""
    top, par = p["top"], p["par"]
    if detailed and par >= 0.5:
        inner = poly.buffer(-0.22, join_style="mitre")
        if inner.geom_type == "Polygon" and not inner.is_empty and inner.area > 0.5 * poly.area:
            soup.cap("roof", inner, top - par, lin(colour), fid, uv_size=4.0)
            for ring in rings(inner):
                soup.walls("plain", ring[::-1], top - par, top, lin(tint) * 0.80, fid)
            soup.cap("plain", poly.difference(inner), top, lin((0.74, 0.74, 0.72)), fid)
            return inner, top - par
    soup.cap("roof", poly, top, lin(colour), fid, uv_size=4.0)
    return poly, top


def _roof_objects(lod0, lod1, rec, poly, roof_poly, roof_z, p, tint, rng, fid, centre, long_l, short_l, yaw):
    cat, floors, area = rec["building_category"], p["floors"], poly.area
    dark = lin(np.asarray(tint) * 0.82)
    safe = roof_poly.buffer(-0.5)
    if safe.is_empty:
        return
    shapely.prepare(safe)

    def place(soups, cx, cy, size, colour, top_colour=None):
        ring = rect_ring((cx, cy), size[0], size[1], yaw)
        if not safe.contains(shapely.Polygon(ring)):
            return False
        for s in soups:
            s.box("plain", (cx, cy), size, roof_z, yaw, colour, fid, top_colour)
        return True

    u = np.array([np.cos(yaw), np.sin(yaw)])
    if cat in TOWERS or (cat == "apartment" and floors >= 25 and long_l < 2.2 * short_l) or \
            (cat in ("office", "commercial", "retail", "hospital", "cultural") and floors >= 8 and area > 500):
        inset = max(2.5, 0.18 * np.sqrt(area))
        core = poly.buffer(-inset, join_style="mitre")
        if not core.is_empty:
            core = max(shapely.get_parts(core), key=lambda g: g.area)
            if core.geom_type == "Polygon" and core.area >= 30:
                core = _clean(core, 0.5)
                h = float(np.clip(3.5 + 0.02 * p["h"], 3.5, 9.0))
                for s in (lod0, lod1):
                    for ring in rings(core):
                        s.walls("blank", ring, roof_z, p["top"] + h, dark, fid,
                                np.column_stack([np.zeros(len(ring)), np.ones(len(ring))]), (0.0, 1.0))
                    s.cap("roof", core, p["top"] + h, lin((0.42, 0.43, 0.44)), fid, uv_size=4.0)
        return
    if cat == "apartment":
        n = int(np.clip(round(long_l / 20.0), 1, 8))               # one lift and stair core about every 20 m
        for k in range(n):
            c = centre + u * ((k + 0.5) / n - 0.5) * long_l
            place((lod0, lod1), c[0], c[1], (5.0, float(min(max(short_l * 0.45, 3.0), 6.0)), 3.2), lin(tint) * 0.9,
                  lin((0.55, 0.55, 0.54)))
        return
    if floors >= 3 and cat in ("villa", "commercial", "office", "school", "public", "hospital", "religious"):
        w = np.array([-np.sin(yaw), np.cos(yaw)])
        for _ in range(6):                                           # stair bulkhead (옥탑)
            c = centre + u * rng.uniform(-0.3, 0.3) * long_l + w * rng.uniform(-0.25, 0.25) * short_l
            if place((lod0, lod1) if floors >= 5 else (lod0,), c[0], c[1], (3.4, 4.2, 2.7), lin(tint) * 0.92,
                     lin((0.56, 0.56, 0.55))):
                break
    if cat in ("commercial", "office", "retail", "hospital", "public", "school") and area > 120:
        w = np.array([-np.sin(yaw), np.cos(yaw)])
        for _ in range(int(rng.integers(1, 4))):                     # roof units
            c = centre + u * rng.uniform(-0.38, 0.38) * long_l + w * rng.uniform(-0.35, 0.35) * short_l
            place((lod0,), c[0], c[1], (rng.uniform(1.0, 2.2), rng.uniform(0.8, 1.4), rng.uniform(0.9, 1.6)),
                  lin((0.66, 0.67, 0.68)))


def _street_edges(ring, ctx):
    """(lengths, midpoints, outward unit normals, distance from each edge midpoint to the nearest road)."""
    edge = np.roll(ring, -1, axis=0) - ring
    length = np.hypot(edge[:, 0], edge[:, 1])
    mid = ring + edge / 2
    normal = np.column_stack([edge[:, 1], -edge[:, 0]]) / np.maximum(length, 1e-6)[:, None]
    return edge, length, mid, normal


def _ground_objects(lod0, rec, ring, p, st, z_ground_top, ctx, rng, fid, origin):
    cat = rec["building_category"]
    edge, length, mid, normal = _street_edges(ring, ctx)
    dist = ctx.road_distance(mid + origin + normal * 1.0)
    ok = length >= 3.0
    if not ok.any():
        return
    score = np.where(ok, dist - 0.15 * length, 1e9)
    front = int(np.argmin(score))
    zg, storey = p["zg"], p["storey"]
    # entrance canopy on the street side
    if cat in ENTRANCE and p["floors"] >= 2:
        n = int(np.clip(round(length[front] / 22.0), 1, 6)) if cat == "apartment" else 1
        for k in range(n):
            t = (k + 0.5) / n + (rng.uniform(-0.12, 0.12) if n == 1 else 0.0)
            width = float(np.clip(length[front] / n * 0.4, 2.4, 9.0 if cat in TOWERS else 5.0))
            depth = 2.6 if cat in TOWERS or cat == "hospital" else 1.6
            c = ring[front] + edge[front] * t + normal[front] * depth / 2
            yaw = float(np.arctan2(edge[front][1], edge[front][0]))
            z = zg + min(3.0, storey - 0.5)
            r = rect_ring(c, width, depth, yaw)
            lod0.walls("plain", r, z, z + 0.25, lin(CANOPY), fid)
            pos = np.column_stack([r, np.full(4, z + 0.25)])
            lod0.quads("plain", pos[None], None, lin((0.50, 0.51, 0.52)), fid)
            lod0.quads("plain", np.column_stack([r[::-1], np.full(4, z)])[None], None, lin((0.80, 0.80, 0.78)), fid)
    # shop sign band and projecting signs, on the walls that face a road
    shops = (rec["retail_floors"] or "").split(",") if rec["retail_floors"] else []
    if st["ground"] == "storefront" and p["floors"] >= 2 and (cat in ("commercial", "retail") or "1" in shops):
        facing = ok & (dist < 30.0) & (length >= 4.0)
        z0, z1 = z_ground_top - 0.78, z_ground_top - 0.06
        for i in np.flatnonzero(facing):
            d = edge[i] / length[i]
            s = 0.25
            while s < length[i] - 1.2:
                w = min(float(rng.uniform(3.0, 6.5)), length[i] - 0.25 - s)
                if w < 1.5:
                    break
                a = ring[i] + d * s + normal[i] * 0.12
                b = a + d * w
                col = lin(SIGN[int(rng.integers(len(SIGN)))])
                lod0.quads("plain", [[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]], None, col, fid)
                s += w + 0.12
        upper = [f for f in shops if f.isdigit() and int(f) >= 2]
        if facing.any() and (upper or rng.random() < 0.35) and p["floors"] >= 3:
            i = int(np.flatnonzero(facing)[np.argmin(dist[facing])])
            d = edge[i] / length[i]
            for k in range(int(rng.integers(1, 4))):
                at = ring[i] + d * float(rng.uniform(0.6, max(length[i] - 0.6, 0.7))) + normal[i] * 0.55
                h = float(min(rng.uniform(2.2, 4.2), (p["floors"] - 1) * storey - 0.6))
                if h < 1.2:
                    break
                yaw = float(np.arctan2(normal[i][1], normal[i][0]))
                lod0.box("plain", at, (0.9, 0.16, h), z_ground_top + 0.3 + k * 0.2, yaw, lin(SIGN[int(rng.integers(len(SIGN)))]), fid)


def build(rec, part_rows, ctx, soups, fid, origin, far_only=False):
    """Add one building to the three soups (lod 0, 1, 2). origin = tile south-west corner (E, N).
    Returns the triangle counts added per LOD."""
    if str(rec.get("geometry_type") or "").startswith("landmark:"):     # a landmark with its own generator
        from . import landmarks
        done = landmarks.build(rec, part_rows, ctx, soups, fid, origin, far_only)
        if done is not None:
            return done
    if rec.get("geometry_type") in ("hanok", "landmark:hanok"):     # traditional timber house (sbg/hanok.py, 종로구)
        from . import hanok
        done = hanok.build(rec, ctx, soups, fid, origin, far_only)
        if done is not None:
            return done
    lod0, lod1, lod2 = soups
    before = [s.triangles() for s in soups]
    bid, cat = rec["building_id"], rec["building_category"]
    st = S.STYLES.get(rec["model_type"], S.STYLES["shop_tile"])
    rng = S.rng(bid, 1)
    tint = np.asarray(rec.get("tint") or S.tint(bid, rec["model_type"] if rec["model_type"] in S.STYLES else "shop_tile"))
    p = params(rec)
    shift = np.array(origin)
    poly = shapely.affinity.translate(rec["poly"], -shift[0], -shift[1])
    fine = _clean(poly, 0.15)
    centre, long_l, short_l, yaw = _mrr(fine)
    rcol = roof_colour(rec, rng)
    wi = ctx.tex[st["wall"]]
    far = lin(tint) * np.asarray(wi["mean"]) / 0.80                 # wall colour seen from afar: tint x texture mean

    # ---- far LOD: simplified prism
    coarse = _clean(poly, 1.2)
    for ring in rings(coarse):
        lod2.walls("far", ring, p["zb"], p["top"], np.clip(far, 0, 1), fid)
    lod2.cap("far", coarse, p["top"], lin(rcol), fid)
    if far_only:
        return [0, 0, lod2.triangles() - before[2]]

    volumes = []
    if part_rows:                                                    # Simple 3D Buildings: the parts are the model
        covered = shapely.unary_union([pr["poly"] for pr in part_rows])
        scale = p["h"] / max(float(pr["height"]) for pr in part_rows)     # parts are scaled to the building height
        for pr in part_rows:
            volumes.append((shapely.affinity.translate(pr["poly"], -shift[0], -shift[1]),
                            p["zg"] + scale * float(pr["min_height"] or 0.0), p["zg"] + scale * float(pr["height"])))
        rest = rec["poly"].difference(covered.buffer(0.2))
        rest = [g for g in shapely.get_parts(rest) if g.geom_type == "Polygon" and g.area > 25.0]
        low = scale * min(float(pr["height"]) for pr in part_rows)
        volumes += [(shapely.affinity.translate(g, -shift[0], -shift[1]), p["zg"], p["zg"] + min(low, p["h"])) for g in rest]
    if volumes:
        for vol, z_low, z_high in volumes:
            vol = _clean(vol, 0.15)
            q = dict(p, top=z_high, par=0.0, floors=max(1, int(round((z_high - z_low) / p["storey"]))))
            q["zb"] = p["zb"] if z_low <= p["zg"] + 0.01 else z_low
            for s in (lod0, lod1):
                _walls(s, rec, vol, st, q, ctx, S.rng(bid, 2), tint, fid, z_low, z_high, z_low <= p["zg"] + 0.01 and bool(st["ground"]), yaw, 0.0)
                s.cap("roof", vol, z_high, lin(rcol), fid, uv_size=4.0)
                if z_low > p["zg"] + 0.5:
                    s.cap("plain", vol, z_low, lin(CONCRETE), fid, down=True)
        return [s.triangles() - b for s, b in zip(soups, before)]

    if cat == "canopy":                                              # a roof on posts: slab only
        for s in (lod0, lod1):
            for ring in rings(fine):
                s.walls("plain", ring, p["top"] - 0.45, p["top"], lin(tint), fid)
            s.cap("plain", fine, p["top"], lin(tint) * 0.9, fid)
            s.cap("plain", fine, p["top"] - 0.45, lin(tint) * 0.8, fid, down=True)
        return [s.triangles() - b for s, b in zip(soups, before)]

    pitched = (rec["roof_type"] or "").startswith("pitched") and p["floors"] <= 4 and short_l >= 4.0 \
        and fine.area / max(long_l * short_l, 1.0) >= 0.78 and cat in ("house", "villa", "religious", "school", "public", "commercial")
    rise = float(np.clip(0.32 * short_l / 2, 1.0, 3.0)) if pitched else 0.0
    if pitched:
        rise = min(rise, p["h"] * 0.4)
        q = dict(p, par=0.0, storey=(p["h"] - rise) / p["floors"])
        tile_c = lin(ROOF_TILE[int(rng.integers(len(ROOF_TILE)))])
    with_ground = bool(st["ground"]) and p["floors"] >= 2
    for k, s in enumerate((lod0, lod1)):
        ring_list, z_ground_top = _walls(s, rec, fine, st, q if pitched else p, ctx, S.rng(bid, 2), tint, fid,
                                         p["zg"], p["top"] - rise, with_ground, yaw, long_l)
        if pitched:
            s.cap("plain", fine, p["top"] - rise, lin(CONCRETE), fid)
            _hip_roof(s, fine, p["top"] - rise, rise, tile_c, fid)
        elif cat == "greenhouse":
            s.cap("greenhouse", fine, p["top"], lin(tint), fid, uv_size=3.0)
        else:
            roof_poly, roof_z = _flat_roof(s, fine, p, rcol, tint, fid, detailed=(k == 0))
            if k == 0:
                _roof_objects(lod0, lod1, rec, fine, roof_poly, roof_z, p, tint, rng, fid, centre, long_l, short_l, yaw)
        if k == 0 and cat not in NO_PARAPET:
            _ground_objects(lod0, rec, ring_list[0], q if pitched else p, st, z_ground_top, ctx, rng, fid, shift)
    return [s.triangles() - b for s, b in zip(soups, before)]
