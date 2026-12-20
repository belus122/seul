"""Yeouido landmarks as built geometry (second generation of sbg/landmarks_yeongdeungpo.py).

The first generation gave each landmark its silhouette and wrapped it in a shared facade texture. Here the facade
itself is geometry: every glass panel is a face standing proud of a dark backing (the joints are the gaps between
panels), shafts, channels, bands, louvres, signs, roof plant and masts are separate volumes, and the materials are
untextured PBR materials of the district configuration ('materials': glass, metal, gloss) coloured per face.
The far LOD stays the first generation's.

    sixty_three   63스퀘어: the flared slab; on its broad faces a grid of gold panels (35 x 120), on its narrow ends
                  a dark corner channel, gold panels, a rounded gold shaft, a blue glass strip and gold panels;
                  dark returns where the flare stands out past the ends; a blue band, a louvre band and the name
                  sign under the roof; roof plant and a red-and-white lattice mast

What is data, what was read off photographs and what is assumed is listed per model in the landmark entry of
config/buildings_yeongdeungpo.json ('reference') and in docs/buildings/yeongdeungpo/LANDMARKS.md.
Frame as in sbg.generate: x east, y north from the tile corner, z above the datum.
"""
import numpy as np
import shapely
import shapely.affinity

from . import style as S
from .landmarks import _layout, _local
from .landmarks_yeongdeungpo import CONCRETE, _axes, _gold_tower, _rect
from .mesh import lin, triangulate

UP = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------------------------- face builder
class Faces:
    """Quads and triangles collected per material, each with its own colour; flushed into a Soup."""

    def __init__(self):
        self.q, self.t = {}, {}

    def quads(self, material, pos, colour):
        pos = np.asarray(pos, float).reshape(-1, 4, 3)
        if len(pos):
            col = np.broadcast_to(np.asarray(colour, float).reshape(-1, 3), (len(pos), 3))
            self.q.setdefault(material, []).append((pos, col))

    def tris(self, material, pos, colour):
        pos = np.asarray(pos, float).reshape(-1, 3, 3)
        if len(pos):
            col = np.broadcast_to(np.asarray(colour, float).reshape(-1, 3), (len(pos), 3))
            self.t.setdefault(material, []).append((pos, col))

    def box(self, material, centre, size, z0, yaw, colour, top=True):
        """Box of size (along yaw, across, height) on its base centre: four sides and a top."""
        cu, su = np.cos(yaw), np.sin(yaw)
        u, w = np.array([cu, su]) * size[0] / 2, np.array([-su, cu]) * size[1] / 2
        c = np.asarray(centre, float)
        ring = [c - u - w, c + u - w, c + u + w, c - u + w]
        self.prism(material, ring, z0, z0 + size[2], colour, top=top)

    def prism(self, material, ring, z0, z1, colour, top=True, bottom=False, top_colour=None):
        """Vertical prism on a counter-clockwise ring (convex rings get a fan cap)."""
        ring = np.asarray(ring, float)
        m = len(ring)
        nxt = np.roll(ring, -1, axis=0)
        quads = np.empty((m, 4, 3))
        quads[:, 0, :2], quads[:, 1, :2], quads[:, 2, :2], quads[:, 3, :2] = ring, nxt, nxt, ring
        quads[:, 0, 2] = quads[:, 1, 2] = z0
        quads[:, 2, 2] = quads[:, 3, 2] = z1
        self.quads(material, quads, colour)
        for flag, z, flip in ((top, z1, False), (bottom, z0, True)):
            if flag:
                fan = np.array([[ring[0], ring[i], ring[i + 1]] for i in range(1, m - 1)])
                tri = np.dstack([fan, np.full(fan.shape[:2], z)])
                self.tris(material, tri[:, ::-1] if flip else tri, colour if top_colour is None or flip else top_colour)

    def frustum(self, material, centre, w0, w1, z0, z1, yaw, colour):
        """Square frustum (side w0 at z0, w1 at z1), sides only."""
        cu, su = np.cos(yaw), np.sin(yaw)
        u, w = np.array([cu, su]), np.array([-su, cu])
        c = np.asarray(centre, float)
        lo = [c + (-u - w) * w0 / 2, c + (u - w) * w0 / 2, c + (u + w) * w0 / 2, c + (-u + w) * w0 / 2]
        hi = [c + (-u - w) * w1 / 2, c + (u - w) * w1 / 2, c + (u + w) * w1 / 2, c + (-u + w) * w1 / 2]
        quads = [[[*lo[i], z0], [*lo[(i + 1) % 4], z0], [*hi[(i + 1) % 4], z1], [*hi[i], z1]] for i in range(4)]
        self.quads(material, quads, colour)

    def flush(self, soup, fid):
        for material, items in self.q.items():
            soup.quads(material, np.concatenate([p for p, _ in items]), None, np.concatenate([c for _, c in items]), fid)
        for material, items in self.t.items():
            soup.tris(material, np.concatenate([p for p, _ in items]), None, np.concatenate([np.repeat(c, 1, axis=0) for _, c in items]), fid)


def _grid(origin, right, normal, t_edges, z_edges, depth, zg, gap=0.0):
    """Cells of a t x z grid on the face P = origin + t right + depth(z) normal (seen from outside 'right' points to
    the viewer's right), each shrunk by 'gap' on every side. Returns quads (rows, columns, 4, 3)."""
    t_edges, z_edges = np.asarray(t_edges, float), np.asarray(z_edges, float)
    t0, t1 = t_edges[:-1] + gap, t_edges[1:] - gap
    z0, z1 = z_edges[:-1] + gap, z_edges[1:] - gap
    T0, Z0 = np.meshgrid(t0, z0)
    T1, Z1 = np.meshgrid(t1, z1)
    D0, D1 = depth(Z0), depth(Z1)

    def pt(T, Z, D):
        return np.stack([origin[0] + T * right[0] + D * normal[0], origin[1] + T * right[1] + D * normal[1], zg + Z], axis=-1)

    return np.stack([pt(T0, Z0, D0), pt(T1, Z0, D0), pt(T1, Z1, D1), pt(T0, Z1, D1)], axis=2)


def _const(value):
    return lambda z: np.full(np.shape(z), float(value))


def _on_face(poly, origin, right, normal, depth, z_base):
    """Triangles of a polygon drawn in face coordinates (x along 'right', y up from z_base), set on the face."""
    tri = triangulate(poly)
    if not len(tri):
        return np.zeros((0, 3, 3))
    x, y = tri[..., 0], tri[..., 1]
    return np.stack([origin[0] + x * right[0] + depth * normal[0], origin[1] + x * right[1] + depth * normal[1], z_base + y], axis=-1)


# ---------------------------------------------------------------------------------------------- stroke lettering
def _arch(x0, x1, y_spring, y_base):
    r = (x1 - x0) / 2.0
    ang = np.linspace(np.pi, 0.0, 9)
    pts = [(x0 + r + r * np.cos(a), y_spring + r * np.sin(a)) for a in ang]
    return [(x0, y_base)] + pts + [(x1, y_base)]


_GLYPHS = {   # strokes in a unit box (cap height 1), advance width
    "H": ([[(0, 0), (0, 1)], [(0.62, 0), (0.62, 1)], [(0, 0.5), (0.62, 0.5)]], 0.62),
    "a": ([[(0.61, 0), (0.61, 0.62)], "ring:0.30,0.31,0.31"], 0.61),
    "n": ([[(0, 0), (0, 0.62)], _arch(0.0, 0.56, 0.34, 0.0)[1:]], 0.56),
    "w": ([[(0, 0.62), (0.16, 0), (0.34, 0.5), (0.52, 0), (0.68, 0.62)]], 0.68),
    "h": ([[(0, 0), (0, 1)], _arch(0.0, 0.56, 0.34, 0.0)[1:]], 0.56),
}


def _lettering(text, cap, stroke=0.14, spacing=0.2):
    """Polygons of a word in a plain stroke alphabet, cap height 'cap' metres, starting at x = 0. Returns
    (geometry, width)."""
    shapes, x = [], 0.0
    for ch in text:
        strokes, adv = _GLYPHS[ch]
        for s in strokes:
            if isinstance(s, str):
                cx, cy, r = (float(v) for v in s.split(":")[1].split(","))
                line = shapely.Point(cx, cy).buffer(r, 12).exterior
            else:
                line = shapely.LineString(s)
            shapes.append(shapely.affinity.translate(line.buffer(stroke / 2.0, cap_style="flat", join_style="mitre", quad_segs=2), x, 0))
        x += adv + spacing
    geom = shapely.affinity.scale(shapely.unary_union(shapes), cap, cap, origin=(0, 0))
    return geom, (x - spacing) * cap


# ---------------------------------------------------------------------------------------------- 63스퀘어
def _sixty_three(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """63스퀘어 as panels and volumes.

    From the mapped parts (as sbg.landmarks_yeongdeungpo.gold_tower): the slab's rectangle (axes, length, width at
    the top), the width the broad faces reach at the ground, the height where the flare ends, the roof structure.
    Read off photographs (Wikimedia Commons '63 Building.jpg' and others, see the landmark entry): the panel grid
    (about 35 panels along a broad face, two rows a storey), the order of elements on a narrow end and their share
    of its width, the dark returns of the flare, the blue band, the louvre band and the sign under the roof, the
    lattice mast near the north-east end.
    Assumed: the flare curve, depths of the shaft and channels, that both ends and both broad faces are alike,
    panel colours, the letter shapes of the sign."""
    _gold_tower(rec, parts, cfg, ctx, soups, fid, origin, True)             # far LOD: the first generation's shell
    if far_only:
        return True
    p = _layout(rec)
    zg, zb, H = p["zg"], p["zb"], p["h"]
    top = max(float(q["height"]) for q in parts)
    ground = [q for q in parts if float(q["min_height"] or 0.0) < 1.0]
    tall = [q for q in ground if float(q["height"]) >= 0.9 * top]
    slab = max((q for q in tall if q["poly"].area > 400.0), key=lambda q: q["poly"].area, default=None)
    if slab is None:
        return False
    c, u, w, long_l, short_l = _axes(_local(slab["poly"], origin))
    toward = np.radians(float(cfg.get("mast_bearing_deg", 52.0)))
    if u @ np.array([np.sin(toward), np.cos(toward)]) < 0:                 # u points to the end that carries the mast
        u, w = -u, -w
    a, bt = long_l / 2.0, short_l / 2.0
    flanks = [q for q in ground if 0.2 * top < float(q["height"]) < 0.8 * top and q["poly"].area > 100.0]
    bb = bt + float(np.mean([_axes(q["poly"])[4] for q in flanks])) if flanks else 1.6 * bt
    zc = min(float(cfg.get("flare_top_m") or (np.mean([float(q["height"]) for q in flanks]) if flanks else 0.5 * H)), 0.8 * H)
    power = float(cfg.get("flare_power", 1.8))
    floors = max(int(rec["above_ground_floors"] or 60), 1)
    gold = lin(cfg.get("tint") or (0.95, 0.74, 0.45))
    blue = lin(cfg.get("band_colour") or (0.20, 0.42, 0.56))
    dark = lin((0.13, 0.10, 0.07))
    bronze = lin(cfg.get("return_colour") or (0.20, 0.14, 0.09))
    shaft_glass = lin(cfg.get("shaft_glass_colour") or (0.10, 0.20, 0.32))
    rng = S.rng(rec["building_id"], 11)

    def half(z):
        return bt + (bb - bt) * np.clip(1.0 - np.asarray(z, float) / zc, 0.0, 1.0) ** power

    def tower(soup, detail):
        f = Faces()
        rows = 2 * floors if detail else floors
        cols = int(cfg.get("panels_long", 35)) if detail else 1
        gap, proud = (0.035, 0.05) if detail else (0.0, 0.0)
        z_edges = np.linspace(0.0, H, rows + 1)
        hr = H / (2.0 * floors)                                    # half a storey: one panel row of the close LOD
        z_band, z_louvre, z_signs = (H - 6 * hr, H - 5 * hr), (H - 4 * hr, H - 3 * hr), H - 3 * hr
        per = rows // floors
        mech = [slice(int(round(share_h * floors)) * per, int(round(share_h * floors)) * per + per)
                for share_h in cfg.get("plant_floors_at", (0.39, 0.72))]          # plant storeys: dark bands on the ends
        louvre_c = lin((0.05, 0.05, 0.06))
        coarse = np.concatenate([np.linspace(0.0, zc, 13), [H]])

        def tint(shape, spread):
            return gold[None, None] * (1.0 + spread * rng.standard_normal(shape + (1,)))

        # ---- broad faces: backing sheet, panels, bands
        for sgn in (1.0, -1.0):
            n, r = sgn * w, -sgn * u
            if detail:
                f.quads("plain", _grid(c, r, n, [-a, a], coarse, half, zg), dark)
            q = _grid(c, r, n, np.linspace(-a, a, cols + 1), z_edges, lambda z: half(z) + proud, zg, gap)
            col = tint(q.shape[:2], 0.045 if detail else 0.015).copy()
            for m in mech:
                col[m] *= 0.88
            if detail:
                lo, hi = int(round(0.12 * cols)), int(round(0.88 * cols))
                col[rows - 6] = blue * (1.0 + 0.05 * rng.standard_normal((q.shape[1], 1)))
                col[rows - 4, lo:hi] = lin((0.03, 0.03, 0.035))
                f.quads("glass", q, col.reshape(-1, 3))
            else:
                f.quads("glass", q, col.reshape(-1, 3))
                f.quads("glass", _grid(c, r, n, [-a, a], z_band, _const(bt + 0.06), zg), blue)
                f.quads("plain", _grid(c, r, n, [-0.76 * a, 0.76 * a], z_louvre, _const(bt + 0.06), zg), lin((0.03, 0.03, 0.035)))
            # the sign: a symbol of three rings and the name, on the rows above the louvre band
            cap = float(cfg.get("sign_cap_m", 4.6))
            word, width = _lettering(cfg.get("sign_text", "Hanwha"), cap)
            ring_r = 0.62 * cap
            rings3 = shapely.unary_union([shapely.Point(ring_r * (1.0 + 0.55 * np.cos(t)), 0.5 * cap + 0.55 * ring_r * np.sin(t))
                                          .buffer(0.62 * ring_r, 8).exterior.buffer(0.09 * cap) for t in np.radians([90, 210, 330])])
            total = 2.4 * ring_r + 0.5 * cap + width
            x0 = -total / 2.0
            z_sign = zg + z_signs + 0.5 * (H - z_signs - cap)
            if detail:
                f.tris("gloss", _on_face(shapely.affinity.translate(rings3, x0, 0), c, r, n, bt + 0.22, z_sign), lin((0.93, 0.42, 0.08)))
                f.tris("gloss", _on_face(shapely.affinity.translate(word, x0 + 2.4 * ring_r + 0.5 * cap, 0), c, r, n, bt + 0.22, z_sign),
                       lin((0.03, 0.03, 0.03)))
            else:
                f.quads("plain", _grid(c, r, n, [x0 + 2.6 * ring_r, x0 + total], [z_sign - zg + 0.2 * cap, z_sign - zg + 0.8 * cap],
                                       _const(bt + 0.1), zg), lin((0.05, 0.05, 0.05)))
                f.quads("plain", _grid(c, r, n, [x0, x0 + 2.2 * ring_r], [z_sign - zg, z_sign - zg + cap], _const(bt + 0.1), zg),
                        lin((0.93, 0.42, 0.08)))

        # ---- narrow ends: channel | gold | rounded shaft | blue glass strip | gold | channel, and the flare returns
        W = 2.0 * bt
        share = np.cumsum([0.0, 0.06, 0.247, 0.20, 0.213, 0.22, 0.06]) * W - bt
        depth_shaft, depth_strip, recess = float(cfg.get("shaft_depth_m", 2.2)), 0.35, 0.7
        for sgn in (1.0, -1.0):
            n, r = sgn * u, sgn * w
            f.quads("plain", _grid(c, r, n, [share[1], share[5]], [0.0, H], _const(a - 0.02), zg), dark)
            for lo, hi in ((share[0], share[1]), (share[5], share[6])):               # corner channels, recessed
                f.quads("plain", _grid(c, r, n, [lo, hi], [0.0, H], _const(a - recess), zg), lin((0.04, 0.04, 0.045)))
            for lo, hi in ((share[1], share[2]), (share[4], share[5])):               # gold panel strips
                k = 4 if detail else 1
                q = _grid(c, r, n, np.linspace(lo, hi, k + 1), z_edges, _const(a + proud), zg, gap)
                col = tint(q.shape[:2], 0.045 if detail else 0.015).copy()
                for m in mech:
                    col[m] = louvre_c
                if detail:
                    col[rows - 6] = blue
                f.quads("glass", q, col.reshape(-1, 3))
                if not detail:
                    f.quads("glass", _grid(c, r, n, [lo, hi], z_band, _const(a + 0.06), zg), blue)
                for edge, sign in ((lo, -1.0), (hi, 1.0)):                             # reveal towards the channel
                    if abs(edge - share[1]) < 1e-6 or abs(edge - share[5]) < 1e-6:
                        o = c + edge * r + (a - recess) * n
                        side = _grid(o, n, r, [0.0, recess], [0.0, H], _const(0.0), zg)     # faces -r as built
                        f.quads("glass", side[:, :, ::-1] if sign > 0 else side, gold * 0.8)
            # rounded shaft: half an ellipse in plan, facets of gold panels
            seg = 8 if detail else 4
            th = np.linspace(np.pi, 0.0, seg + 1)
            mid, rad = 0.5 * (share[2] + share[3]), 0.5 * (share[3] - share[2])
            pts = np.column_stack([mid + rad * np.cos(th), a + depth_shaft * np.sin(th)])       # (t, depth)
            for i in range(seg):
                o = c + pts[i, 0] * r + pts[i, 1] * n
                d = (pts[i + 1, 0] - pts[i, 0]) * r + (pts[i + 1, 1] - pts[i, 1]) * n
                length = float(np.hypot(*d))
                rr = d / length
                q = _grid(o, rr, np.array([rr[1], -rr[0]]), [0.0, length], z_edges, _const(proud), zg, gap if detail else 0.0)
                col = tint(q.shape[:2], 0.04 if detail else 0.01).copy() * (0.90 + 0.10 * np.sin(th[i] + 0.2))
                for m in mech:
                    col[m] = louvre_c
                if detail:
                    col[rows - 6] = blue
                f.quads("glass", q, col.reshape(-1, 3))
            if detail:
                ring = [c + t * r + d_ * n for t, d_ in pts]
                f.tris("plain", [[[*ring[0], zg + H], [*ring[i], zg + H], [*ring[i + 1], zg + H]] for i in range(1, seg)], dark)
            # blue glass strip beside the shaft (the glazed lift shaft)
            k = 3 if detail else 1
            q = _grid(c, r, n, np.linspace(share[3], share[4], k + 1), np.linspace(0.0, H, floors + 1), _const(a + depth_strip), zg,
                      0.06 if detail else 0.0)
            f.quads("glass", q, shaft_glass[None] * (1.0 + 0.05 * rng.standard_normal((q.shape[0] * q.shape[1], 1))))
            f.quads("plain", _grid(c, r, n, [share[3], share[4]], [0.0, H], _const(a + depth_strip - 0.05), zg), lin((0.03, 0.04, 0.06)))
            o = c + share[4] * r + a * n
            f.quads("glass", _grid(o, n, r, [0.0, depth_strip], [0.0, H], _const(0.0), zg)[:, :, ::-1], shaft_glass * 0.7)
            # dark returns where the flare of the broad faces stands out past the end
            lv = np.linspace(0.0, zc, 13)
            b = half(lv)
            quads = []
            for i in range(len(lv) - 1):
                for side in (-1.0, 1.0):
                    pa, pb = side * b[i], side * bt
                    pc, pd = side * bt, side * b[i + 1]
                    t_lo = sorted([(pa, lv[i]), (pb, lv[i])])
                    t_hi = sorted([(pc, lv[i + 1]), (pd, lv[i + 1])])
                    (tl0, z0), (tr0, _) = t_lo
                    (tl1, z1), (tr1, _) = t_hi
                    corner = [[*(c + tl0 * r + (a - 0.3) * n), zg + z0], [*(c + tr0 * r + (a - 0.3) * n), zg + z0],
                              [*(c + tr1 * r + (a - 0.3) * n), zg + z1], [*(c + tl1 * r + (a - 0.3) * n), zg + z1]]
                    if abs(tr1 - tl1) < 1e-3:                       # the flare ends in a point: a triangle
                        f.tris("glass", [corner[:3]], bronze)
                    else:
                        quads.append(corner)
            f.quads("glass", quads, bronze)

        # ---- ground line, roof, plant, mast
        base = _rect(c, u, w, a, float(half(0.0)))
        f.prism("plain", base, zb, zg, lin(CONCRETE), top=False)
        roof = _rect(c, u, w, a - 0.3, bt - 0.3)
        f.prism("plain", roof, zg + H - 1.2, zg + H - 1.0, lin((0.42, 0.42, 0.42)), top=True)
        f.prism("plain", _rect(c, u, w, a, bt), zg + H - 0.05, zg + H + 0.35, lin((0.16, 0.13, 0.10)), top=False)   # coping
        yaw = float(np.arctan2(u[1], u[0]))
        plant_h = float(cfg.get("plant_height_m", 3.0))
        f.box("plain", c - 0.12 * a * u, (1.45 * a, 1.2 * bt, plant_h), zg + H - 1.0, yaw, lin((0.66, 0.66, 0.64)))
        if detail:
            for k in range(6):
                pos = c + (-0.75 + 0.26 * k) * a * u + (0.35 if k % 2 else -0.35) * bt * w
                f.box("plain", pos, (4.2, 3.0, 2.2), zg + H - 1.0 + plant_h, yaw, lin((0.74, 0.74, 0.72)))
        mast_top = zg + float(cfg.get("antenna_top_m", H + 25.0))
        mc = c + 0.80 * a * u + 0.15 * bt * w
        z0 = zg + H - 1.0
        n_seg = 5 if detail else 3
        zs = np.linspace(z0, mast_top - 2.0, n_seg + 1)
        ws = np.linspace(3.4, 1.0, n_seg + 1)
        red, white = lin((0.80, 0.12, 0.10)), lin((0.93, 0.93, 0.91))
        for k in range(n_seg):
            f.frustum("gloss", mc, ws[k], ws[k + 1], zs[k], zs[k + 1], yaw, red if k % 2 == 0 else white)
            if detail and k:
                f.box("plain", mc, (ws[k] + 1.2, ws[k] + 1.2, 0.25), zs[k], yaw, lin((0.55, 0.55, 0.55)))
        f.box("gloss", mc, (0.3, 0.3, 2.0), mast_top - 2.0, yaw, red)
        f.flush(soup, fid)

    lod0, lod1, _ = soups
    tower(lod0, True)
    tower(lod1, False)
    return True


# ---------------------------------------------------------------------------------------------- facade kit
def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def _facade(f, a0, b0, b1, a1, floors, rng, glass, glass_var=0.05, band_h=0.0, band_depth=0.0, band_colour=None,
            band_material="metal", fins=0.0, fin_depth=0.18, fin_width=0.12, fin_colour=None, fin_material="metal",
            override=None, glass_material="glass"):
    """One planar face of a curtain wall as geometry. Corners a0 (bottom left), b0 (bottom right), b1, a1 as seen
    from outside; the face may lean or be a trapezoid. Per storey: a glass strip, and a band of height 'band_h'
    standing 'band_depth' proud of the glass at the storey's foot (front, upper and lower ledge). 'fins' is the
    spacing of mullion fins running from the bottom edge to the top edge. override: {storey index: colour} for
    storeys that are not glass (plant storeys)."""
    a0, b0, b1, a1 = (np.asarray(v, float) for v in (a0, b0, b1, a1))
    n = _unit(np.cross(b0 - a0, a1 - a0))
    t = np.linspace(0.0, 1.0, floors + 1)
    L = a0[None] + (a1 - a0)[None] * t[:, None]
    R = b0[None] + (b1 - b0)[None] * t[:, None]
    col = np.asarray(glass, float)[None] * (1.0 + glass_var * rng.standard_normal((floors, 1)))
    for k, c_ in (override or {}).items():
        if 0 <= k < floors:
            col[k] = c_
    f.quads(glass_material, np.stack([L[:-1], R[:-1], R[1:], L[1:]], axis=1), col)
    if band_h > 0 and floors > 1:
        frac = band_h / max(np.linalg.norm(a1 - a0) / floors, 1e-6)
        Lt, Rt = L[:-1] + (L[1:] - L[:-1]) * frac, R[:-1] + (R[1:] - R[:-1]) * frac
        d = n[None] * band_depth
        bc = glass if band_colour is None else band_colour
        f.quads(band_material, np.stack([L[:-1] + d, R[:-1] + d, Rt + d, Lt + d], axis=1), bc)
        if band_depth > 0.08:
            f.quads(band_material, np.stack([Lt + d, Rt + d, Rt, Lt], axis=1), np.asarray(bc) * 0.9)
            f.quads(band_material, np.stack([L[:-1], R[:-1], R[:-1] + d, L[:-1] + d], axis=1), np.asarray(bc) * 0.6)
    if fins > 0:
        width = 0.5 * (np.linalg.norm(b0 - a0) + np.linalg.norm(b1 - a1))
        k = max(1, int(round(width / fins)))
        sfr = np.linspace(0.0, 1.0, k + 1)
        P0 = a0[None] + (b0 - a0)[None] * sfr[:, None]
        P1 = a1[None] + (b1 - a1)[None] * sfr[:, None]
        r = _unit(b0 - a0)[None] * (fin_width / 2.0)
        d = n[None] * fin_depth
        fc = glass * 0.5 if fin_colour is None else fin_colour
        f.quads(fin_material, np.stack([P0 - r + d, P0 + r + d, P1 + r + d, P1 - r + d], axis=1), fc)
        f.quads(fin_material, np.stack([P0 - r, P0 - r + d, P1 - r + d, P1 - r], axis=1), np.asarray(fc) * 0.8)
        f.quads(fin_material, np.stack([P0 + r + d, P0 + r, P1 + r, P1 + r + d], axis=1), np.asarray(fc) * 0.8)


def _ring_faces(ring, z0, z1):
    """(a0, b0, b1, a1) of every vertical face of a counter-clockwise ring between two levels."""
    ring = np.asarray(ring, float)
    out = []
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        if np.hypot(*(b - a)) > 0.5:
            out.append(((*a, z0), (*b, z0), (*b, z1), (*a, z1)))
    return out


def _poly_ring(poly):
    return np.asarray(shapely.geometry.polygon.orient(poly).exterior.coords)[:-1]


def _inner_rectangle(poly):
    """The largest rectangle inside a polygon whose sides run with the polygon's own long axis: (centre, u, w,
    half length, half width) and the rest of the polygon."""
    c, u, w, _, _ = _axes(poly)
    xy = _poly_ring(poly) - c
    uu, ww = np.unique(np.round(xy @ u, 1)), np.unique(np.round(xy @ w, 1))
    best, box = 0.0, None
    shrunk = poly.buffer(0.3)
    for i, u0 in enumerate(uu):
        for u1 in uu[i + 1:]:
            for j, w0 in enumerate(ww):
                for w1 in ww[j + 1:]:
                    area = (u1 - u0) * (w1 - w0)
                    if area > best:
                        g = shapely.Polygon([c + u0 * u + w0 * w, c + u1 * u + w0 * w, c + u1 * u + w1 * w, c + u0 * u + w1 * w])
                        if shrunk.contains(g):
                            best, box = area, (u0, u1, w0, w1, g)
    u0, u1, w0, w1, g = box
    rest = [q for q in shapely.get_parts(poly.difference(g.buffer(0.2))) if q.geom_type == "Polygon" and q.area > 30.0]
    return c + 0.5 * (u0 + u1) * u + 0.5 * (w0 + w1) * w, u, w, 0.5 * (u1 - u0), 0.5 * (w1 - w0), rest


def _lattice_mast(f, centre, z0, z1, w0, w1, yaw, segments=5):
    red, white = lin((0.80, 0.12, 0.10)), lin((0.93, 0.93, 0.91))
    zs, ws = np.linspace(z0, z1 - 2.0, segments + 1), np.linspace(w0, w1, segments + 1)
    for k in range(segments):
        f.frustum("gloss", centre, ws[k], ws[k + 1], zs[k], zs[k + 1], yaw, red if k % 2 == 0 else white)
    f.box("gloss", centre, (0.3, 0.3, 2.0), z1 - 2.0, yaw, red)


# ---------------------------------------------------------------------------------------------- 파크원 타워
def _parc1(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """A Parc1 office tower. The mapped outline is split into the main block (its largest inner rectangle) and
    the service wing beside it. Main block: a curtain wall of dark glass strips and pale projecting spandrel
    bands with mullion fins, two plant bands, eight red mega-columns standing outside the glass (two a face, set
    in from the corners; none where the wing stands) tied by a red beam under the roof, a set-back storey and a
    projecting roof plate up to the architectural height. Wing: metal-clad shafts that step down.
    Outline, roof height, top height and floor count are data; the positions of the columns, the stepped heights
    of the wing and the crown were read off photographs; sizes and colours are assumed."""
    p = _layout(rec)
    zg, zb, H = p["zg"], p["zb"], p["h"]
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    c, u, w, a, b, rest = _inner_rectangle(foot)
    floors = max(int(rec["above_ground_floors"] or 1), 1)
    storey = H / floors
    roof, crown = zg + H, max(zg + H + 6.0, zg + float(cfg.get("crown_top_m", H + 12.0)))
    red = lin(cfg.get("frame_colour") or (0.80, 0.13, 0.10))
    glass = lin(cfg.get("glass_colour") or (0.22, 0.30, 0.40))
    spandrel = lin(cfg.get("spandrel_colour") or (0.84, 0.83, 0.80))
    silver = lin(cfg.get("wing_colour") or (0.72, 0.75, 0.78))
    rng = S.rng(rec["building_id"], 12)
    main = _rect(c, u, w, a, b)
    wing_union = shapely.unary_union(rest).buffer(1.0) if rest else shapely.Polygon()
    inset, size, depth = float(cfg.get("column_inset", 0.18)), float(cfg.get("column_size_m", 2.8)), 1.7
    cols = []                                               # (point on the face line, outward normal, along)
    for k in range(4):
        p0, p1 = main[k], main[(k + 1) % 4]
        e = _unit(p1 - p0)
        n = np.array([e[1], -e[0]])
        length = float(np.hypot(*(p1 - p0)))
        pts = [p0 + e * inset * length, p1 - e * inset * length]
        if all(not wing_union.contains(shapely.Point(*(q + n * 1.5))) for q in pts):
            cols.append((pts, n, e))
    yaw = float(np.arctan2(u[1], u[0]))
    steps = cfg.get("wing_steps", (0.97, 0.52, 0.27))

    def wing_boxes():
        out = []
        for g in rest:
            wc, wu, ww_, wa, wb = _axes(g)
            k = len(steps)
            for i, share in enumerate(steps):
                cc = wc + (-wa + (2 * i + 1) * wa / k) * wu
                out.append((_rect(cc, wu, ww_, wa / k, wb), zg + share * H))
        return out

    lod0, lod1, lod2 = soups
    far = Faces()
    far.prism("far", main, zb, roof, glass * 1.6 + 0.10)
    far.prism("far", _rect(c, u, w, a + 1.0, b + 1.0), crown - 2.0, crown - 0.8, lin((0.60, 0.61, 0.62)))
    for ring, top in wing_boxes():
        far.prism("far", ring, zb, top, silver)
    for pts, n, e in cols:
        for q in pts:
            far.box("far", q + n * 0.8, (size, depth, roof - zb), zb, float(np.arctan2(e[1], e[0])), red)
    far.flush(lod2, fid)
    if far_only:
        return True

    for soup, detail in ((lod0, True), (lod1, False)):
        f = Faces()
        lobby = 3
        z_lobby = zg + lobby * storey
        plant = {int(round(sh * floors)) - lobby + d: lin((0.10, 0.10, 0.11)) for sh in cfg.get("plant_floors_at", (0.34, 0.67)) for d in (0, 1)}
        f.prism("plain", main, zb, zg, lin(CONCRETE), top=False)
        for face in _ring_faces(main, zg, z_lobby):          # lobby: clear glass between fins
            _facade(f, *face, lobby, rng, glass * 1.25, fins=3.0 if detail else 0.0, fin_depth=0.3, fin_width=0.25, fin_colour=lin((0.55, 0.56, 0.58)))
        for face in _ring_faces(main, z_lobby, roof):
            _facade(f, *face, floors - lobby, rng, glass, band_h=0.32 * storey, band_depth=0.28 if detail else 0.0, band_colour=spandrel,
                    fins=1.5 if detail else 0.0, fin_depth=0.26, fin_colour=lin((0.50, 0.52, 0.55)), override=plant)
        for pts, n, e in cols:                               # mega-columns and the beam that ties each pair
            ang = float(np.arctan2(e[1], e[0]))
            for q in pts:
                f.box("gloss", q + n * (0.28 + depth / 2), (size, depth, roof - zb), zb, ang, red)
            mid, span = 0.5 * (pts[0] + pts[1]), float(np.hypot(*(pts[1] - pts[0])))
            f.box("gloss", mid + n * (0.28 + depth / 2), (span + size, depth, 0.75 * storey), roof - 0.75 * storey, ang, red)
        # crown: set-back storey, roof plate, plant
        f.prism("glass", _rect(c, u, w, a - 2.5, b - 2.5), roof, crown - 2.0, glass * 0.6, top=False)
        f.prism("plain", main, roof - 0.05, roof + 0.3, lin((0.40, 0.41, 0.42)))
        plate = _rect(c, u, w, a + 1.2, b + 1.2)
        f.prism("metal", plate, crown - 2.0, crown - 0.9, lin((0.78, 0.79, 0.80)), bottom=True)
        f.box("plain", c, (0.9 * a, 0.9 * b, 0.9), crown - 0.9, yaw, lin((0.55, 0.56, 0.57)))
        # service wing: metal panels on stepping shafts
        for ring, top in wing_boxes():
            nfl = max(1, int(round((top - zg) / storey)))
            for face in _ring_faces(ring, zg, top):
                wdt = float(np.hypot(face[1][0] - face[0][0], face[1][1] - face[0][1]))
                if detail:
                    o = np.array(face[0][:2])
                    r_ = _unit(np.array(face[1][:2]) - o)
                    q = _grid(o, r_, np.array([r_[1], -r_[0]]), np.linspace(0.0, wdt, max(1, int(round(wdt / 3.2))) + 1),
                              np.linspace(0.0, top - zg, nfl + 1), _const(0.06), zg, 0.05)
                    f.quads("metal", q, silver[None] * (1.0 + 0.04 * rng.standard_normal((q.shape[0] * q.shape[1], 1))))
                    f.quads("plain", [face], lin((0.16, 0.17, 0.18)))
                else:
                    f.quads("metal", [face], silver)
            f.prism("plain", ring, top - 0.05, top + 0.6, lin((0.45, 0.46, 0.47)))
        f.flush(soup, fid)
    return True


# ---------------------------------------------------------------------------------------------- IFC 타워
def _ifc(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """An IFC tower as a faceted glass crystal: the mapped outline at the ground, the same outline at the top with
    some vertices drawn inwards ('top_shift': [[E, N of the vertex from the centre], [shift E, N]]: the faces
    beside them lean or become trapezoids), an eave that falls by 'eave_drop_m' in the direction 'eave_bearing_deg',
    and roof planes rising from the eave to an apex ('apex_offset_m' from the centre) at the database height.
    'v_face' names one face (by the bearing it looks towards) that is folded into an inverted triangle from
    'apex_share' of the height. Every face is glass in storey strips with floor bands and mullion fins.
    The outline and the height are data; the shifts, drops, apex and fold are read off photographs and approximate."""
    p = _layout(rec)
    zg, zb, H = p["zg"], p["zb"], p["h"]
    foot = _poly_simplify(shapely.Polygon(_local(rec["poly"], origin).exterior))
    ring = _poly_ring(foot)
    cen = np.asarray(foot.centroid.coords[0])
    top = ring.copy()
    moved = set()
    for at, shift in cfg.get("top_shift", []):
        i = int(np.argmin(np.hypot(*(ring - cen - np.asarray(at, float)).T)))
        if i not in moved:
            top[i] = top[i] + np.asarray(shift, float)
            moved.add(i)
    z_from = zg + float(cfg.get("shift_from", 0.0)) * H             # below this height every face is vertical
    floors = max(int(rec["above_ground_floors"] or 1), 1)
    glass = lin(cfg.get("glass_colour") or (0.42, 0.56, 0.72))
    frame = lin(cfg.get("frame_colour") or (0.62, 0.66, 0.70))
    b = np.radians(float(cfg.get("eave_bearing_deg", 0.0)))
    dirv = np.array([np.sin(b), np.cos(b)])
    pr = (top - cen) @ dirv
    sfr = (pr - pr.min()) / max(np.ptp(pr), 1e-6)
    drop = float(cfg.get("eave_drop_m", 0.0))
    apex_rise = float(cfg.get("apex_rise_m", 0.0)) if "apex_offset_m" in cfg else 0.0
    eave = zg + H - apex_rise - drop * sfr                        # per top vertex
    apex = np.array([*(cen + np.asarray(cfg.get("apex_offset_m", (0.0, 0.0)), float)), zg + H])
    rng = S.rng(rec["building_id"], 13)
    m = len(ring)
    vb = np.radians(float(cfg["v_face"]["bearing_deg"])) if cfg.get("v_face") else None
    v_idx = -1
    if vb is not None:
        e = np.roll(ring, -1, axis=0) - ring
        nrm = np.column_stack([e[:, 1], -e[:, 0]]) / np.maximum(np.hypot(*e.T), 1e-6)[:, None]
        v_idx = int(np.argmax(nrm @ np.array([np.sin(vb), np.cos(vb)]) * (np.hypot(*e.T) > 12.0)))

    def build(f, detail, material):
        gl = glass if material != "far" else glass * 0.9
        for i in range(m):
            j = (i + 1) % m
            a0, b0 = np.array([*ring[i], zg]), np.array([*ring[j], zg])
            a1, b1 = np.array([*top[i], eave[i]]), np.array([*top[j], eave[j]])
            if z_from > zg + 1.0:                           # a vertical lower tier, the leaning tier above it
                m0, m1 = np.array([*ring[i], z_from]), np.array([*ring[j], z_from])
                if material == "far":
                    f.quads("far", [[a0, b0, m1, m0]], gl)
                else:
                    _facade(f, a0, b0, m1, m0, max(1, int(round((z_from - zg) / (H / floors)))), rng, gl, band_h=0.9,
                            band_depth=0.07 if detail else 0.0, band_colour=gl * 0.55, band_material="glass",
                            fins=1.5 if detail else 0.0, fin_depth=0.22, fin_width=0.10, fin_colour=frame)
                a0, b0 = m0, m1
            if material == "far":
                f.quads("far", [[a0, b0, b1, a1]], gl)
                continue
            kw = dict(band_h=0.9, band_depth=0.07 if detail else 0.0, band_colour=gl * 0.55, band_material="glass",
                      fins=1.5 if detail else 0.0, fin_depth=0.22, fin_width=0.10, fin_colour=frame)
            if i == v_idx:                                  # the folded face: an inverted triangle between two wings
                share = float(cfg["v_face"].get("apex_share", 0.35))
                pt = 0.5 * (a0 + b0)
                pt[2] = zg + share * H
                inward = float(cfg["v_face"].get("depth_m", 5.0))
                nrm_ = _unit(np.cross(b0 - a0, UP))
                ta, tb = a1 - np.array([*nrm_[:2], 0.0]) * inward, b1 - np.array([*nrm_[:2], 0.0]) * inward
                f.tris("glass", [[a0, b0, pt]], gl * 1.1)
                f.tris("glass", [[a0, pt, a1], [pt, b0, b1]], gl)
                f.tris("glass", [[pt, tb, ta]], gl * 1.25)
                f.tris("glass", [[a1, pt, ta], [pt, b1, tb]], gl * 0.8)
                if detail:                                  # diagrid on the triangle, verticals on the wings
                    for s_ in np.linspace(0.1, 0.9, 9):
                        for q0, q1 in ((ta + (tb - ta) * s_, pt + (tb - pt) * s_), (ta + (tb - ta) * s_, pt + (ta - pt) * (1 - s_))):
                            _strut(f, q0, q1, 0.18, frame)
                    _strut(f, pt, ta, 0.4, frame)
                    _strut(f, pt, tb, 0.4, frame)
                continue
            nfl = max(1, int(round((min(a1[2], b1[2]) - a0[2]) / (H / floors))))
            _facade(f, a0, b0, b1, a1, nfl, rng, gl, **kw)
        base = [np.array([*v, zb]) for v in ring]
        f.quads("plain" if material != "far" else "far", [[base[i], base[(i + 1) % m], [*ring[(i + 1) % m], zg], [*ring[i], zg]] for i in range(m)],
                lin(CONCRETE))
        roof_mat = "far" if material == "far" else "glass"
        if apex_rise > 0:
            f.tris(roof_mat, [[[*top[i], eave[i]], [*top[(i + 1) % m], eave[(i + 1) % m]], apex] for i in range(m)], gl * 1.15)
        else:
            tri = triangulate(shapely.Polygon(top))
            z = np.array([[_plane_z(top, eave, x, y) for x, y in t3] for t3 in tri])
            f.tris(roof_mat, np.dstack([tri, z]), gl * 0.5 if material != "far" else lin((0.45, 0.47, 0.5)))

    lod0, lod1, lod2 = soups
    f = Faces()
    build(f, False, "far")
    f.flush(lod2, fid)
    if far_only:
        return True
    for soup, detail in ((lod0, True), (lod1, False)):
        f = Faces()
        build(f, detail, "glass")
        f.flush(soup, fid)
    return True


def _poly_simplify(poly, tolerance=0.4):
    s = poly.simplify(tolerance, preserve_topology=True)
    return s if s.is_valid and not s.is_empty else poly


def _plane_z(ring, z, x, y):
    """Height at (x, y) of the least-squares plane through the ring's vertices."""
    A = np.column_stack([ring, np.ones(len(ring))])
    coef = np.linalg.lstsq(A, np.asarray(z, float), rcond=None)[0]
    return coef[0] * x + coef[1] * y + coef[2]


def _strut(f, p0, p1, size, colour, material="metal"):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = _unit(p1 - p0)
    ref = UP if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    s = _unit(np.cross(d, ref))
    t = np.cross(d, s)
    h = size / 2.0
    cs = [s * h + t * h, -s * h + t * h, -s * h - t * h, s * h - t * h]
    f.quads(material, [[p0 + cs[i], p0 + cs[(i + 1) % 4], p1 + cs[(i + 1) % 4], p1 + cs[i]] for i in range(4)], colour)



# ---------------------------------------------------------------------------------------------- 국회의사당
def _ring_loft(f, material, lower, upper, colour):
    """Quads between two counter-clockwise rings of the same vertex count (x, y, z each)."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    f.quads(material, np.stack([lower, np.roll(lower, -1, axis=0), np.roll(upper, -1, axis=0), upper], axis=1), colour)


def _circle(c, r, n, z, phase=0.0):
    ang = phase + 2 * np.pi * np.arange(n) / n
    return np.column_stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang), np.full(n, z)])


def _assembly_hall(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """국회의사당 as built volumes (dimensions and parts as sbg.landmarks_yeongdeungpo.assembly): the podium and the
    front stair; the block with window slots between stone piers and spandrels and a bronze portal on the front; 24
    octagonal columns with base and head blocks; the roof slab with an under-side that tapers inwards; a low attic
    and drum; the dome as a spherical cap with meridian ribs. Rib count, pier spacing, the portal, the taper of
    the slab and the attic are read off a photograph (Wikimedia Commons 'Seoul-National.Assembly-01.jpg') or assumed."""
    from .landmarks_yeongdeungpo import _assembly, _part
    _assembly(rec, parts, cfg, ctx, soups, fid, origin, True)
    if far_only:
        return True
    p = _layout(rec)
    zg, zb, H = p["zg"], p["zb"], p["h"]
    dims = cfg.get("dims", {})
    col_part, roof_part = _part(parts, cfg.get("column_part")), _part(parts, cfg.get("roof_part"))
    pod_part, dome_part = _part(parts, cfg.get("podium_part")), _part(parts, cfg.get("dome_part"))
    if col_part is None:
        return False
    c, u, w, col_l, col_s = _axes(_local(col_part["poly"], origin))
    if roof_part is not None:
        _, _, _, slab_l, slab_s = _axes(_local(roof_part["poly"], origin))
    else:
        slab_l, slab_s = col_l + 8.0, col_s + 8.0
    podium = _poly_ring(_poly_simplify(shapely.Polygon(_local((pod_part or rec)["poly"], origin).exterior), 0.5))
    pod_half = _axes(shapely.Polygon(podium))[4] / 2.0
    block_l, block_s = dims.get("block_m", (col_l - 14.0, col_s - 14.0))
    z_pod = zg + float(dims.get("podium_height_m", 5.0))
    z_under = z_pod + float(dims.get("column_height_m", 32.0))
    z_slab = z_under + float(cfg.get("slab_thickness_m", 3.5))
    top = zg + H
    dc = np.asarray(_local(dome_part["poly"], origin).centroid.coords[0]) if dome_part is not None else c
    radius = float(dims.get("dome_diameter_m", 64.0)) / 2.0
    rise = min(float(cfg.get("dome_rise_m", 20.0)), top - z_slab - 1.0)
    z_spring = top - rise
    stone = lin(cfg.get("tint") or (0.90, 0.89, 0.86))
    dome_c = lin(cfg.get("dome_colour") or (0.52, 0.72, 0.66))
    n_long, n_short = dims.get("columns_long_short", (8, 6))
    col_r = float(cfg.get("column_width_m", 2.8)) / 2.0
    yaw = float(np.arctan2(u[1], u[0]))
    front = w
    if cfg.get("front_towards"):
        to = np.asarray(cfg["front_towards"], float) - np.asarray(origin, float) - c
        front = w if to @ w > 0 else -w
    cols = []
    for i in range(n_long):
        s_ = (i / (n_long - 1) - 0.5) * col_l
        cols += [c + s_ * u - 0.5 * col_s * w, c + s_ * u + 0.5 * col_s * w]
    for j in range(1, n_short - 1):
        s_ = (j / (n_short - 1) - 0.5) * col_s
        cols += [c - 0.5 * col_l * u + s_ * w, c + 0.5 * col_l * u + s_ * w]
    rng = S.rng(rec["building_id"], 14)
    block = _rect(c, u, w, block_l / 2.0, block_s / 2.0)
    for soup, detail in ((soups[0], True), (soups[1], False)):
        f = Faces()
        f.prism("plain", podium, zb, z_pod, stone * 0.86, top_colour=stone * 0.74)
        for face in _ring_faces(block, z_pod, z_under):
            _facade(f, *face, 6, rng, lin((0.07, 0.08, 0.10)), glass_var=0.1, band_h=1.5, band_depth=0.4 if detail else 0.0, band_colour=stone,
                    band_material="plain", fins=3.4 if detail else 0.0, fin_depth=0.5, fin_width=1.0, fin_colour=stone * 0.97, fin_material="plain")
        pc = c + front * (block_s / 2.0 + 0.35)                 # bronze portal in the middle of the front
        f.box("gloss", pc, (15.0, 0.7, 0.45 * (z_under - z_pod)), z_pod, yaw, lin((0.30, 0.20, 0.12)))
        f.box("plain", pc, (18.0, 1.0, 1.2), z_pod + 0.45 * (z_under - z_pod), yaw, stone)
        for pt in cols:
            ring = _circle(pt, col_r / np.cos(np.pi / 8), 8, 0.0, yaw + np.pi / 8)[:, :2]
            f.prism("plain", ring, z_pod, z_under, stone, top=False)
            if detail:
                f.box("plain", pt, (2.7 * col_r, 2.7 * col_r, 1.0), z_pod, yaw, stone * 0.92)
                f.box("plain", pt, (2.5 * col_r, 2.5 * col_r, 1.2), z_under - 1.2, yaw, stone * 0.95)
        # roof slab: an under-side tapering inwards, a fascia, a low attic
        inner = np.column_stack([_rect(c, u, w, slab_l / 2.0 - 4.5, slab_s / 2.0 - 4.5), np.full(4, z_under)])
        edge = np.column_stack([_rect(c, u, w, slab_l / 2.0, slab_s / 2.0), np.full(4, z_under + 0.55 * (z_slab - z_under))])
        f.quads("plain", [inner[::-1]], stone * 0.6)
        _ring_loft(f, "plain", inner, edge, stone * 0.8)
        f.prism("plain", edge[:, :2], edge[0, 2], z_slab, stone, top_colour=lin((0.70, 0.70, 0.68)))
        attic = _rect(c, u, w, block_l / 2.0 - 4.0, block_s / 2.0 - 4.0)
        f.prism("plain", attic, z_slab, z_slab + 1.6, stone * 0.95, top_colour=lin((0.66, 0.66, 0.64)))
        # drum and dome
        seg, bands = (48, 12) if detail else (24, 6)
        _ring_loft(f, "plain", _circle(dc, radius + 0.8, seg, z_slab + 1.6), _circle(dc, radius + 0.8, seg, z_spring), stone * 0.93)
        rho = (radius ** 2 + rise ** 2) / (2.0 * rise)
        th = np.linspace(np.arcsin(min(1.0, radius / rho)), 0.02, bands + 1)
        rows = [_circle(dc, rho * np.sin(t), seg, z_spring + rho * np.cos(t) - (rho - rise)) for t in th]
        for lo, hi in zip(rows[:-1], rows[1:]):
            _ring_loft(f, "gloss", lo, hi, dome_c * (1.0 + 0.03 * rng.standard_normal((seg, 1))))
        f.tris("gloss", [[rows[-1][i], rows[-1][(i + 1) % seg], [dc[0], dc[1], top]] for i in range(seg)], dome_c)
        _ring_loft(f, "gloss", _circle(dc, radius + 0.9, seg, z_spring - 0.6), _circle(dc, radius + 0.9, seg, z_spring + 0.5), dome_c * 0.8)
        if detail:                                          # meridian ribs
            n_rib = int(cfg.get("dome_ribs", 32))
            for k in range(n_rib):
                a_ = 2 * np.pi * k / n_rib
                for t0, t1 in zip(th[:-1], th[1:]):
                    q = []
                    for t_, da in ((t0, -1), (t0, 1), (t1, 1), (t1, -1)):
                        r_ = rho * np.sin(t_) + 0.25
                        off = 0.3 * da
                        q.append([dc[0] + r_ * np.cos(a_) - off * np.sin(a_), dc[1] + r_ * np.sin(a_) + off * np.cos(a_),
                                  z_spring + rho * np.cos(t_) - (rho - rise) + 0.2])
                    f.quads("gloss", [q], dome_c * 0.72)
        # the front stair
        width = float(dims.get("stair_width_m", 50.0))
        steps = 10 if detail else 4
        tread = 15.0 / steps
        for s_ in range(steps):
            centre = c + front * (pod_half + (s_ + 0.5) * tread)
            h = (z_pod - zg) * (1.0 - (s_ + 0.5) / steps)
            f.box("plain", centre, (width, tread, zg + h - zb), zb, yaw, stone * (0.84 - 0.008 * s_))
        if detail:                                          # stair cheeks
            for side in (-1.0, 1.0):
                f.box("plain", c + front * (pod_half + 7.5) + side * (width / 2.0 + 1.5) * u, (3.0, 15.0, z_pod - zb + 0.6), zb, yaw, stone * 0.9)
        f.flush(soup, fid)
    return True


# ---------------------------------------------------------------------------------------------- KBS 본관
def _kbs(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """KBS 본관: a broad block ('block_part') under an overhanging roof slab ('roof_part'), ringed by tall square
    stone piers standing free of the wall; between them dark ribbon windows and pale spandrels; a blank stone bay
    with the round sign at one end of the front; a terrace; a set-back roof storey and a red-and-white lattice
    mast. The two outlines and the floor count are data; piers, ribbons, sign bay, terrace and mast are read off
    photographs (Wikimedia Commons 'KBS Main Building in 2018.jpg', 'KBS본관 전경.jpg') with assumed sizes."""
    from .landmarks_yeongdeungpo import _part
    p = _layout(rec)
    zg, zb, H = p["zg"], p["zb"], p["h"]
    bp, rp = _part(parts, cfg.get("block_part")), _part(parts, cfg.get("roof_part"))
    c, u, w, bl, bs = _axes(_local((bp or rec)["poly"], origin))
    sl, ss = (_axes(_local(rp["poly"], origin))[3:5] if rp is not None else (bl + 9.0, bs + 9.0))
    floors = max(int(rec["above_ground_floors"] or 1), 1)
    stone = lin(cfg.get("tint") or (0.88, 0.87, 0.84))
    glass = lin((0.06, 0.06, 0.07))
    slab_t = float(cfg.get("slab_thickness_m", 3.0))
    zt, z_wall, top = zg + float(cfg.get("terrace_height_m", 1.2)), zg + H - slab_t, zg + H
    yaw = float(np.arctan2(u[1], u[0]))
    front = w
    if cfg.get("front_towards"):
        to = np.asarray(cfg["front_towards"], float) - np.asarray(origin, float) - c
        front = w if to @ w > 0 else -w
    block, slab = _rect(c, u, w, bl / 2.0, bs / 2.0), _rect(c, u, w, sl / 2.0, ss / 2.0)
    lod0, lod1, lod2 = soups
    far = Faces()
    far.prism("far", block, zb, z_wall, stone * 0.7)
    far.prism("far", slab, z_wall, top, stone)
    far.flush(lod2, fid)
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 15)
    pier_off = float(cfg.get("pier_offset_m", 2.6))
    for soup, detail in ((lod0, True), (lod1, False)):
        f = Faces()
        f.prism("plain", _rect(c, u, w, sl / 2.0 + 4.0, ss / 2.0 + 4.0), zb, zt, lin((0.62, 0.62, 0.60)), top_colour=lin((0.70, 0.70, 0.68)))
        for face in _ring_faces(block, zt, z_wall):
            _facade(f, *face, floors, rng, glass, glass_var=0.15, band_h=0.45 * (z_wall - zt) / floors, band_depth=0.3 if detail else 0.0,
                    band_colour=stone, band_material="plain", fins=1.7 if detail else 0.0, fin_depth=0.14, fin_width=0.1,
                    fin_colour=lin((0.16, 0.16, 0.17)))
        line = _rect(c, u, w, bl / 2.0 + pier_off, bs / 2.0 + pier_off)
        for k in range(4):                                  # free-standing piers, corners included once
            p0, p1 = line[k], line[(k + 1) % 4]
            n_bay = max(2, int(round(np.hypot(*(p1 - p0)) / float(cfg.get("pier_spacing_m", 9.0)))))
            for i in range(n_bay):
                f.box("plain", p0 + (p1 - p0) * i / n_bay, (1.5, 1.5, z_wall - zt), zt, yaw, stone * 0.98)
        # blank stone bay with the round sign, at the right end of the front as seen from outside
        right = np.array([front[1], -front[0]]) * -1.0
        right = right if abs(right @ u) > 0.5 else u
        half_front = bl / 2.0 if abs(front @ w) > 0.5 else bs / 2.0
        depth_front = bs / 2.0 if abs(front @ w) > 0.5 else bl / 2.0
        bay = 0.2 * 2 * half_front
        bc = c + front * (depth_front + 0.2) + right * (half_front - bay / 2.0)
        f.box("plain", bc, (bay, 0.5, z_wall - zt), zt, float(np.arctan2(right[1], right[0])), stone)
        if detail:
            ring = shapely.Point(0.0, 0.0).buffer(4.2, 16).difference(shapely.Point(0.0, 0.0).buffer(2.6, 16))
            core = shapely.Point(0.0, 0.0).buffer(1.3, 12)
            o = c + right * (half_front - bay / 2.0)
            for g in (ring, core):
                f.tris("gloss", _on_face(g, o, right, front, depth_front + 0.5, zt + 0.55 * (z_wall - zt)), lin((0.10, 0.36, 0.74)))
        # roof slab, set-back storey, mast
        f.prism("plain", slab, z_wall, top, stone, bottom=True, top_colour=lin((0.60, 0.60, 0.58)))
        f.quads("plain", [np.column_stack([slab, np.full(4, z_wall - 0.01)])[::-1]], lin((0.20, 0.19, 0.18)))
        pent = _rect(c, u, w, bl / 2.0 - 16.0, bs / 2.0 - 14.0)
        f.prism("plain", pent, top, top + 4.5, stone * 0.85, top_colour=lin((0.55, 0.55, 0.54)))
        mast_h = float(cfg.get("mast_height_m", 0.0))
        if mast_h > 0:
            _lattice_mast(f, c - front * 0.1 * bs, top + 4.5, top + 4.5 + mast_h, 7.0, 1.2, yaw, 6 if detail else 3)
        f.flush(soup, fid)
    return True


# ---------------------------------------------------------------------------------------------- FKI타워
def _fki(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """FKI타워: the folded wall of sbg.landmarks_yeongdeungpo.fold_tower built from glass and panel faces of the
    district's PBR materials (glass leaning out by 'glass_tilt_deg', a dark photovoltaic panel leaning back by
    'panel_tilt_deg' at every storey), a finned glass lobby, vertical top storeys, roof plant. The mid LOD draws
    the two bands of every storey flat."""
    p = _layout(rec)
    zg, zb, H = p["zg"], p["zb"], p["h"]
    c, u, w, long_l, short_l = _axes(shapely.Polygon(_local(rec["poly"], origin).exterior))
    a, b = long_l / 2.0, short_l / 2.0
    floors = max(int(rec["above_ground_floors"] or 1), 1)
    storey = H / floors
    glass = lin(cfg.get("glass_colour") or (0.34, 0.46, 0.60))
    panel = lin(cfg.get("panel_colour") or (0.05, 0.07, 0.14))
    frame = lin((0.60, 0.63, 0.66))
    roof = zg + H
    base = _rect(c, u, w, a, b)
    lod0, lod1, lod2 = soups
    far = Faces()
    far.prism("far", base, zb, roof, glass * 0.75)
    far.flush(lod2, fid)
    if far_only:
        return True
    rng = S.rng(rec["building_id"], 16)
    lobby_n, crown_n = int(cfg.get("lobby_storeys", 2)), int(cfg.get("crown_storeys", 3))
    z_lo, z_hi = zg + lobby_n * storey, roof - crown_n * storey
    tg, tp = np.tan(np.radians(float(cfg.get("glass_tilt_deg", 15.0)))), np.tan(np.radians(float(cfg.get("panel_tilt_deg", 30.0))))
    hv = storey * tp / (tg + tp)
    out = hv * tg
    wide = _rect(c, u, w, a + out, b + out)
    for soup, detail in ((lod0, True), (lod1, False)):
        f = Faces()
        f.prism("plain", base, zb, zg, lin(CONCRETE), top=False)
        for face in _ring_faces(base, zg, z_lo):
            _facade(f, *face, lobby_n, rng, glass * 1.2, fins=3.0 if detail else 0.0, fin_depth=0.35, fin_width=0.2, fin_colour=frame)
        for face in _ring_faces(base, z_hi, roof):
            _facade(f, *face, crown_n, rng, glass * 1.1, band_h=0.6, band_depth=0.05, band_colour=frame, fins=1.5 if detail else 0.0, fin_colour=frame)
        zs = np.arange(z_lo, z_hi - 0.5 * storey, storey)
        gq, pq, gc = [], [], []
        for z in zs:
            for i in range(4):
                j = (i + 1) % 4
                if detail:
                    gq.append([[*base[i], z], [*base[j], z], [*wide[j], z + hv], [*wide[i], z + hv]])
                    pq.append([[*wide[i], z + hv], [*wide[j], z + hv], [*base[j], z + storey], [*base[i], z + storey]])
                else:
                    gq.append([[*base[i], z], [*base[j], z], [*base[j], z + hv], [*base[i], z + hv]])
                    pq.append([[*base[i], z + hv], [*base[j], z + hv], [*base[j], z + storey], [*base[i], z + storey]])
                gc.append(glass * (1.0 + 0.05 * rng.standard_normal()))
        f.quads("glass", gq, np.array(gc))
        f.quads("gloss", pq, panel)
        if detail:                                          # corner posts closing the folds
            for i in range(4):
                f.box("metal", base[i] + _unit(base[i] - c) * 0.3, (0.9, 0.9, z_hi - z_lo), z_lo, float(np.arctan2(u[1], u[0])), frame * 0.8)
        f.prism("plain", base, roof - 0.05, roof + 0.4, lin((0.40, 0.41, 0.42)), top_colour=lin((0.50, 0.51, 0.52)))
        f.box("plain", c, (1.2 * a, 1.1 * b, 3.0), roof + 0.4, float(np.arctan2(u[1], u[0])), lin((0.62, 0.63, 0.64)))
        f.flush(soup, fid)
    return True



MODELS = {"sixty_three": _sixty_three, "parc1": _parc1, "ifc": _ifc, "assembly_hall": _assembly_hall, "kbs": _kbs, "fki": _fki}
