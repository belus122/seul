"""Traditional Korean timber buildings (목조 건축) on their real footprints.

The OSM footprint of a traditional building is traced from aerial imagery, so it is the ROOF outline (eave line).
Everything else is derived from it, plus the facts of the building's official record when there is one:

  roof form     팔작 paljak (hip-and-gable), 우진각 ujingak (hipped), 맞배 matbae (gable), 육모/팔모 polygonal
  bays          정면 x 측면 칸 (official description), else from the size
  storeys       2층 buildings get two roof tiers (중층), pavilions (누각) one roof over two floors
  wolldae       stepped terrace (월대) under main halls

Dimensions not given by any source (eave overhang, column height, platform height, roof rise, corner lift) come
from config/heritage.json 'timber' and are recorded as estimates in the model metadata.

Plan shapes: a near-rectangle is one wing. T, L, U and courtyard rings are split into rectangles that are allowed
to overlap at the corners, so their roofs intersect in real valleys. Other shapes get a hipped roof built from
the distance to the outline.

Roof surface: a height field over the eave rectangle, z = eave + rise * f(t), t = 0 at the eave .. 1 at the ridge,
f(t) = t^p (concave Korean roof curve), plus the corner lift (앙곡) and plan swing (안허리) that grow towards the
corners: c = (|u|/(L/2) * |v|/(D/2))^2.2, dz = lift * c * (1-t)^2, dxy = reach * c * (1-t)^2 outward.
"""
import numpy as np
import shapely
from shapely.geometry import Polygon, box as sbox
from shapely import affinity

from .config import H
from .mesh import orient, rect_frame, triangulate
from . import terrain

T = H["timber"]
LODS = {0: dict(m=10, segs=12), 1: dict(m=4, segs=6), 2: dict(m=2, segs=0)}
COARSE_COL_M = {0: 1.2, 1: 2.5, 2: 5.0}     # roof column spacing along the straight middle of a long wing, per LOD


def clamp(x, d):
    return float(np.clip(d["k"] * x, d["min_m"], d["max_m"]))


# ----------------------------------------------------------------------------- plan analysis

def mrr_frame(poly):
    """Centre, yaw of the long axis, long length, short length of the minimum rotated rectangle."""
    rect = poly.minimum_rotated_rectangle
    c = np.asarray(rect.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    l0, l1 = np.linalg.norm(e0), np.linalg.norm(e1)
    long_edge = e0 if l0 >= l1 else e1
    yaw = float(np.arctan2(long_edge[1], long_edge[0]))
    centre = c.mean(axis=0)
    return centre, yaw, max(l0, l1), min(l0, l1), rect


def to_local(poly, centre, yaw):
    return affinity.rotate(affinity.translate(poly, -centre[0], -centre[1]), -yaw, origin=(0, 0), use_radians=True)


def _cluster(vals, tol):
    vals = np.sort(np.asarray(vals))
    out = [vals[0]]
    for x in vals[1:]:
        if x - out[-1] > tol:
            out.append(x)
        else:
            out[-1] = (out[-1] + x) / 2
    return np.array(out)


def rect_wings(local, tol=0.7, max_wings=10):
    """Rectilinear decomposition of a local-frame polygon into overlapping maximal rectangles
    [(u0, u1, v0, v1)], or None if the polygon is not rectilinear."""
    rings = [np.asarray(local.exterior.coords)] + [np.asarray(r.coords) for r in local.interiors]
    for ring in rings:
        d = np.diff(ring, axis=0)
        ln = np.linalg.norm(d, axis=1)
        d = d[ln > 0.4]
        ang = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
        if np.any((ang > 9) & (ang < 81)):
            return None
    pts = np.vstack(rings)
    xs, ys = _cluster(pts[:, 0], tol), _cluster(pts[:, 1], tol)
    if len(xs) < 2 or len(ys) < 2:
        return None
    nx, ny = len(xs) - 1, len(ys) - 1
    cx = (xs[:-1] + xs[1:]) / 2
    cy = (ys[:-1] + ys[1:]) / 2
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    inside = shapely.contains_xy(local.buffer(0.05), X.ravel(), Y.ravel()).reshape(nx, ny)
    covered = np.zeros_like(inside)
    wings = []

    def grow(i, j, first):
        i0 = i1 = i
        j0 = j1 = j
        order = ("u", "v") if first == "u" else ("v", "u")
        for ax in order:
            if ax == "u":
                while i0 > 0 and inside[i0 - 1, j0:j1 + 1].all():
                    i0 -= 1
                while i1 < nx - 1 and inside[i1 + 1, j0:j1 + 1].all():
                    i1 += 1
            else:
                while j0 > 0 and inside[i0:i1 + 1, j0 - 1].all():
                    j0 -= 1
                while j1 < ny - 1 and inside[i0:i1 + 1, j1 + 1].all():
                    j1 += 1
        return i0, i1, j0, j1

    while True:
        todo = np.argwhere(inside & ~covered)
        if not len(todo) or len(wings) >= max_wings:
            break
        # start from the cell whose row/column run is longest, so long arms are found first
        i, j = todo[0]
        cand = [grow(i, j, "u"), grow(i, j, "v")]
        area = [(xs[c[1] + 1] - xs[c[0]]) * (ys[c[3] + 1] - ys[c[2]]) for c in cand]
        i0, i1, j0, j1 = cand[int(np.argmax(area))]
        covered[i0:i1 + 1, j0:j1 + 1] = True
        wings.append((xs[i0], xs[i1 + 1], ys[j0], ys[j1 + 1]))
    wings = [w for w in wings if (w[1] - w[0]) >= 2.0 and (w[3] - w[2]) >= 2.0]
    return wings or None


# ----------------------------------------------------------------------------- roof height field

class RoofField:
    """Analytic roof surface of one rectangular wing (local u along L, v along D)."""

    def __init__(self, L, D, form, He, R, lift, reach, p, m):
        self.L, self.D, self.form, self.He, self.R, self.lift, self.reach, self.p, self.m = L, D, form, He, R, lift, reach, p, m
        self.h = D / 2
        self.s = self.h / m
        self.a = max(1, int(round(0.45 * m))) if form == "paljak" else None
        if form == "ujingak" and L / 2 <= self.h:
            self.form = "pyramid_rect"

    def t_of(self, du_idx, dv_idx, centre_side=True):
        """Slope parameter from distances to the end eave (du) and long eave (dv), in grid units."""
        if self.form == "matbae":
            d = dv_idx
        elif self.form == "paljak":
            d = dv_idx if (du_idx >= self.a and centre_side) else min(dv_idx, du_idx)
        else:
            d = min(dv_idx, du_idx)
        return np.clip(d / self.m, 0.0, 1.0)

    def z(self, t, u, v):
        c = (np.abs(u) / (self.L / 2) * np.abs(v) / self.h) ** 2.2
        k = 0.3 if self.form == "matbae" else 1.0
        return self.He + self.R * t ** self.p + self.lift * k * c * (1 - t) ** 2

    def push(self, t, u, v):
        c = (np.abs(u) / (self.L / 2) * np.abs(v) / self.h) ** 2.2
        k = 0.3 if self.form == "matbae" else 1.0
        return self.reach * k * c * (1 - t) ** 2


_SL_CACHE = {}


def slope_length(R, h, p, t):
    """Arc length of z = R t^p over horizontal distance h t, from the eave (t=0) to t (table cached per roof)."""
    key = (round(R, 4), round(h, 4), round(p, 4))
    tab = _SL_CACHE.get(key)
    if tab is None:
        tt = np.linspace(0, 1, 200)
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(h * tt), np.diff(R * tt ** p)))])
        tab = _SL_CACHE[key] = (tt, s)
        if len(_SL_CACHE) > 4096:
            _SL_CACHE.clear()
    return np.interp(t, tab[0], tab[1])


def build_roof(B, frame, F, inner, band_top, th, lods, detail):
    """Roof of one wing: tiles, eave edge, painted underside, ridges, gable walls.

    frame: to_xy(u, v). F: RoofField. inner: (Lin, Din) rectangle of the bracket band (where the underside
    meets the walls). band_top: z of that line. th: eave thickness.
    """
    to_xy, U, V = frame
    L, h, s, m = F.L, F.h, F.s, F.m
    # quadrant grid: rows j = 0 (eave) .. m (ridge); columns from the end eave inward, last column at u = 0
    ncol = int(np.floor((L / 2) / s + 1e-9))
    cols = [(i * s, i) for i in range(ncol + 1)]
    if L / 2 - ncol * s > 1e-6:
        cols.append((L / 2, (L / 2) / s))
    # full resolution over the hip and corner region; the straight middle of a long roof (행각) only needs a
    # column every COARSE_COL_M (the surface varies there only through the smooth corner lift and swing)
    fine, coarse = m + 1, max(1, int(round(COARSE_COL_M[detail] / s)))
    cols = [(du_m, du_ix) for du_m, du_ix in cols if du_ix <= fine or du_ix >= ncol or (du_ix - fine) % coarse == 0]
    split = F.a if F.form == "paljak" and F.a is not None and F.a < (L / 2) / s - 1e-6 else None
    S_total = slope_length(F.R, h, F.p, 1.0)

    gable = []                      # paljak: (u, [(v, z_low, z_high)]) on the split column

    def vert(du_ix, dv_ix, centre_side=True):
        u = L / 2 - du_ix * s
        v = h - dv_ix * s
        t = F.t_of(du_ix, dv_ix, centre_side)
        z = F.z(t, u, v)
        push = F.push(t, u, v)
        return u + push * np.sign(u), v + push * np.sign(v), z, t

    # column list (distance from the end eave in grid units, centre-side flag); the paljak split column is doubled
    col_du, col_c = [], []
    for du_m, du_ix in cols:
        if split is not None and abs(du_ix - split) < 1e-9:
            col_du += [du_ix, du_ix]
            col_c += [False, True]
        else:
            col_du.append(du_ix)
            col_c.append(du_ix > (split if split is not None else -1))
    col_du, col_c = np.array(col_du, float), np.array(col_c)
    nc, nr = len(col_du), m + 1
    DU = np.repeat(col_du[:, None], nr, axis=1)
    DV = np.repeat(np.arange(nr, dtype=float)[None, :], nc, axis=0)
    CEN = np.repeat(col_c[:, None], nr, axis=1)
    if F.form == "matbae":
        Tg = DV / m
    elif F.form == "paljak":
        Tg = np.where((DU >= F.a) & CEN, DV, np.minimum(DV, DU)) / m
    else:
        Tg = np.minimum(DV, DU) / m
    Tg = np.clip(Tg, 0.0, 1.0)
    U0 = L / 2 - DU * s
    V0 = h - DV * s
    Zg = F.z(Tg, U0, V0)
    Pg = F.push(Tg, U0, V0)
    Ug, Vg = U0 + Pg * np.sign(U0), V0 + Pg * np.sign(V0)
    SL = slope_length(F.R, h, F.p, 1.0) - slope_length(F.R, h, F.p, Tg)
    # quads between neighbouring (non-doubled) columns; diagonal (ci, j) - (ci+1, j+1) follows the hip line
    ci, jj = np.meshgrid(np.arange(nc - 1), np.arange(m), indexing="ij")
    ok = np.abs(col_du[1:] - col_du[:-1]) > 1e-9
    ci, jj = ci[ok[ci[:, 0]]].ravel(), jj[ok[ci[:, 0]]].ravel()
    idx = lambda c, j: c * nr + j
    triA = np.column_stack([idx(ci, jj), idx(ci + 1, jj), idx(ci + 1, jj + 1)])
    triB = np.column_stack([idx(ci, jj), idx(ci + 1, jj + 1), idx(ci, jj + 1)])
    tris = np.vstack([triA, triB])
    du_f, dv_f = DU.ravel(), DV.ravel()
    du_mean = du_f[tris].mean(axis=1)
    dv_mean = dv_f[tris].mean(axis=1)
    centre = (du_f[tris].min(axis=1) >= split - 1e-9) if split is not None else np.zeros(len(tris), bool)
    end_face = (F.form != "matbae") & (dv_mean > du_mean + 1e-9) & ~centre
    splits = []
    for d in np.nonzero(~ok)[0]:                     # the doubled split column: gable wall between the copies
        rows = np.nonzero(Zg[d + 1] - Zg[d] > 1e-4)[0]
        if len(rows):
            splits.append((d, rows))
    groups = {False: ([], [], []), True: ([], [], [])}
    for qu in (1, -1):
        for qv in (1, -1):
            xy = to_xy((qu * Ug).ravel(), (qv * Vg).ravel())
            P = np.column_stack([xy, Zg.ravel()])
            for ef in (False, True):
                sel = tris[end_face == ef]
                if not len(sel):
                    continue
                used, inv = np.unique(sel, return_inverse=True)
                uv = np.column_stack([(qv * Vg).ravel()[used] if ef else (qu * Ug).ravel()[used], SL.ravel()[used]])
                gv, guv, gt = groups[ef]
                base = sum(len(x) for x in gv)
                gv.append(P[used])
                guv.append(uv)
                gt.append(inv.reshape(-1, 3) + base)
            for d, rows in splits:
                gable.append((qu * (L / 2 - col_du[d] * s), [(qv * Vg[d, r], Zg[d, r], Zg[d + 1, r]) for r in rows]))
    for ef, (gv, guv, gt) in groups.items():
        if not gt:
            continue
        Pv, UVv, Tt = np.vstack(gv), np.vstack(guv), np.vstack(gt)
        nz = np.cross(Pv[Tt[:, 1]] - Pv[Tt[:, 0]], Pv[Tt[:, 2]] - Pv[Tt[:, 0]])[:, 2]
        Tt[nz < 0] = Tt[nz < 0][:, ::-1]
        B.add("roof_tile", Pv, Tt, UVv, flat=False, lods=lods)

    # eave edge ring (outline) in order around the roof, and the matching inner points on the band line
    Lin, Din = inner
    ring = []
    u_half = np.array([L / 2 - du_m for du_m, _ in cols])
    u_line = np.unique(np.r_[-u_half, u_half])          # same columns as the tile surface, -L/2 .. L/2
    n_v = max(2, int(np.ceil(F.D / s)))
    for u in u_line[:-1]:                      # south long edge v = -h, u from -L/2 to L/2
        ring.append((float(u), -h))
    for k in range(n_v):
        ring.append((L / 2, -h + F.D * k / n_v))
    for u in u_line[::-1][:-1]:
        ring.append((float(u), h))
    for k in range(n_v):
        ring.append((-L / 2, h - F.D * k / n_v))
    top, inn = [], []
    for u, v in ring:
        du = (L / 2 - abs(u)) / s
        dv = (h - abs(v)) / s
        t = float(F.t_of(du, dv))
        z = F.z(t, u, v)
        pu = F.push(t, u, v)
        xy = to_xy(u + pu * np.sign(u), v + pu * np.sign(v))
        top.append([xy[0], xy[1], z])
        iu = float(np.clip(u, -Lin / 2, Lin / 2))
        iv = float(np.clip(v, -Din / 2, Din / 2))
        ixy = to_xy(iu, iv)
        iz = band_top
        if F.form == "matbae" and abs(abs(u) - L / 2) < 1e-6:
            # gable end: the underside stays under the roof, the gable wall closes the end below it
            iz = max(band_top, F.z(float(F.t_of(0, (h - abs(iv)) / s)), iu, iv) - th - 0.12)
        inn.append([ixy[0], ixy[1], iz])
    top = np.array(top)
    inn = np.array(inn)
    bot = top - [0, 0, th]
    n = len(top)
    k = np.arange(n)
    k1 = (k + 1) % n
    # fascia (outward)
    fv = np.vstack([top, bot])
    ft = np.vstack([np.column_stack([k, k + n, k1 + n]), np.column_stack([k, k1 + n, k1])])
    out_dir = np.vstack([top - np.r_[to_xy(0.0, 0.0), 0][None, :]] * 2)
    out_dir[:, 2] = 0
    ft = orient(fv, ft, out_dir[ft[:, 0]])
    B.add("ridge_cap", fv, ft, lods=lods)
    if detail < 2:
        # painted underside from the eave edge to the band line
        dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(bot, axis=0), axis=1))])
        depth = np.linalg.norm(bot - inn, axis=1)
        sv = np.vstack([bot, inn])
        suv = np.vstack([np.column_stack([dist, np.zeros(n)]), np.column_stack([dist, depth])])
        st = orient(sv, np.vstack([np.column_stack([k, k1, k1 + n]), np.column_stack([k, k1 + n, k + n])]), (0, 0, -1))
        B.add("rafters", sv, st, suv, flat=False, lods=lods)

    # ridges
    hr = float(np.clip(0.04 * F.D + 0.2, 0.35, 1.2))
    wr = 0.45 * hr + 0.15
    zr = F.He + F.R
    if F.form == "matbae":
        rl = L
    elif F.form == "paljak":
        rl = L - 2 * (split * s if split is not None else h)
    elif F.form == "pyramid_rect":
        rl = 0.0
    else:
        rl = max(L - F.D, 0.0)
    if rl > 0.2 and detail < 2:
        c = to_xy(0.0, 0.0)
        yaw = np.arctan2(U[1], U[0])
        B.box("ridge", (c[0], c[1], zr - 0.25 * hr), (rl + wr, wr, hr * 1.25), yaw, lods=lods)
        B.box("ridge_cap", (c[0], c[1], zr + hr), (rl + wr + 0.1, wr + 0.12, 0.12), yaw, lods=lods)
        if detail == 0:
            for sgn in (-1, 1):                   # ridge-end ornaments (취두/치미), plain blocks
                e = to_xy(sgn * (rl / 2 + wr * 0.2), 0.0)
                B.box("ridge_cap", (e[0], e[1], zr + hr), (wr * 0.9, wr * 0.9, hr * 0.9), yaw, lods=lods)
    if detail == 0 and F.form != "matbae":
        # hip ridges from each eave corner along the hip line
        top_hip = split if F.form == "paljak" and split is not None else (min(L / 2, h) / s)
        n_h = max(2, int(np.ceil(top_hip)))
        for qu in (1, -1):
            for qv in (1, -1):
                path = []
                for k2 in range(n_h + 1):
                    d = top_hip * k2 / n_h
                    u, v, z, t = vert(d, d, False)
                    xy = to_xy(qu * u, qv * v)
                    path.append([xy[0], xy[1], z])
                B.sweep("ridge", path, [(-0.18, 0), (-0.18, 0.32), (0.18, 0.32), (0.18, 0)], lods=lods)
    # gable walls (합각) of paljak, and gable boards of matbae
    for (u_g, g) in gable:
        if len(g) < 2:
            continue
        vs = np.array([q[0] for q in g])
        zl = np.array([q[1] for q in g])
        zh = np.array([q[2] for q in g])
        xy = to_xy(np.full(len(vs), u_g - np.sign(u_g) * 0.05), vs)
        vtx = np.vstack([np.column_stack([xy, zl]), np.column_stack([xy, zh])])
        nn = len(vs)
        tri = []
        for k2 in range(nn - 1):
            tri += [[k2, k2 + 1, k2 + 1 + nn], [k2, k2 + 1 + nn, k2 + nn]]
        tri = orient(vtx, tri, np.r_[U * np.sign(u_g), 0])
        B.add("brick_grey", vtx, tri, lods=lods)
        if detail == 0:
            B.sweep("wood_dark", np.column_stack([xy, zh + 0.05]), [(-0.12, -0.25), (-0.12, 0.1), (0.12, 0.1), (0.12, -0.25)], lods=lods)
    if F.form == "matbae":
        # gable walls (박공벽) at the end column lines, from the band up to the roof underside
        vs_g = np.linspace(-Din / 2, Din / 2, 2 * m + 1)
        for su in (-1, 1):
            zt = np.array([max(band_top, F.z(float(F.t_of(0, (h - abs(v_)) / s)), su * Lin / 2, v_) - th - 0.12) for v_ in vs_g])
            xy = to_xy(np.full(len(vs_g), su * Lin / 2), vs_g)
            vtx = np.vstack([np.column_stack([xy, np.full(len(vs_g), band_top)]), np.column_stack([xy, zt])])
            nn = len(vs_g)
            tri = [[k2, k2 + 1, k2 + 1 + nn] for k2 in range(nn - 1)] + [[k2, k2 + 1 + nn, k2 + nn] for k2 in range(nn - 1)]
            B.add("plaster", vtx, orient(vtx, tri, np.r_[U * su, 0]), lods=lods)
    if F.form == "matbae" and detail < 2:
        for su in (-1, 1):
            path = []
            for j in range(-m, m + 1):
                v = j * s
                t = float(F.t_of(0, (h - abs(v)) / s))
                z = F.z(t, su * L / 2, v)
                xy = to_xy(su * L / 2, v)
                path.append([xy[0], xy[1], z + 0.05])
            B.sweep("wood_dark", path, [(-0.1, -0.45), (-0.1, 0.12), (0.1, 0.12), (0.1, -0.45)], lods=lods)


# ----------------------------------------------------------------------------- body: platform, columns, walls

def platform(B, ring_xy, z_top, z_bottom, lods, material="granite", top_material="granite"):
    B.prism(material, ring_xy, z_bottom, z_top, lods=lods, top=True, top_material=top_material)


def rect_ring(to_xy, hu, hv):
    return np.array([to_xy(-hu, -hv), to_xy(hu, -hv), to_xy(hu, hv), to_xy(-hu, hv)])


def bay_positions(length, n, centre_weight=1.15):
    w = np.ones(n)
    if n >= 3 and n % 2 == 1:
        w[n // 2] = centre_weight
    w = w / w.sum() * length
    return np.concatenate([[0], np.cumsum(w)]) - length / 2


def walls_and_columns(B, to_xy, Lc, Dc, nu, nv, z0, Hc, spec, front_sign, lod, open_all=False):
    """Columns on the perimeter (and inside for open buildings), door / wall panels between perimeter columns."""
    us = bay_positions(Lc, nu)
    vs = bay_positions(Dc, nv)
    d = float(np.clip(0.065 * Hc + 0.12, 0.28, 0.75)) * (1.1 if spec.get("dapo") else 1.0)
    segs = LODS[lod]["segs"]
    open_bldg = open_all or spec.get("pavilion")
    pts = []
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            perim = i in (0, nu) or j in (0, nv)
            if perim or open_bldg:
                pts.append((u, v))
    if segs:
        for u, v in pts:
            x, y = to_xy(u, v)
            B.cylinder("wood", x, y, z0, z0 + Hc, d / 2, d / 2 * 0.92, segs=segs, lods=(lod,), cap=False,
                       bulge=0.06 if lod == 0 else 0.0)
            if lod == 0:
                B.box("granite", (x, y, z0 - 0.05), (d * 1.6, d * 1.6, 0.27), np.arctan2(*(to_xy(1, 0) - to_xy(0, 0))[::-1]), lods=(0,))
    if open_bldg:
        return
    # panels: front side (v = front_sign * Dc/2) doors, back doors for halls, sides walls
    gate = spec.get("gate")
    passage = set()
    if gate:
        mid = nu // 2
        passage = {mid} if nu < 5 else {mid - 1, mid, mid + 1}
    for side in ("front", "back", "left", "right"):
        if side in ("front", "back"):
            vv = (Dc / 2) * (front_sign if side == "front" else -front_sign)
            seq = [(us[i], vv, us[i + 1], vv) for i in range(nu)]
            outward = np.sign(vv)
            mat = "door" if side == "front" or spec.get("role") == "hall" else "wall_panel"
            if gate:
                mat = "gate_door" if False else "wall_panel"
        else:
            uu = (Lc / 2) * (1 if side == "right" else -1)
            seq = [(uu, vs[j], uu, vs[j + 1]) for j in range(nv)]
            outward = np.sign(uu)
            mat = "wall_panel"
        if lod == 0:
            for k, (u0, v0, u1, v1) in enumerate(seq):
                if side in ("front", "back") and k in passage:
                    continue
                p0, p1 = to_xy(u0, v0), to_xy(u1, v1)
                quad = [[*p0, z0], [*p1, z0], [*p1, z0 + Hc], [*p0, z0 + Hc]]
                _panel(B, mat, quad, outward, side, (lod,))
        else:
            if gate and side in ("front", "back"):
                continue
            u0, v0, _, _ = seq[0]
            _, _, u1, v1 = seq[-1]
            p0, p1 = to_xy(u0, v0), to_xy(u1, v1)
            quad = [[*p0, z0], [*p1, z0], [*p1, z0 + Hc], [*p0, z0 + Hc]]
            _panel(B, mat, quad, outward, side, (lod,), repeat=len(seq))


def _panel(B, mat, quad, outward, side, lods, repeat=1):
    q = np.array(quad, float)
    uv = np.array([[0, 1], [repeat, 1], [repeat, 0], [0, 0]], float)
    t = np.array([[0, 1, 2], [0, 2, 3]])
    nrm = np.cross(q[1] - q[0], q[2] - q[0])
    cen = q.mean(axis=0)
    # outward test against the panel's own side: front/back use v sign, sides use u sign (already folded in quad order)
    # make the panel face away from the building centre line by checking against the quad normal later
    B.add(mat, q, t, uv, flat=True, lods=lods)
    B.add(mat, q, t[:, ::-1], uv, flat=True, lods=lods)        # double sided: thin infill seen from both sides


def band(B, to_xy, Lb, Db, z0, hb, lods, material="dancheong"):
    """Bracket band (창방·평방·공포) around the column line, painted, u along the band in metres / 2.4."""
    ring = rect_ring(to_xy, Lb / 2, Db / 2)
    for k in range(4):
        p0, p1 = ring[k], ring[(k + 1) % 4]
        ln = float(np.linalg.norm(p1 - p0))
        q = [[*p0, z0], [*p1, z0], [*p1, z0 + hb], [*p0, z0 + hb]]
        uv = [[0, 1], [ln / 2.4, 1], [ln / 2.4, 0], [0, 0]]
        B.add(material, q, [[0, 1, 2], [0, 2, 3]], uv, flat=True, lods=lods)


def stairs(B, to_xy, u_c, v_edge, outward, width, z_low, z_high, lods):
    """Straight flight of steps (0.18 m rise, 0.32 m tread) leaving the platform edge v_edge outward."""
    rise = z_high - z_low
    n = max(1, int(np.ceil(rise / 0.18)))
    yaw = np.arctan2(*(to_xy(1, 0) - to_xy(0, 0))[::-1])
    for k in range(n):
        depth = (n - k) * 0.32
        vc = v_edge + outward * depth / 2
        c = to_xy(u_c, vc)
        B.box("granite", (c[0], c[1], z_low - 0.3), (width, depth, 0.3 + rise * (k + 1) / n), yaw, lods=lods)


# ----------------------------------------------------------------------------- one rectangular wing

def wing(B, centre, yaw, L, D, spec, ground, detail_lods=(0, 1, 2), main=True):
    """Build one rectangular wing whose eave outline is L x D (L along yaw). Returns a metadata dict."""
    to_xy, U, V = rect_frame(centre, yaw)
    form = spec["roof"]
    o = clamp(D, T["eave_overhang"])
    o = min(o, 0.22 * D)
    o_end = o if form != "matbae" else 0.6 * o
    Lc, Dc = max(L - 2 * o_end, 1.2), max(D - 2 * o, 1.2)
    bays = spec.get("bays") if main else None
    if bays:
        nu, nv = bays if (bays[0] >= bays[1]) == (Lc >= Dc) else bays[::-1]
    else:
        nu = max(1, int(round(Lc / 3.4)))
        nv = max(1, int(round(Dc / 3.0)))
    Hc = clamp(Dc, T["column_height"])
    hp_band = T["bracket_band"]["dapo_m" if spec.get("dapo") else "simple_m"]
    hp_band = min(hp_band, 0.3 * Hc)
    pr = 0.35 if spec.get("dapo") else 0.12
    # which long side faces front (default: the one facing south, or spec['front'] vector)
    front = np.asarray(spec.get("front", (0.0, -1.0)), float)
    front_sign = 1.0 if float(np.dot(V, front)) > 0 else -1.0

    # ground and platform
    gmin, gp25, gmed, gmax = ground
    hp = clamp(D, T["platform_height"])
    nw = int(spec.get("wolldae", 0)) if main else 0
    step = T["wolldae"]["step_m"]
    if spec.get("gate_base"):
        base_h = float(spec.get("gate_base_h", T["gate_stone_base"]["height_m"]))
        base_top = gmed + base_h
    else:
        base_top = max(gmed + hp + nw * step, gmax + 0.15)
    z_foot = gmin - 0.8
    meta = dict(eave_overhang_m=round(o, 2), column_height_m=round(Hc, 2), bays=[int(nu), int(nv)],
                platform_top_m=round(base_top, 2), roof=form)

    for lod in detail_lods:
        lods = (lod,)
        # --- terraces (월대)
        if nw:
            for k in range(1, nw + 1):
                grow_side = 2.0 + 2.5 * (nw - k + 1)
                grow_front = T["wolldae"]["margin_m"] * (nw - k + 1) + 2.0
                hu = Lc / 2 + grow_side
                v_back = -front_sign * (Dc / 2 + grow_side)
                v_front = front_sign * (Dc / 2 + grow_front)
                c_v = (v_back + v_front) / 2
                hv = abs(v_front - v_back) / 2
                ring = np.array([to_xy(-hu, c_v - hv), to_xy(hu, c_v - hv), to_xy(hu, c_v + hv), to_xy(-hu, c_v + hv)])
                ztop = gmed + step * k
                platform(B, ring, ztop, z_foot, lods, "granite", "flagstone")
                if lod == 0:
                    stairs(B, to_xy, 0.0, v_front, front_sign, min(6.0, Lc / 3), ztop - step, ztop, lods)
        # --- platform (기단) or city-gate stone base (석축)
        ep = min(0.6 * o, 1.2)
        if spec.get("gate_base"):
            gate_base(B, to_xy, L, D, Lc, gmin, gmed, base_top, lod)
        else:
            ring = rect_ring(to_xy, Lc / 2 + ep, Dc / 2 + ep)
            platform(B, ring, base_top, z_foot, lods)
            if lod == 0 and base_top - (gmed + nw * step) > 0.2:
                z_low = gmed + nw * step
                stairs(B, to_xy, 0.0, front_sign * (Dc / 2 + ep), front_sign, min(3.0, Lc / max(nu, 1) * 0.8), z_low, base_top, lods)

        # --- storeys
        z0 = base_top
        roofs = int(spec.get("roofs", 1))
        floors = int(spec.get("floors", 1))
        pav = bool(spec.get("pavilion"))
        if pav and spec.get("stone_pillars"):
            # lower floor of a pavilion (누각): square stone pillars, then a timber deck
            H_low = float(np.clip(0.2 * D, 3.0, 5.0))
            us, vs = bay_positions(Lc, nu), bay_positions(Dc, nv)
            if lod < 2:
                for u in us:
                    for v in vs:
                        x, y = to_xy(u, v)
                        B.box("granite", (x, y, z0), (0.85, 0.85, H_low), yaw, lods=lods)
            deck = rect_ring(to_xy, Lc / 2 + 0.6, Dc / 2 + 0.6)
            B.prism("wood_dark", deck, z0 + H_low, z0 + H_low + 0.45, lods=lods)
            if lod == 0:
                rail = rect_ring(to_xy, Lc / 2 + 0.5, Dc / 2 + 0.5)
                B.sweep("wood", np.column_stack([np.vstack([rail, rail[:1]]), np.full(5, z0 + H_low + 1.25)]),
                        [(-0.06, 0), (-0.06, 0.12), (0.06, 0.12), (0.06, 0)], lods=lods)
            z0 = z0 + H_low + 0.45
            meta["lower_floor_m"] = round(H_low, 2)
        if roofs == 2:
            # lower storey + skirt roof (하층 지붕), upper storey + main roof
            walls_and_columns(B, to_xy, Lc, Dc, nu, nv, z0, Hc, spec, front_sign, lod)
            zb = z0 + Hc
            if lod < 2:
                band(B, to_xy, Lc + 2 * pr, Dc + 2 * pr, zb, hp_band, lods)
            band_top = zb + hp_band
            if nu >= 3 and nv >= 3:
                Lu, Du = Lc - 2 * Lc / nu, Dc - 2 * Dc / nv
            else:
                Lu, Du = Lc - 0.25 * Dc, Dc * 0.76
            z_up = skirt(B, to_xy, L, D, Lu + 0.6, Du + 0.6, band_top, Lc + 2 * pr, Dc + 2 * pr, lod, spec) - 0.35
            Hc2 = max(T["upper_storey_ratio"] * Hc, 1.8)
            walls_and_columns(B, to_xy, Lu, Du, max(1, nu - 2 if nu >= 3 else nu), max(1, nv - 2 if nv >= 3 else nv),
                              z_up, Hc2, dict(spec, gate=False), front_sign, lod)
            zb2 = z_up + Hc2
            if lod < 2:
                band(B, to_xy, Lu + 2 * pr, Du + 2 * pr, zb2, hp_band, lods)
            o2 = min(0.9 * o, (L - Lu) / 2 * 0.8)
            main_roof(B, (to_xy, U, V), Lu + 2 * o2 + (0 if form != "matbae" else 0), Du + 2 * o2, form, zb2 + hp_band,
                      (Lu + 2 * pr, Du + 2 * pr), lod)
            meta["upper_storey"] = dict(columns=[round(Lu, 2), round(Du, 2)], column_height_m=round(Hc2, 2))
        else:
            Hc_eff = Hc * (0.85 if pav and spec.get("stone_pillars") else 1.0)
            walls_and_columns(B, to_xy, Lc, Dc, nu, nv, z0, Hc_eff, spec, front_sign, lod, open_all=pav)
            zb = z0 + Hc_eff
            if lod < 2:
                band(B, to_xy, Lc + 2 * pr, Dc + 2 * pr, zb, hp_band, lods)
            main_roof(B, (to_xy, U, V), L, D, form, zb + hp_band, (Lc + 2 * pr, Dc + 2 * pr), lod)
            if floors >= 2 and not pav:
                meta["floors_note"] = "2 floors under one roof"
    return meta


def main_roof(B, frame, L, D, form, band_top, inner, lod):
    m = LODS[lod]["m"]
    h = D / 2
    R = T["roof_rise_ratio"] * h
    p = T["roof_profile_power"]
    # eave height so that the roof surface passes ~0.7 m above the band at the column line
    o = (D - inner[1]) / 2
    t_c = np.clip(o / h, 0, 0.6)
    He = band_top + 0.7 - R * t_c ** p
    lift = clamp(D, T["corner_lift_m"])
    reach = clamp(D, T["corner_reach_m"])
    if form in ("pyramid", "pyramid_rect"):
        form = "ujingak"
    F = RoofField(L - 2 * reach * 0.5, D - 2 * reach * 0.5, form, He, R, lift, reach, p, m)
    th = float(np.clip(0.25 + 0.012 * D, 0.28, 0.6))
    build_roof(B, frame, F, inner, band_top, th, (lod,), lod)


def skirt(B, to_xy, L, D, Lin, Din, band_top, Lband, Dband, lod, spec):
    """Lower roof tier of a two-storey building: a sloping ring from the outer eave up to the upper storey."""
    m = max(2, LODS[lod]["m"] // 2)
    hu_o, hv_o = L / 2, D / 2
    hu_i, hv_i = Lin / 2, Din / 2
    run = min(hu_o - hu_i, hv_o - hv_i)
    R = 0.55 * run
    p = T["roof_profile_power"]
    o = (D - Dband) / 2
    t_c = np.clip(o / max(run, 1e-6), 0, 0.8)
    He = band_top + 0.6 - R * t_c ** p
    lift = clamp(D, T["corner_lift_m"]) * 0.8
    sides = [((-hu_o, -hv_o), (hu_o, -hv_o), (-hu_i, -hv_i), (hu_i, -hv_i)),
             ((hu_o, -hv_o), (hu_o, hv_o), (hu_i, -hv_i), (hu_i, hv_i)),
             ((hu_o, hv_o), (-hu_o, hv_o), (hu_i, hv_i), (-hu_i, hv_i)),
             ((-hu_o, hv_o), (-hu_o, -hv_o), (-hu_i, hv_i), (-hu_i, -hv_i))]
    nseg = max(2, m * 2)
    for (a0, a1, b0, b1) in sides:
        vtx, uv, tri = [], [], []
        for i in range(nseg + 1):
            f = i / nseg
            po = np.array(a0) * (1 - f) + np.array(a1) * f
            pi = np.array(b0) * (1 - f) + np.array(b1) * f
            c = (abs(po[0]) / hu_o * abs(po[1]) / hv_o) ** 2.2
            for j in range(m + 1):
                t = j / m
                p_ = po * (1 - t) + pi * t
                z = He + R * t ** p + lift * c * (1 - t) ** 2
                xy = to_xy(p_[0], p_[1])
                vtx.append([xy[0], xy[1], z])
                uv.append([f * np.linalg.norm(np.array(a1) - np.array(a0)), (1 - t) * run * 1.15])
        for i in range(nseg):
            for j in range(m):
                a = i * (m + 1) + j
                b = a + m + 1
                tri += [[a, b, b + 1], [a, b + 1, a + 1]]
        P, Tt = np.array(vtx), np.array(tri)
        nz = np.cross(P[Tt[:, 1]] - P[Tt[:, 0]], P[Tt[:, 2]] - P[Tt[:, 0]])[:, 2]
        Tt[nz < 0] = Tt[nz < 0][:, ::-1]
        B.add("roof_tile", P, Tt, uv, flat=False, lods=(lod,))
        if lod < 2:
            # underside: eave edge row down to the band
            row = P[[i * (m + 1) for i in range(nseg + 1)]] - [0, 0, 0.3]
            inner_pts = []
            for i in range(nseg + 1):
                f = i / nseg
                po = np.array(a0) * (1 - f) + np.array(a1) * f
                ip = np.clip(po, [-Lband / 2, -Dband / 2], [Lband / 2, Dband / 2])
                xy = to_xy(ip[0], ip[1])
                inner_pts.append([xy[0], xy[1], band_top])
            inner_pts = np.array(inner_pts)
            sv = np.vstack([row, inner_pts])
            k = np.arange(nseg)
            st = np.vstack([np.column_stack([k, k + 1, k + 1 + nseg + 1]), np.column_stack([k, k + nseg + 2, k + nseg + 1])])
            dist = np.linspace(0, np.linalg.norm(np.array(a1) - np.array(a0)), nseg + 1)
            suv = np.vstack([np.column_stack([dist, np.zeros(nseg + 1)]), np.column_stack([dist, np.full(nseg + 1, run)])])
            B.add("rafters", sv, orient(sv, st, (0, 0, -1)), suv, flat=False, lods=(lod,))
    return He + R


def gate_base(B, to_xy, L, D, Lc, gmin, gmed, top, lod):
    """City-gate stone base (석축) with a round-arched passage (홍예) through its depth."""
    hu = L / 2 + 0.5
    hv = D / 2 * 1.05
    H_ = top - gmed
    w = float(min(0.2 * L, 5.6))
    ah = 0.72 * H_
    zb = gmin - 0.8
    # profile in (u, z) with an arch hole, extruded along v
    # the opening runs down through the foot of the base, so the profile is one U-shaped ring (no hole)
    arch = [(-w / 2, zb - 1.0)] + [(w / 2 * np.cos(a), gmed + ah - w / 2 + w / 2 * np.sin(a))
                                    for a in np.linspace(np.pi, 0, 13)] + [(w / 2, zb - 1.0)]
    outer = [(-hu, zb), (hu, zb), (hu, top), (-hu, top)]
    prof = Polygon(outer).difference(Polygon(arch).buffer(0))
    lods = (lod,)
    for poly in getattr(prof, "geoms", [prof]):
        ext = np.asarray(poly.exterior.coords)[:-1]
        tri = triangulate(ext)
        _, U_, V_ = rect_frame((0, 0), np.arctan2(*(to_xy(1, 0) - to_xy(0, 0))[::-1]))
        for vv in (-hv, hv):
            xy = to_xy(ext[:, 0], np.full(len(ext), vv))
            vtx = np.column_stack([xy, ext[:, 1]])
            B.add("ashlar", vtx, orient(vtx, tri, np.r_[V_ * np.sign(vv), 0]), lods=lods)
        n = len(ext)
        a_ = to_xy(ext[:, 0], np.full(n, -hv))
        b_ = to_xy(ext[:, 0], np.full(n, hv))
        vtx = np.vstack([np.column_stack([a_, ext[:, 1]]), np.column_stack([b_, ext[:, 1]])])
        k = np.arange(n)
        k1 = (k + 1) % n
        sides = np.vstack([np.column_stack([k, k1, k1 + n]), np.column_stack([k, k1 + n, k + n])])
        mid = (ext + np.roll(ext, -1, 0)) / 2           # outward = away from the profile interior (2-D normal of the edge)
        e = np.roll(ext, -1, 0) - ext
        nrm2 = np.column_stack([e[:, 1], -e[:, 0]])
        if Polygon(ext).exterior.is_ccw is False:
            nrm2 = -nrm2
        d3 = np.array([np.r_[U_ * nn_[0], nn_[1]] for nn_ in nrm2])
        B.add("ashlar", vtx, orient(vtx, sides, np.vstack([d3, d3])[sides[:, 0]]), lods=lods)
    if lod < 2:
        # parapet (여장) on the two long edges of the base top
        yaw = np.arctan2(*(to_xy(1, 0) - to_xy(0, 0))[::-1])
        for sv in (-1, 1):
            c = to_xy(0, sv * (hv - 0.35))
            B.box("ashlar", (c[0], c[1], top), (2 * hu, 0.7, 0.95), yaw, lods=lods)


# ----------------------------------------------------------------------------- polygonal pavilions, generic roofs

def polygonal(B, poly, spec, ground, n_sides, detail_lods=(0, 1, 2)):
    """Hexagonal / octagonal pavilion (정자, 황궁우): regular n-gon fitted to the footprint."""
    c = np.array(poly.centroid.coords[0])
    A = poly.area
    Re = np.sqrt(2 * A / (n_sides * np.sin(2 * np.pi / n_sides)))
    rect = poly.minimum_rotated_rectangle
    cc = np.asarray(rect.exterior.coords)
    rot = float(np.arctan2(cc[1][1] - cc[0][1], cc[1][0] - cc[0][0]))
    ang = rot + np.pi / n_sides + np.arange(n_sides) * 2 * np.pi / n_sides
    unit = np.column_stack([np.cos(ang), np.sin(ang)])
    gmin, gp25, gmed, gmax = ground
    apo = Re * np.cos(np.pi / n_sides)
    o = min(clamp(2 * apo, T["eave_overhang"]), 0.3 * apo)
    Rc = (apo - o) / np.cos(np.pi / n_sides)
    floors = int(spec.get("floors", 1))
    Hc = clamp(2 * apo, T["column_height"]) * (1.0 + 0.65 * (floors - 1))
    hp = clamp(2 * apo, T["platform_height"])
    base_top = max(gmed + hp, gmax + 0.15)
    meta = dict(sides=n_sides, eave_radius_m=round(Re, 2), column_height_m=round(Hc, 2), platform_top_m=round(base_top, 2))
    for lod in detail_lods:
        lods = (lod,)
        B.prism("granite", c + unit * (Rc + 0.6), gmin - 0.8, base_top, lods=lods)
        segs = LODS[lod]["segs"]
        if segs:
            for p in c + unit * Rc:
                B.cylinder("wood", p[0], p[1], base_top, base_top + Hc, 0.17, 0.16, segs=segs, lods=lods, cap=False)
        if floors >= 2 and spec.get("closed_upper", n_sides == 8):
            ring = c + unit * Rc * 0.98
            B.prism("wall_panel", ring, base_top, base_top + Hc, lods=lods, top=False)
        zb = base_top + Hc
        hb = 0.5 if lod < 2 else 0.0
        if lod < 2:
            ringb = c + unit * (Rc + 0.15)
            for k in range(n_sides):
                p0, p1 = ringb[k], ringb[(k + 1) % n_sides]
                ln = float(np.linalg.norm(p1 - p0))
                B.add("dancheong", [[*p0, zb], [*p1, zb], [*p1, zb + hb], [*p0, zb + hb]], [[0, 1, 2], [0, 2, 3]],
                      [[0, 1], [ln / 2.4, 1], [ln / 2.4, 0], [0, 0]], lods=lods)
        band_top = zb + hb
        m = LODS[lod]["m"]
        R = 0.9 * apo
        p = T["roof_profile_power"]
        He = band_top + 0.6 - R * (o / apo) ** p
        lift = clamp(2 * apo, T["corner_lift_m"])
        q = 4 if lod == 0 else 2                       # sub-segments per edge
        rim = []
        for k in range(n_sides):
            for s_ in range(q):
                f = s_ / q
                rim.append((k, f, unit[k] * (1 - f) + unit[(k + 1) % n_sides] * f))
        vtx, uvs, tris = [], [], []
        S_total = slope_length(R, apo, p, 1.0)
        for face in range(n_sides):
            vtx, uvs, tris = [], [], []
            idx = {}
            for j in range(m + 1):
                t = j / m
                for s_ in range(q + 1):
                    f = s_ / q
                    d = unit[face] * (1 - f) + unit[(face + 1) % n_sides] * f
                    corner = (abs(f - 0.5) * 2) ** 3
                    rr = Re * (1 - t) * (1 + 0.04 * corner * (1 - t) ** 2)
                    xy = c + d * rr
                    z = He + R * t ** p + lift * corner * (1 - t) ** 2
                    idx[(j, s_)] = len(vtx)
                    vtx.append([xy[0], xy[1], z])
                    uvs.append([f * 2 * Re * np.sin(np.pi / n_sides) * (1 - t), S_total - slope_length(R, apo, p, t)])
            for j in range(m):
                for s_ in range(q):
                    a, b, cc_, dd = idx[(j, s_)], idx[(j, s_ + 1)], idx[(j + 1, s_ + 1)], idx[(j + 1, s_)]
                    tris += [[a, b, cc_], [a, cc_, dd]]
            P, Tt = np.array(vtx), np.array(tris)
            nz = np.cross(P[Tt[:, 1]] - P[Tt[:, 0]], P[Tt[:, 2]] - P[Tt[:, 0]])[:, 2]
            Tt[nz < 0] = Tt[nz < 0][:, ::-1]
            B.add("roof_tile", P, Tt, uvs, flat=False, lods=lods)
        if lod < 2:
            # eave edge + underside
            top = np.array([[*(c + d * Re * (1 + 0.04 * (abs(f - 0.5) * 2) ** 3)),
                             He + lift * (abs(f - 0.5) * 2) ** 3] for (k, f, d) in rim])
            bot = top - [0, 0, 0.32]
            inner = np.array([[*(c + d * (Rc + 0.15)), band_top] for (k, f, d) in rim])
            n = len(top)
            k_ = np.arange(n)
            k1 = (k_ + 1) % n
            B.add("ridge_cap", np.vstack([top, bot]), np.vstack([np.column_stack([k_, k_ + n, k1 + n]), np.column_stack([k_, k1 + n, k1])]), lods=lods)
            dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(bot, axis=0), axis=1))])
            sv_ = np.vstack([bot, inner])
            B.add("rafters", sv_, orient(sv_, np.vstack([np.column_stack([k_, k1, k1 + n]), np.column_stack([k_, k1 + n, k_ + n])]), (0, 0, -1)),
                  np.vstack([np.column_stack([dist, np.zeros(n)]), np.column_stack([dist, np.full(n, o)])]), flat=False, lods=lods)
            # finial (절병통) and hip ridges
            B.cylinder("ridge_cap", c[0], c[1], He + R - 0.1, He + R + 0.9, 0.32, 0.18, segs=8, lods=lods)
            if lod == 0:
                for k in range(n_sides):
                    path = []
                    for j in range(m + 1):
                        t = j / m
                        xy = c + unit[k] * Re * (1 - t) * (1 + 0.04 * (1 - t) ** 2)
                        path.append([xy[0], xy[1], He + R * t ** p + lift * (1 - t) ** 2])
                    B.sweep("ridge", path, [(-0.14, 0), (-0.14, 0.25), (0.14, 0.25), (0.14, 0)], lods=lods)
    meta["roof"] = "hexagonal" if n_sides == 6 else "octagonal"
    return meta


def distance_roof(B, poly, spec, ground, detail_lods=(0, 1, 2)):
    """Any other footprint: walls on the outline inset by the overhang, hipped roof from the distance to the
    eave outline (equal slope everywhere, ridges where the distance is largest)."""
    from scipy.spatial import Delaunay
    gmin, gp25, gmed, gmax = ground
    D_eq = 2 * poly.area / max(poly.length, 1e-6) * 2
    o = min(clamp(D_eq, T["eave_overhang"]), 0.2 * D_eq)
    walls = poly.buffer(-o, join_style="mitre")
    if walls.is_empty:
        walls = poly.buffer(-0.3 * D_eq / 2, join_style="mitre")
    if walls.geom_type != "Polygon":
        walls = max(getattr(walls, "geoms", [walls]), key=lambda g: g.area)
    Hc = clamp(D_eq, T["column_height"])
    hp = clamp(D_eq, T["platform_height"])
    base_top = max(gmed + hp, gmax + 0.15)
    meta = dict(eave_overhang_m=round(o, 2), column_height_m=round(Hc, 2), platform_top_m=round(base_top, 2),
                roof="hipped (distance field)")
    for lod in detail_lods:
        lods = (lod,)
        ring = np.asarray(walls.exterior.coords)[:-1]
        B.prism("granite", np.asarray(walls.buffer(min(0.6 * o, 1.0), join_style="mitre").exterior.coords)[:-1],
                gmin - 0.8, base_top, lods=lods)
        B.prism("wall_panel" if lod else "plaster", ring, base_top, base_top + Hc, lods=lods, top=False)
        segs = LODS[lod]["segs"]
        if segs:
            per = shapely.LineString(np.vstack([ring, ring[:1]]))
            n_c = max(4, int(per.length / 3.2))
            for k in range(n_c):
                p = per.interpolate(k / n_c, normalized=True)
                B.cylinder("wood", p.x, p.y, base_top, base_top + Hc, 0.18, 0.17, segs=segs, lods=lods, cap=False)
        zb = base_top + Hc
        if lod < 2:
            band_ring = np.asarray(walls.buffer(0.15, join_style="mitre").exterior.coords)
            for k in range(len(band_ring) - 1):
                p0, p1 = band_ring[k], band_ring[k + 1]
                ln = float(np.linalg.norm(p1 - p0))
                B.add("dancheong", [[*p0, zb], [*p1, zb], [*p1, zb + 0.5], [*p0, zb + 0.5]], [[0, 1, 2], [0, 2, 3]],
                      [[0, 1], [ln / 2.4, 1], [ln / 2.4, 0], [0, 0]], lods=lods)
        band_top = zb + 0.5
        step = [1.0, 2.5, 5.0][lod]
        outline = poly.exterior.segmentize(step)
        bpts = np.asarray(outline.coords)[:-1]
        x0, y0, x1, y1 = poly.bounds
        X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        inner = shapely.contains_xy(poly.buffer(-step * 0.4), X.ravel(), Y.ravel())
        pts = np.vstack([bpts, np.column_stack([X.ravel()[inner], Y.ravel()[inner]])])
        tri = Delaunay(pts).simplices
        cen = pts[tri].mean(axis=1)
        keep = shapely.contains_xy(poly.buffer(0.01), cen[:, 0], cen[:, 1])
        tri = tri[keep]
        d = shapely.distance(poly.exterior, shapely.points(pts))
        dmax = max(float(d.max()), 0.5)
        R = T["roof_rise_ratio"] * dmax
        p = T["roof_profile_power"]
        He = band_top + 0.7 - R * min(o / dmax, 0.6) ** p
        z = He + R * (d / dmax) ** p
        V3 = np.column_stack([pts, z])
        nz = np.cross(V3[tri[:, 1]] - V3[tri[:, 0]], V3[tri[:, 2]] - V3[tri[:, 0]])[:, 2]
        tri[nz < 0] = tri[nz < 0][:, ::-1]
        uv = np.column_stack([pts[:, 0] - x0, (dmax - d) * 1.2])
        B.add("roof_tile", V3, tri, uv, flat=False, lods=lods)
        nb = len(bpts)
        k = np.arange(nb)
        k1 = (k + 1) % nb
        top = V3[:nb]
        bot = top - [0, 0, 0.32]
        B.add("ridge_cap", np.vstack([top, bot]), np.vstack([np.column_stack([k, k + nb, k1 + nb]), np.column_stack([k, k1 + nb, k1])]), lods=lods)
        if lod < 2:
            inner_ring = []
            wb = walls.buffer(0.15, join_style="mitre").exterior
            for q in bpts:
                pp = wb.interpolate(wb.project(shapely.Point(q)))
                inner_ring.append([pp.x, pp.y, band_top])
            inner_ring = np.array(inner_ring)
            dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(bot, axis=0), axis=1))])
            sv_ = np.vstack([bot, inner_ring])
            B.add("rafters", sv_, orient(sv_, np.vstack([np.column_stack([k, k1, k1 + nb]), np.column_stack([k, k1 + nb, k + nb])]), (0, 0, -1)),
                  np.vstack([np.column_stack([dist, np.zeros(nb)]), np.column_stack([dist, np.full(nb, o)])]), flat=False, lods=lods)
    return meta


# ----------------------------------------------------------------------------- entry point

def split_thick(poly, min_fill=0.85):
    """Separate the thick, rectangular core of a footprint (a gate pavilion) from thin attached parts (an 옹성
    or a stretch of wall drawn into the same polygon). Returns (core, [thin parts]) or (poly, []) if not needed."""
    rect = poly.minimum_rotated_rectangle
    if poly.area / max(rect.area, 1e-9) >= 0.8:
        return poly, []
    short = min(np.linalg.norm(np.diff(np.asarray(rect.exterior.coords)[:3], axis=0), axis=1))
    for r in (0.3 * short, 0.25 * short, 0.2 * short, 4.0, 3.0, 2.0):
        opened = poly.buffer(-r, join_style="mitre").buffer(r, join_style="mitre")
        parts = [g for g in getattr(opened, "geoms", [opened]) if not g.is_empty]
        if not parts:
            continue
        core = max(parts, key=lambda g: g.area)
        if core.area >= 0.25 * poly.area and core.area / core.minimum_rotated_rectangle.area >= min_fill:
            rest = poly.difference(core.buffer(0.05))
            thin = [g for g in getattr(rest, "geoms", [rest]) if g.area > 4.0]
            return core, thin
    return poly, []


def building(B, poly, spec, detail_lods=(0, 1, 2)):
    """Build one traditional building on footprint 'poly' (Blender-frame shapely Polygon). Returns metadata."""
    g = terrain.ground_stats(poly)
    if g is None:
        return None
    form = spec["roof"]
    if form in ("hexagonal", "octagonal"):
        return dict(polygonal(B, poly, spec, g, 6 if form == "hexagonal" else 8, detail_lods), plan="polygon")
    centre, yaw, L, D, rect = mrr_frame(poly)
    fill = poly.area / max(rect.area, 1e-9)
    if fill >= 0.86 or poly.area < 30:
        return dict(wing(B, centre, yaw, L, D, spec, g, detail_lods), plan="rectangle", fill=round(fill, 3))
    local = to_local(poly, centre, yaw)
    wings = rect_wings(local)
    if wings:
        to_xy, U, V = rect_frame(centre, yaw)
        metas = []
        areas = [(w[1] - w[0]) * (w[3] - w[2]) for w in wings]
        main_i = int(np.argmax(areas))
        for k, (u0, u1, v0, v1) in enumerate(wings):
            wl, wd = u1 - u0, v1 - v0
            c = to_xy((u0 + u1) / 2, (v0 + v1) / 2)
            wy = yaw if wl >= wd else yaw + np.pi / 2
            sub = dict(spec)
            if k != main_i:
                sub.pop("wolldae", None)
                sub["roofs"] = 1
                if spec.get("jeongjagak"):
                    sub["pavilion"] = True          # 배위청: open hall in front of the shrine
                    sub["roof"] = "matbae"
                elif sub["roof"] == "paljak" and max(wl, wd) / min(wl, wd) > 2.5:
                    sub["roof"] = "matbae"
            gg = terrain.ground_stats(shapely.Polygon(rect_ring(rect_frame(c, wy)[0], max(wl, wd) / 2, min(wl, wd) / 2)))
            metas.append(wing(B, c, wy, max(wl, wd), min(wl, wd), sub, gg or g, detail_lods, main=(k == main_i)))
        return dict(plan="wings", wings=metas, fill=round(fill, 3))
    return dict(distance_roof(B, poly, spec, g, detail_lods), plan="irregular", fill=round(fill, 3))
