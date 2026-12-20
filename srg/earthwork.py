"""Earthwork: how the terrain gives way to the roads, and what the road model builds where it cannot.

The terrain is a 10 m grid. It is fitted to the road model by envelopes evaluated at its vertices
(the master DEM itself is never changed; the fitted heights go to data/roads/.../terrain_fit.tif):

  cut      beside a ground-level road the terrain may rise at most along a cut slope (1:cut_slope)
           that starts at the outer edge of the verge; under the road it stays 0.35 m below it.
  fill     where a road runs above the terrain the ground is raised to an embankment (1:fill_slope)
           under and beside it. Above the embankment limit of the class the fill is held by a retaining
           wall instead: then only the footprint is raised, so there is never a void under a road.
  cover    over an enclosed tunnel the ground is raised to at least just under the portal coping
           (backfill), sloping down at 1:fill_slope to the sides; deep tunnels are not affected.
  bridges  the ground under a deck stays 0.3 m below its slab (girders near a low abutment may sit in the
           approach fill, as they do on their bearing shelves).
  portals  a cut cone around each portal: the hill above and beside the head wall may rise only at
           the cut slope from the coping, so no ground stands above the wall.
footprint every vertex of a grid cell that the road's footprint (pavement, edge structures, verge) touches is
           set to 0.35 m under the road (0.3 m under the slab of a deck): the mesh interpolates linearly
           inside a cell, so only then can no part of a cell rise through the road or sag away from it.
final = min(max(dem, fill, cover), cut, bridges), then trimmed by the portal cones where no road or tube asks
for the ground: where demands conflict, the road wins.

A structure change (tunnel portal, bridge abutment) is a plane across the road: the envelopes of the
open road act only in front of it, those of the tube or deck only behind it. So the cut in front of a
portal cannot eat into the hill above the tube, and an approach embankment does not fill under a bridge.

At portals a 10 m grid cannot follow the shape (wall face, opening, wing walls), so there the terrain is
cut out exactly (a hole) and the road model builds what fills it: the apron and the wing walls in front
of the head wall, and the backfill surface behind it. Every edge of such a hole that is not hidden by a
wall takes the height of the terrain MESH itself (the same triangles: stg.mesh.surface_height), so the
two meet without a gap.
"""
from collections import defaultdict

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from stg import mesh
from stg.config import SPACING

from . import structures as S
from .config import R

G = R["geometry"]
KC = 1.0 / G["cut_slope"]          # rise per metre of a cut face
KF = 1.0 / G["fill_slope"]         # drop per metre of an embankment face
BELOW = G["terrain_floor_below_m"]
REACH = G["earthwork_reach_m"]
DECK = G["deck_slab_m"] + 0.3       # the ground stays this far under a deck surface
STEP = 4.0                         # sample spacing along the roads (m)
GROUND, TRENCH, BRIDGE, TUNNEL = 0, 1, 2, 3


# ------------------------------------------------------------------ what each station is
def effective_struct(m, k0, k1, groups):
    """Per station: the structure actually built there. A junction zone mixing structures (a tunnel or a bridge
    edge meeting a ground road in one surface) is built as open road, so the tunnel / bridge starts where the
    edge's own strip starts - that is where its portal or abutment goes."""
    eff = m.struct.copy()
    for pieces in groups.values():
        if len({m.net.edges[i]["struct"] for i, _, _ in pieces}) > 1:
            for i, ka, kb in pieces:
                eff[m.ptr[i] + ka:m.ptr[i] + kb + 1] = "ground"
    for i, e in enumerate(m.net.edges):
        if k0[i] < k1[i]:
            eff[m.ptr[i] + k0[i]:m.ptr[i] + k1[i] + 1] = e["struct"]
    return eff


def structure_ends(m, eff):
    """Where tunnels and bridges begin and end. Returns {"portals": [(station, out_dir, edge)],
    "abutments": [(station, direction, edge)], "open_tunnel_ends": [(station, edge)]}.

    out_dir = +1 if the open road lies in the direction of travel from the portal station, -1 if behind it;
    abutment direction follows srg.structures.abutment (-1 at the start of a deck, +1 at its end)."""
    net = m.net
    end_eff = {}                                   # (edge, end) -> effective structure at that end station
    for i, e in enumerate(net.edges):
        a, c = m.rng(i)
        end_eff[(i, 0)], end_eff[(i, 1)] = eff[a], eff[c - 1]
    out = {"portals": [], "abutments": [], "open_tunnel_ends": []}
    for i, e in enumerate(net.edges):
        if e["struct"] not in ("tunnel", "bridge"):
            continue
        a, c = m.rng(i)
        flags = eff[a:c] == e["struct"]
        cut = np.flatnonzero(flags[1:] != flags[:-1]) + 1
        bounds = np.concatenate([[0], cut, [c - a]])
        for r0, r1 in zip(bounds[:-1], bounds[1:]):
            if not flags[r0]:
                continue
            for k, end, sign in ((r0, 0, -1), (r1 - 1, 1, 1)):
                at_node = (k == 0 and end == 0) or (k == c - a - 1 and end == 1)
                if at_node:
                    node = e["a"] if end == 0 else e["b"]
                    others = [end_eff[(j, ej)] for j, ej in net.node_ends[node] if (j, ej) != (i, end)]
                    if not others:                     # the data ends here (window / city edge)
                        if e["struct"] == "tunnel":
                            out["open_tunnel_ends"].append((a + k, i))
                        else:
                            out["abutments"].append((a + k, sign, i))
                        continue
                    if all(o == e["struct"] for o in others):
                        continue                       # the structure carries on through the node
                if e["struct"] == "tunnel":
                    out["portals"].append((a + k, sign, i))
                else:
                    out["abutments"].append((a + k, sign, i))
    return out


def approach_trenches(m, trench, ends, bored):
    """The profile marks ground roads that dip deep below the terrain towards an underpass as open trench (U-type
    retaining walls, terrain cut away). In front of a mined (bored) tunnel the approach is an ordinary cut
    instead - slopes, then the portal's wing walls - so the flag is cleared within 150 m in front of such portals;
    in front of a cut-and-cover box a trench is carried on up to the head wall, so its walls meet the box."""
    trench = trench.copy()
    for st, out_dir, i in ends["portals"]:
        t = m.tan[st] * out_dir
        rel = m.xy - m.xy[st]
        ahead, lat = rel @ t, np.abs(rel @ m.nrm[st])
        if bored.get(i, False):
            trench[(ahead >= -1.0) & (ahead < 150.0) & (lat < 25.0)] = False
            continue
        corridor = (ahead >= -1.0) & (ahead < 60.0) & (lat < m.wl[st] + m.wr[st] + 2.0) & (m.struct != "tunnel")
        if trench[corridor].any():
            reach = ahead[corridor & trench].max()
            trench[corridor & (ahead <= reach)] = True
    # a trench begins where the road leaves the ground, so its walls rise from nothing and its end is not a step
    cut = m.info["ground"] - m.z
    for i, e in enumerate(m.net.edges):
        if e["struct"] != "ground":
            continue
        a, c = m.rng(i)
        f = trench[a:c]
        if not f.any():
            continue
        for k in np.flatnonzero(f):
            for step in (-1, 1):
                j = k + step
                while 0 <= j < c - a and not f[j] and cut[a + j] > 0.3:
                    f[j] = True
                    j += step
        trench[a:c] = f
    return trench


def wall_flags(m, eff):
    """Per station: is the fill under this ground road held by a retaining wall (True) or an embankment slope?"""
    n = np.diff(m.ptr)
    fast = np.repeat(np.array([e["expressway"] or e["link"] for e in m.net.edges]), n)
    limit = np.where(fast, G["embankment_max_expressway_m"], G["retaining_wall_above_m"])
    zl = m.z - np.abs(m.cross) * np.maximum(m.wl, m.wr)
    return (eff == "ground") & (zl - m.info["ground"] > limit)


def _structure_width(e):
    """How far the road's edge structures (kerb + sidewalk) reach beyond the pavement edge."""
    if e["minor"] or e["expressway"] or e["struct"] != "ground":
        return 0.0
    return G["sidewalk_width_m"] if not (e["link"] or e["oneway"]) else 0.6


def _road_surface(m, a, c, pts):
    """Lowest road surface (lowest edge of the cross-section) at the point of the centreline (stations a..c-1)
    nearest to each point: linear along the road, unlike a nearest station."""
    if c - a < 2:
        return np.full(len(pts), m.z[a] - abs(m.cross[a]) * max(m.wl[a], m.wr[a]))
    p0, p1 = m.xy[a:c - 1], m.xy[a + 1:c]
    ab = p1 - p0
    t = np.clip(((pts[:, None, :] - p0[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-12)[None], 0.0, 1.0)
    q = p0[None] + ab[None] * t[:, :, None]
    j = ((pts[:, None, :] - q) ** 2).sum(2).argmin(1)
    tt = t[np.arange(len(pts)), j]
    lerp = lambda arr: arr[a + j] * (1 - tt) + arr[a + j + 1] * tt
    return lerp(m.z) - np.abs(lerp(m.cross)) * np.maximum(lerp(m.wl), lerp(m.wr))


def _triangle(h, frow, fcol):
    """Grid corners (flat indices, 3 per point) and barycentric weights of the mesh triangle under each point,
    with the same diagonal choice as stg.mesh."""
    rows, cols = h.shape
    r = np.clip(np.floor(frow).astype(np.int64), 0, rows - 2)
    c = np.clip(np.floor(fcol).astype(np.int64), 0, cols - 2)
    u, v = frow - r, fcol - c
    ia, ib, ic, id_ = r * cols + c, r * cols + c + 1, (r + 1) * cols + c, (r + 1) * cols + c + 1
    hf = h.ravel()
    nwse = np.abs(hf[ia] - hf[id_]) <= np.abs(hf[ib] - hf[ic])
    lower_left = u >= v
    first = u + v <= 1
    idx = np.where(nwse[:, None],
                   np.where(lower_left[:, None], np.stack([ia, ic, id_], 1), np.stack([ia, ib, id_], 1)),
                   np.where(first[:, None], np.stack([ia, ic, ib], 1), np.stack([id_, ic, ib], 1)))
    w = np.where(nwse[:, None],
                 np.where(lower_left[:, None], np.stack([1 - u, u - v, v], 1), np.stack([1 - v, v - u, u], 1)),
                 np.where(first[:, None], np.stack([1 - u - v, u, v], 1), np.stack([u + v - 1, 1 - v, 1 - u], 1)))
    return idx, w


def _runs(flags):
    flags = np.asarray(flags)
    cut = np.flatnonzero(flags[1:] != flags[:-1]) + 1
    bounds = np.concatenate([[0], cut, [len(flags)]])
    return [(int(a), int(b), bool(flags[a])) for a, b in zip(bounds[:-1], bounds[1:])]


# ------------------------------------------------------------------ envelope splatting
def _offsets(radius):
    r = int(np.ceil(radius / SPACING))
    dr, dc = np.mgrid[-r:r + 1, -r:r + 1]
    keep = np.hypot(dr, dc) * SPACING <= radius + SPACING * 0.71
    return dr[keep], dc[keep]


class Envelope:
    """Upper and lower limits for the terrain at the vertices of the master grid."""

    def __init__(self, extent, shape):
        self.ext, self.shape = extent, shape
        self.upper = np.full(shape, np.inf, np.float32)
        self.lower = np.full(shape, -np.inf, np.float32)

    def splat(self, xy, value, upper, caps=(), radius=REACH, chunk=30000):
        """value(sel, d, dx, dy) -> demanded height per (sample, vertex) pair, NaN = none.
        caps: [(px, py, tx, ty)] per-sample planes (NaN = none); a pair counts only if the vertex lies on the
        side the plane faces ((v - p) . t >= 0)."""
        dr, dc = _offsets(radius)
        rows, cols = self.shape
        target = (self.upper if upper else self.lower).ravel()
        for a in range(0, len(xy), chunk):
            sel = np.arange(a, min(a + chunk, len(xy)))
            r0 = np.round((self.ext["n_max"] - xy[sel, 1]) / SPACING).astype(np.int64)
            c0 = np.round((xy[sel, 0] - self.ext["e_min"]) / SPACING).astype(np.int64)
            rr, cc = r0[:, None] + dr[None], c0[:, None] + dc[None]
            ok = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
            vx = self.ext["e_min"] + cc * SPACING
            vy = self.ext["n_max"] - rr * SPACING
            dx, dy = vx - xy[sel, 0, None], vy - xy[sel, 1, None]
            d = np.hypot(dx, dy)
            ok &= d <= radius
            for px, py, tx, ty in caps:
                side = (vx - px[sel, None]) * tx[sel, None] + (vy - py[sel, None]) * ty[sel, None]
                ok &= ~(side < 0.0)                          # NaN (no cap) compares False: kept
            val = value(sel, d, dx, dy)
            ok &= np.isfinite(val)
            flat = (rr * cols + cc)[ok]
            (np.minimum if upper else np.maximum).at(target, flat, val[ok].astype(np.float32))


# ------------------------------------------------------------------ the earthwork of the whole model
class Earthwork:
    def __init__(self, asm):
        self.asm, self.m, self.ter = asm, asm.m, asm.terrain
        self.height = None                        # fitted terrain (full master grid)
        self.portals = self._plan_portals()
        self.zones = []                           # per portal: (front polygon, back polygon)
        self.stats = defaultdict(float)

    # ---------------------------------------------------------- portals: position, width, twin tubes
    def _plan_portals(self):
        m, asm = self.m, self.asm
        out = []
        for st, out_dir, i in asm.ends["portals"]:
            wl, wr = float(m.wl[st]), float(m.wr[st])
            bored = asm.bored[i]
            cr = S.crown((wl + wr) / 2, bored)
            # an approach in an open trench (U-type walls up to the ground, towards a cut-and-cover box) needs no
            # wing walls or apron: the head wall closes the trench between its walls
            ahead = m.xy[st] + m.tan[st] * out_dir * 3.0
            open_st = np.flatnonzero(asm.eff != "tunnel")
            j = open_st[np.argmin(np.hypot(*(m.xy[open_st] - ahead).T))] if len(open_st) else st
            trench = bool(asm.trench[j]) and np.hypot(*(m.xy[j] - ahead)) < 4.0
            margin = 0.5 if trench else G["portal_margin_m"]
            out.append(dict(st=st, out=out_dir, edge=i, bored=bored, P=m.xy[st].copy(), t=m.tan[st] * out_dir,
                            nrm=m.nrm[st].copy(), z0=float(m.z[st]), wl=wl, wr=wr, crown=cr, trench=trench,
                            top=float(m.z[st]) + cr + G["portal_above_m"],
                            ext_l=wl + margin, ext_r=wr + margin, wing_l=not trench, wing_r=not trench))
        if len(out) > 1:
            tree = cKDTree(np.array([p["P"] for p in out]))
            for a, c in tree.query_pairs(G["twin_portal_search_m"]):
                A, B = out[a], out[c]
                if A["t"] @ B["t"] < 0.7 or A["edge"] == B["edge"]:
                    continue                                       # not two portals in the same hillside face
                for X, Y in ((A, B), (B, A)):
                    if abs((Y["P"] - X["P"]) @ X["t"]) > 30.0:
                        continue
                    o = (Y["P"] - X["P"]) @ X["nrm"]
                    sgn = 1.0 if Y["nrm"] @ X["nrm"] > 0 else -1.0
                    y_lo, y_hi = sorted((o + Y["wl"] * sgn, o - Y["wr"] * sgn))
                    # twin tubes side by side (as built in Korea): the two head walls run on to meet midway,
                    # one continuous face across the ground between the tubes, with no wing walls between them
                    if o > 0 and y_lo - X["wl"] < G["twin_portal_gap_m"]:          # neighbour on the left
                        lim = (X["wl"] + y_lo) / 2
                        X["ext_l"] = max(lim - 0.25, X["wl"] + 0.3)
                        X["wing_l"] = False
                    elif o < 0 and -X["wr"] - y_hi < G["twin_portal_gap_m"]:       # neighbour on the right
                        lim = (-X["wr"] + y_hi) / 2
                        X["ext_r"] = max(-lim - 0.25, X["wr"] + 0.3)
                        X["wing_r"] = False
        return out

    def _frame(self, p):
        """(o, depth) -> xy in a portal's frame: o = offset left of travel, depth = distance out of the tunnel."""
        P, n, t = p["P"], p["nrm"], p["t"]
        return lambda o, d: np.column_stack([P[0] + n[0] * np.asarray(o) + t[0] * np.asarray(d),
                                             P[1] + n[1] * np.asarray(o) + t[1] * np.asarray(d)])

    # ---------------------------------------------------------- samples along the roads
    def _samples(self):
        m, asm = self.m, self.asm
        eff = asm.eff
        rows = defaultdict(list)
        for i, e in enumerate(m.net.edges):
            a, c = m.rng(i)
            length = m.s[c - 1]
            at = np.linspace(0.0, length, max(int(np.ceil(length / STEP)), 1) + 1)
            k = np.clip(np.searchsorted(m.s[a:c], at), 1, c - a - 1) if c - a > 1 else np.zeros(len(at), int)
            if c - a > 1:
                k = np.where(np.abs(m.s[a + k - 1] - at) < np.abs(m.s[a + k] - at), k - 1, k)
            st = a + k
            f = lambda arr: np.interp(at, m.s[a:c], arr)
            half = np.maximum(f(m.wl[a:c]), f(m.wr[a:c]))
            z = f(m.z[a:c])
            role = np.select([eff[st] == "tunnel", eff[st] == "bridge", asm.trench[st]], [TUNNEL, BRIDGE, TRENCH], GROUND)
            rows["x"].append(f(m.xy[a:c, 0])), rows["y"].append(f(m.xy[a:c, 1]))
            rows["tx"].append(f(m.tan[a:c, 0])), rows["ty"].append(f(m.tan[a:c, 1]))
            rows["z"].append(z), rows["zl"].append(z - np.abs(f(m.cross[a:c])) * half), rows["half"].append(half)
            rows["role"].append(role), rows["wall"].append(asm.wall[st]), rows["edge"].append(np.full(len(at), i))
            rows["reach"].append(half + _structure_width(e) + G["verge_width_m"])
            rows["crown"].append(np.full(len(at), S.crown(float(np.mean(half)), asm.bored.get(i, False))))
        return {k: np.concatenate(v) for k, v in rows.items()}

    def _caps(self, smp):
        """Two cap planes per sample (NaN = none): portals and abutments split their surroundings."""
        n = len(smp["x"])
        caps = [tuple(np.full(n, np.nan) for _ in range(4)) for _ in range(2)]
        used = np.zeros(n, int)
        xy = np.column_stack([smp["x"], smp["y"]])
        tree = cKDTree(xy)
        planes = []                                  # (P, t, role that lies in front, role that lies behind)
        for p in self.portals:
            planes.append((p["P"], p["t"], (GROUND,), (TUNNEL,), p["ext_l"] + p["ext_r"]))
        m = self.m
        for st, direction, i in self.asm.ends["abutments"]:
            into_deck = m.tan[st] * (-direction)            # direction -1 = start of the deck: the deck lies ahead
            planes.append((m.xy[st], -into_deck, (GROUND,), (BRIDGE,), m.wl[st] + m.wr[st]))
        for P, t, front_roles, back_roles, width in planes:
            near = np.array(tree.query_ball_point(P, G["earthwork_cap_reach_m"]), int)
            if not len(near):
                continue
            rel = xy[near] - P
            ahead = rel @ t
            lateral = np.abs(rel @ np.array([-t[1], t[0]]))
            role = smp["role"][near]
            front = np.isin(role, front_roles) & (ahead >= -1.0) & (lateral < width + 30.0)
            back = np.isin(role, back_roles) & (ahead <= 1.0)
            for sel, sign in ((near[front], 1.0), (near[back], -1.0)):
                for slot in range(2):                        # a sample keeps the first two planes near it
                    put = sel[used[sel] == slot]
                    for arr, val in zip(caps[slot], (P[0], P[1], t[0] * sign, t[1] * sign)):
                        arr[put] = val
                used[sel] += 1
        return caps

    # ---------------------------------------------------------- the fit
    def fit(self):
        ter = self.ter
        env = Envelope(ter.extent, ter.dem.shape)
        smp = self._samples()
        caps = self._caps(smp)
        xy = np.column_stack([smp["x"], smp["y"]])
        role = smp["role"]

        def part(mask):
            idx = np.flatnonzero(mask)
            return idx, [tuple(arr[idx] for arr in cap) for cap in caps]

        # cut: beside ground roads
        g, cg = part(role == GROUND)
        zl, reach, half, wall = smp["zl"][g], smp["reach"][g], smp["half"][g], smp["wall"][g]
        env.splat(xy[g], lambda s, d, dx, dy: zl[s, None] - BELOW + np.maximum(d - reach[s, None], 0.0) * KC, True, cg)
        # fill: embankment, or the footprint only where a retaining wall holds the fill
        env.splat(xy[g], lambda s, d, dx, dy: np.where(
            wall[s, None], np.where(d <= half[s, None] + 0.5, zl[s, None] - BELOW, np.nan),
            zl[s, None] - BELOW - np.maximum(d - reach[s, None], 0.0) * KF), False, cg)
        # bridges keep their clearance
        bmask, cb = part(role == BRIDGE)
        soffit = smp["zl"][bmask] - DECK
        bhalf = smp["half"][bmask] + 1.0
        env.splat(xy[bmask], lambda s, d, dx, dy: soffit[s, None] + np.maximum(d - bhalf[s, None], 0.0) * KC, True, cb)
        # cover over enclosed tunnels (backfill up to just under the coping)
        tmask, ct = part(role == TUNNEL)
        cover = smp["z"][tmask] + smp["crown"][tmask] + G["portal_above_m"] - G["backfill_below_coping_m"]
        plateau = smp["half"][tmask] + G["portal_margin_m"]
        env.splat(xy[tmask], lambda s, d, dx, dy: cover[s, None] - np.maximum(d - plateau[s, None], 0.0) * KF, False, ct)
        # footprint cells: all four corners held just under the road / deck
        self._footprint(env, GROUND, lower=True)
        self._footprint(env, BRIDGE, lower=False)
        dem = ter.dem.astype(np.float32)
        h = np.minimum(np.maximum(dem, env.lower), env.upper)
        # cut cone around every portal: it trims the natural hill, never ground that a road or tube asks for
        cone = np.full(env.shape, np.inf, np.float32)
        for p in self.portals:
            self._portal_cone(cone, p)
        h = np.minimum(h, np.maximum(cone, env.lower))
        self._settle(h)
        changed = np.abs(h - dem) > 1e-4
        self.height = h
        self.stats["terrain_vertices_lowered"] = int((h < dem - 1e-4).sum())
        self.stats["terrain_vertices_raised"] = int((h > dem + 1e-4).sum())
        self.stats["terrain_vertices_changed"] = int(changed.sum())
        return h

    def _mesh_points(self, h):
        """Points the mesh must respect, with their limits: across every open road (terrain at most 0.10 m under
        the pavement) and along every enclosed tube outside the portal backfill holes (at least crown + 0.3 m)."""
        m, asm, ext = self.m, self.asm, self.ter.extent
        out = {}
        st = np.flatnonzero((asm.eff == "ground") & ~asm.trench)
        pts, zq = [], []
        for f in (-1.0, -0.5, 0.0, 0.5, 1.0):
            off = np.where(f >= 0, m.wl[st], m.wr[st]) * f
            pts.append(m.xy[st] + m.nrm[st] * off[:, None])
            zq.append(m.z[st] + m.cross[st] * off)
        zone = asm.zone_points()                        # junction surfaces (kerb returns included)
        at_grade = ~zone["deck"]
        out["road"] = (np.vstack(pts + [zone["xy"][at_grade]]), np.concatenate(zq + [zone["z"][at_grade]]) - 0.10)
        st = np.flatnonzero(asm.eff == "bridge")
        pts, zq = [], []
        for f in (-0.9, 0.0, 0.9):
            off = np.where(f >= 0, m.wl[st], m.wr[st]) * f
            pts.append(m.xy[st] + m.nrm[st] * off[:, None])
            zq.append(m.z[st] + m.cross[st] * off - G["deck_slab_m"] - 0.1)
        pts.append(zone["xy"][zone["deck"]])
        zq.append(zone["z"][zone["deck"]] - G["deck_slab_m"] - 0.1)
        out["deck"] = (np.vstack(pts), np.concatenate(zq))
        st = np.flatnonzero(asm.eff == "tunnel")
        keep = np.ones(len(st), bool)
        for p in self.portals:                          # the backfill mesh covers the tube behind each head wall
            rel = m.xy[st] - p["P"]
            depth, lat = rel @ p["t"], rel @ p["nrm"]
            keep &= ~((depth <= 0) & (depth > -G["portal_back_m"]) & (lat < p["ext_l"]) & (lat > -p["ext_r"]))
        st = st[keep]
        crown = np.array([S.crown((m.wl[j] + m.wr[j]) / 2, asm.bored.get(int(m.st["edge"][j]), False)) for j in st])
        pts, zq = [], []
        for f in (-0.9, 0.0, 0.9):
            off = np.where(f >= 0, m.wl[st], m.wr[st]) * f
            pts.append(m.xy[st] + m.nrm[st] * off[:, None])
            zq.append(m.z[st] + crown + 0.3)
        out["tube"] = (np.vstack(pts), np.concatenate(zq), np.tile(st, 3))
        return out

    @staticmethod
    def _push(h, pts, limit, ext, upper, margin):
        """One pass of the mesh-exact correction: where the triangulated surface crosses `limit` at a point (above it
        if upper, below it otherwise), move the triangle's corners by the least change that puts the point
        `margin` beyond the limit (minimum-norm: corners that weigh more move more)."""
        frow, fcol = (ext["n_max"] - pts[:, 1]) / SPACING, (pts[:, 0] - ext["e_min"]) / SPACING
        hf = h.ravel()
        idx, w = _triangle(h, frow, fcol)
        value = (hf[idx] * w).sum(1)
        excess = value - limit if upper else limit - value
        bad = excess > 0
        if not bad.any():
            return 0
        need = np.minimum((excess[bad] + margin) / (w[bad] ** 2).sum(1), 3.0 * (excess[bad] + margin))
        for k in range(3):
            shift = (need * w[bad, k]).astype(np.float32)
            if upper:
                np.minimum.at(hf, idx[bad, k], hf[idx[bad, k]] - shift)
            else:
                np.maximum.at(hf, idx[bad, k], hf[idx[bad, k]] + shift)
        return int(bad.sum())

    def _settle(self, h, rounds=6):
        """Last passes, on the mesh as it will be triangulated (cells' diagonals re-chosen every round): first raise
        the terrain wherever it would still cut into an enclosed tube, then lower it wherever it would still rise
        through an open road or a deck. Lowering only ever lowers, so it settles; it runs last, so the road wins
        where both cannot hold (those tube stations are built as an exposed cut-and-cover box)."""
        ext = self.ter.extent
        pts = self._mesh_points(h)
        road_pts, road_lim = np.vstack([pts["road"][0], pts["deck"][0]]), np.concatenate([pts["road"][1], pts["deck"][1]])
        tube_pts, tube_lim, _ = pts["tube"]
        raised = lowered = 0
        for _ in range(rounds):
            k = self._push(h, tube_pts, tube_lim, ext, False, 0.5)
            raised += k
            if not k:
                break
        for _ in range(rounds * 2):
            k = self._push(h, road_pts, road_lim, ext, True, BELOW - 0.10)
            lowered += k
            if not k:
                break
        self.stats["mesh_points_lowered_for_roads"] = lowered
        self.stats["mesh_points_raised_for_tubes"] = raised

    def exposed_tubes(self):
        """Enclosed tube stations whose cover the fitted terrain cannot give (a road beside them runs lower than
        their roof): runs of station indices, built as an exposed cut-and-cover box (srg.structures.tube_box)."""
        m = self.m
        tube_pts, tube_lim, st = self._mesh_points(self.height)["tube"]
        short = self.exact(tube_pts) < tube_lim
        bad = np.zeros(len(m.xy), bool)
        bad[st[short]] = True
        runs = []
        for i, e in enumerate(m.net.edges):
            if e["struct"] != "tunnel":
                continue
            a, c = m.rng(i)
            for r0, r1, flag in _runs(bad[a:c]):
                if flag:
                    runs.append((i, max(r0 - 1, 0), min(r1, c - a - 1)))
        self.stats["tube_stations_exposed"] = int(bad.sum())
        return runs

    def _footprint(self, env, role, lower):
        """Clamp the corners of every grid cell touched by a road's footprint to just under that road (each road
        by its own nearest station): upper limit, and for ground roads also lower limit. Where two roads at
        different levels touch the same cell the lower one wins (its own skirt / wall covers the higher one).
        The corners of an approach's cells that lie behind its portal's plane are left to the tube's cover."""
        from rasterio import features
        from rasterio.transform import Affine
        from . import surface
        m, asm, ext = self.m, self.asm, self.ter.extent
        rows_n, cols_n = env.shape
        R_all, C_all, V_all = [], [], []
        for i, e in enumerate(m.net.edges):
            a, c = m.rng(i)
            eff = asm.eff[a:c]
            r = np.select([eff == "tunnel", eff == "bridge", asm.trench[a:c]], [TUNNEL, BRIDGE, TRENCH], GROUND)
            grow = (_structure_width(e) + G["verge_width_m"]) if role == GROUND else 1.0
            for r0, r1, flag in _runs(r == role):
                if not flag or r1 - r0 < 2:
                    continue
                poly = surface.ribbon(m, i, r0, r1 - 1, grow)
                if poly.is_empty:
                    continue
                x0, y0, x1, y1 = poly.bounds
                c0 = max(int(np.floor((x0 - ext["e_min"]) / SPACING)) - 1, 0)
                r0w = max(int(np.floor((ext["n_max"] - y1) / SPACING)) - 1, 0)
                c1 = min(int(np.ceil((x1 - ext["e_min"]) / SPACING)) + 1, cols_n - 1)
                r1w = min(int(np.ceil((ext["n_max"] - y0) / SPACING)) + 1, rows_n - 1)
                if c1 <= c0 or r1w <= r0w:
                    continue
                transform = Affine(SPACING, 0, ext["e_min"] + c0 * SPACING, 0, -SPACING, ext["n_max"] - r0w * SPACING)
                cells = features.rasterize([(poly, 1)], out_shape=(r1w - r0w, c1 - c0), transform=transform,
                                           fill=0, all_touched=True, dtype="uint8").astype(bool)
                cr, cc = np.nonzero(cells)
                if not len(cr):
                    continue
                vr = np.concatenate([cr, cr + 1, cr, cr + 1]) + r0w
                vc = np.concatenate([cc, cc, cc + 1, cc + 1]) + c0
                key = np.unique(vr.astype(np.int64) * cols_n + vc)
                vr, vc = key // cols_n, key % cols_n
                vxy = np.column_stack([ext["e_min"] + vc * SPACING, ext["n_max"] - vr * SPACING])
                z_road = np.concatenate([_road_surface(m, a + r0, a + r1, vxy[k:k + 2000]) for k in range(0, len(vxy), 2000)])
                keep = np.ones(len(vxy), bool)
                for p in self.portals:                   # an approach's cells straddling the portal plane
                    if min(np.hypot(*(m.xy[a + r0] - p["P"])), np.hypot(*(m.xy[a + r1 - 1] - p["P"]))) < 2.0:
                        rel = vxy - p["P"]
                        depth, lat = rel @ p["t"], rel @ p["nrm"]
                        keep &= ~((depth < 0) & (lat < p["ext_l"] + 2.0) & (lat > -p["ext_r"] - 2.0))
                vr, vc, z_road = vr[keep], vc[keep], z_road[keep]
                R_all.append(vr), C_all.append(vc)
                V_all.append(z_road - BELOW if role == GROUND else z_road - DECK)
        if not R_all:
            return
        rows, cols, val = np.concatenate(R_all), np.concatenate(C_all), np.concatenate(V_all).astype(np.float32)
        flat = rows.astype(np.int64) * cols_n + cols
        np.minimum.at(env.upper.ravel(), flat, val)
        if lower:
            np.maximum.at(env.lower.ravel(), flat, val)
        self.stats["footprint_vertices"] += int(len(val))

    def _portal_cone(self, cone, p):
        ext, rows, cols = self.ter.extent, *self.ter.dem.shape
        r0 = int(round((ext["n_max"] - p["P"][1]) / SPACING))
        c0 = int(round((p["P"][0] - ext["e_min"]) / SPACING))
        w = int(np.ceil(60.0 / SPACING))
        rr, cc = np.mgrid[max(r0 - w, 0):min(r0 + w + 1, rows), max(c0 - w, 0):min(c0 + w + 1, cols)]
        vx, vy = ext["e_min"] + cc * SPACING, ext["n_max"] - rr * SPACING
        rel = np.stack([vx - p["P"][0], vy - p["P"][1]], -1)
        behind = -(rel @ p["t"])
        lat = rel @ p["nrm"]
        latx = np.maximum(np.maximum(lat - p["ext_l"], -lat - p["ext_r"]), 0.0)
        val = np.maximum(p["top"] + (behind + latx) * KC, p["z0"] - BELOW)
        ok = (behind >= -12.0) & (behind <= 60.0) & (np.abs(lat) <= 60.0)
        cone[rr[ok], cc[ok]] = np.minimum(cone[rr[ok], cc[ok]], val[ok])

    # ---------------------------------------------------------- the fitted terrain, as the mesh has it
    def exact(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        ext = self.ter.extent
        return mesh.surface_height(self.height, (ext["n_max"] - xy[:, 1]) / SPACING, (xy[:, 0] - ext["e_min"]) / SPACING)

    # ---------------------------------------------------------- portal holes
    def _layout(self, p):
        """Plan of the works in front of a portal, in its (o, depth) frame."""
        lw, fl, th = G["wing_wall_m"], np.tan(np.radians(G["wing_wall_flare_deg"])), G["wing_wall_thickness_m"]
        lap = lw + G["portal_apron_extra_m"]
        sides = {}
        for side, sgn, ext, wing, w in (("L", 1.0, p["ext_l"], p["wing_l"], p["wl"]), ("R", -1.0, p["ext_r"], p["wing_r"], p["wr"])):
            o_in = max(w - 1.5, 0.5 * w)                        # apron reaches 1.5 m under the pavement
            if wing:
                d = np.linspace(0.0, lw, 11)
                back = ext + fl * d
                front = back - th
                apron = [(o_in, 0.0), (ext - th, 0.0), (front[-1], lw), (o_in, lap)]
                outline = [(ext, 0.0)] + list(zip(back, d)) + [(front[-1], lw), (o_in, lap)]
            else:
                d, back, front = None, None, None
                apron = [(o_in, 0.0), (ext, 0.0), (ext, lap), (o_in, lap)]
                outline = [(ext, 0.0), (ext, lap), (o_in, lap)]
            sides[side] = dict(sgn=sgn, d=d, back=back, front=front, apron=apron, outline=outline)
        return sides, lap

    def build_zones(self):
        """Hole polygons of all portals (front: apron, wing walls, road; back: backfill behind the head wall)."""
        holes = []
        D = G["portal_back_m"]
        for p in self.portals:
            to_xy = self._frame(p)
            sides, lap = self._layout(p)
            L, Rt = sides["L"], sides["R"]
            ring = [(o, d) for o, d in L["outline"]] + [(-o, d) for o, d in Rt["outline"][::-1]]
            front = Polygon(to_xy([o for o, _ in ring], [d for _, d in ring]))
            back = Polygon(to_xy([-p["ext_r"], p["ext_l"], p["ext_l"], -p["ext_r"]], [0.0, 0.0, -D, -D]))
            if p["trench"]:                       # the trench's own hole and walls are in front of this head wall
                front = Polygon()
            front, back = shapely.make_valid(front), shapely.make_valid(back)
            self.zones.append((front, back))
            # one polygon per portal: closing by 2 cm removes the sliver float error leaves along the shared wall line
            holes.append(shapely.union(front, back).buffer(0.02, join_style="mitre").buffer(-0.02, join_style="mitre"))
        return holes

    # ---------------------------------------------------------- what fills the portal holes
    def road_z(self, xy):
        """Height of the open road surface (plane of the nearest open station) at points beside it."""
        m = self.m
        if not hasattr(self, "_open_tree"):
            self._open = np.flatnonzero(self.asm.eff != "tunnel")
            self._open_tree = cKDTree(m.xy[self._open])
        _, j = self._open_tree.query(xy)
        j = self._open[j]
        off = ((xy - m.xy[j]) * m.nrm[j]).sum(1)
        return m.z[j] + m.cross[j] * np.clip(off, -m.wr[j], m.wl[j])

    def build_portals(self, b, coll_of):
        th_back = G["portal_back_m"]
        for p, (front_zone, back_zone) in zip(self.portals, self.zones):
            m = self.m
            coll = coll_of(p["edge"])
            S.portal(b, coll, m, p["st"], p["out"], p["bored"], p["ext_l"], p["ext_r"])
            to_xy = self._frame(p)
            sides, lap = self._layout(p)
            for side in sides.values():
                sg = side["sgn"]
                # wing wall: top follows the terrain it retains (+0.3 m coping), never above the head wall
                if side["d"] is not None:
                    back_xy, front_xy = to_xy(sg * side["back"], side["d"]), to_xy(sg * side["front"], side["d"])
                    road = self.road_z(front_xy)
                    need = np.maximum.accumulate((self.exact(back_xy) + 0.3)[::-1])[::-1]     # coping falls steadily
                    top = np.clip(need, road + 0.6, p["top"])
                    S.wing_wall(b, coll, back_xy, front_xy, top, road - 0.6, np.minimum(self.exact(back_xy), road) - 0.6)
                    self.stats["wing_walls"] += 1
                if p["trench"]:
                    continue
                # apron between road, head wall and wing wall: road level, rising to the terrain on its open edge
                poly = shapely.segmentize(Polygon(to_xy([sg * o for o, _ in side["apron"]], [d for _, d in side["apron"]])), 0.5)
                pts, tris = S._tri_polygon(poly)
                if len(tris):
                    o_d = np.column_stack([(pts - p["P"]) @ p["nrm"] * sg, (pts - p["P"]) @ p["t"]])
                    z = self.road_z(pts) - 0.05
                    on_open = self._on_open_edge(o_d, side, lap, p)
                    z[on_open] = self.exact(pts[on_open])
                    v = np.column_stack([pts, z])
                    b.add(coll, "verge", v, S.oriented(v, tris, [0.0, 0.0, 1.0]), 2)
            # backfill behind the head wall: from just under the coping back to the terrain at the hole's edge
            poly = shapely.segmentize(back_zone, 0.5)
            pts, tris = S._tri_polygon(poly)
            if len(tris):
                depth = (pts - p["P"]) @ p["t"]
                lat = (pts - p["P"]) @ p["nrm"]
                z = self.exact(pts)
                on_wall = (np.abs(depth) < 1e-3) & (lat <= p["ext_l"] + 1e-3) & (lat >= -p["ext_r"] - 1e-3)
                z[on_wall] = p["top"] - 0.1
                v = np.column_stack([pts, z])
                b.add(coll, "verge", v, S.oriented(v, tris, [0.0, 0.0, 1.0]), 2)
            self.stats["portals"] += 1
        self.stats["portal_back_m"] = th_back

    @staticmethod
    def _on_open_edge(o_d, side, lap, p):
        """Apron vertices on an edge of the hole that no wall hides: the closing line from the wing's end back
        to the road (or the outer line where a twin portal stands next to it)."""
        o, d = o_d[:, 0], o_d[:, 1]
        if side["d"] is not None:
            (x0, y0), (x1, y1) = side["apron"][2], side["apron"][3]
            seg = np.array([x1 - x0, y1 - y0])
            t = np.clip(((o - x0) * seg[0] + (d - y0) * seg[1]) / (seg @ seg), 0.0, 1.0)
            dist = np.hypot(o - (x0 + t * seg[0]), d - (y0 + t * seg[1]))
            return dist < 1e-3
        ext = side["apron"][1][0]
        return (np.abs(o - ext) < 1e-3) | (np.abs(d - lap) < 1e-3) & (o > side["apron"][0][0] + 1e-3)
