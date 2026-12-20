"""Road structures: everything that is not the pavement itself.

Edge structures (kerbs, barriers, parapets, tunnel walls) are profiles swept along the
outline of the pavement, so they follow gores and intersection corners automatically.
Decks, girders, tunnel vaults, piers, abutments and portals are built from the same
station data as the pavement, so they join it exactly.

Cross-section convention for swept profiles: `o` = distance OUTWARD from the pavement
edge (negative = over the pavement), `h` = height above the pavement edge. A face listed
as (o0, h0) -> (o1, h1) faces the side given by rotating that direction clockwise:
going up it faces outward, going inward along a top it faces up.
"""
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Polygon

from .config import R

G = R["geometry"]

from .palette import COLLECTIONS, C, MATERIALS, MATERIAL_NAMES, M  # noqa: E402,F401


class Builder:
    """Collects mesh pieces. A piece appears in LODs lod_min..lod (lod 0 = close-up only, 2 = always)."""

    def __init__(self):
        self.chunks = []
        self.instances = []          # (kind, x, y, z, yaw)
        self.marks = []              # sample points on painted markings (checked in srg.checks)

    def add(self, coll, mat, verts, tris, lod=2, uv=None, lod_min=0):
        verts, tris = np.asarray(verts, float), np.asarray(tris, np.int64)
        if len(tris) == 0:
            return
        if uv is None:
            uv = verts[:, :2] * 0.25                        # world-planar: 4 m per texture repeat
        self.chunks.append((C[coll], M[mat], lod, lod_min, verts, tris, np.asarray(uv, np.float32)))


# ------------------------------------------------------------------ level of detail
DECIM = None      # (keep mask for LOD1, keep mask for LOD2) of the chain being built, or None


def set_decimation(masks):
    global DECIM
    DECIM = masks


def keep_ends(mask):
    mask = np.array(mask, bool)
    if len(mask):
        mask[0] = mask[-1] = True
    return mask


def simplify(points, tol):
    """Douglas-Peucker in 3-D: boolean mask of the points to keep so the polyline stays within tol."""
    n = len(points)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, c = stack.pop()
        if c - a < 2:
            continue
        seg = points[c] - points[a]
        rel = points[a + 1:c] - points[a]
        length2 = float(seg @ seg)
        t = np.clip(rel @ seg / length2, 0.0, 1.0) if length2 > 1e-12 else np.zeros(len(rel))
        d = np.linalg.norm(rel - t[:, None] * seg, axis=1)
        k = int(d.argmax())
        if d[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, c)]
    return keep


# ------------------------------------------------------------------ sweeping
def outward(chain, closed=False, start=None, end=None):
    """Per-vertex outward (right-hand) offset direction of a chain with the pavement on its left.
    Scaled at corners so parallel offsets keep their distance (mitre, limited)."""
    p = chain[:, :2]
    d = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    seg = np.column_stack([d[:, 1], -d[:, 0]])
    if closed:
        prev, nxt = np.roll(seg, 1, axis=0), seg
    else:
        prev, nxt = np.vstack([seg[:1], seg]), np.vstack([seg, seg[-1:]])
    out = prev + nxt
    norm = np.maximum(np.hypot(*out.T), 1e-9)
    out /= norm[:, None]
    scale = 1.0 / np.maximum((out * nxt).sum(1), 0.625)     # 1 / cos(half the turning angle), mitre capped at 1.6
    out *= scale[:, None]
    if not closed:
        if start is not None:
            out[0] = start
        if end is not None:
            out[-1] = end
    return out


def chain_length(chain, closed=False):
    d = np.hypot(*np.diff(chain[:, :2], axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)])


def loft(b, coll, mat, row_a, row_b, lod, closed=False, u=None, v=(0.0, 1.0), uv_planar=False, lod_min=0):
    """Quad band between two rows of points. Faces towards travel-direction x (row_b - row_a).

    A band that is also shown at LOD 1 / 2 is emitted again for those levels with fewer stations
    (the masks set by set_decimation), so distant roads cost a fraction of the close-up geometry.
    """
    n = len(row_a)
    if n < 2:
        return
    if u is None:
        u = chain_length(row_a)
    if lod >= 1 and lod_min == 0 and DECIM is not None and len(DECIM[0]) == n and not closed:
        loft(b, coll, mat, row_a, row_b, 0, closed, u, v, uv_planar)
        for level in range(1, lod + 1):
            mask = DECIM[level - 1]
            loft(b, coll, mat, row_a[mask], row_b[mask], level, closed, u[mask], v, uv_planar, lod_min=level)
        return
    verts = np.vstack([row_a, row_b])
    k = np.arange(n if closed else n - 1)
    k1 = (k + 1) % n
    tris = np.concatenate([np.stack([k, k1, k + n], -1), np.stack([k + n, k1, k1 + n], -1)])
    uv = None if uv_planar else np.column_stack([np.concatenate([u, u]), np.concatenate([np.full(n, v[0]), np.full(n, v[1])])])
    b.add(coll, mat, verts, tris, lod, uv, lod_min)


def _crossing(p, q, r, s):
    """Point where the segments p-q and r-s cross (a little beyond their ends counts), or None."""
    d1, d2 = q - p, s - r
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    w = r - p
    t, u = (w[0] * d2[1] - w[1] * d2[0]) / den, (w[0] * d1[1] - w[1] * d1[0]) / den
    return p + d1 * t if -0.02 <= t <= 1.02 and -0.02 <= u <= 1.02 else None


def unfold(chain_xy, row_xy):
    """An offset row of a chain, made to run forwards only: on the inside of a bend tighter than the offset the
    row would run backwards for a few points (a loop), and every face built on it there would be folded over.
    The loop is cut out: its points move to where the row coming in crosses the row going out, the corner of
    the inside of the bend. Where the two do not cross (the fold runs off the end of the chain) such a point
    stays at the one before it. The faces between coinciding points collapse and are dropped on export."""
    step = np.diff(chain_xy, axis=0)
    back = ((np.diff(row_xy, axis=0) * step).sum(1) < 0.0) & ((step * step).sum(1) > 1e-10)
    if not back.any():
        return row_xy
    row, n = row_xy.copy(), len(row_xy)
    k = int(np.argmax(back))
    while k < n - 1:
        if not back[k]:
            k += 1
            continue
        last = k
        while last + 1 < n - 1 and back[last + 1]:
            last += 1
        hit = None                                             # segments k..last run backwards
        for j in range(k - 1, max(k - 7, -1), -1):
            for l in range(last + 1, min(last + 7, n - 1)):
                at = _crossing(row_xy[j], row_xy[j + 1], row_xy[l], row_xy[l + 1])
                if at is not None:
                    hit = (j, l, at)
                    break
            if hit is not None:
                break
        if hit is not None:
            row[hit[0] + 1:hit[1] + 1] = hit[2]
        k = last + 1
    for k in range(int(np.argmax(back)), n - 1):               # whatever is left: hold
        if (row[k + 1] - row[k]) @ step[k] < 0.0:
            row[k + 1] = row[k]
    return row


def sweep(b, coll, chain, out, faces, closed=False):
    """faces: [(o0, h0, o1, h1, material, lod)] in the convention of the module doc (o and h may also be
    per-vertex arrays)."""
    u = chain_length(chain)
    col = lambda v: np.reshape(np.asarray(v, float), (-1, 1))
    for o0, h0, o1, h1, mat, lod in faces:
        a = np.column_stack([unfold(chain[:, :2], chain[:, :2] + out * col(o0)), chain[:, 2] + h0])
        c = np.column_stack([unfold(chain[:, :2], chain[:, :2] + out * col(o1)), chain[:, 2] + h1])
        loft(b, coll, mat, a, c, lod, closed, u, (0.0, float(np.mean(np.hypot(np.subtract(o1, o0), np.subtract(h1, h0))))))


# ------------------------------------------------------------------ edge structures
def bridge_edge(b, coll, chain, out, closed=False):
    """Concrete parapet standing on the deck edge, plus the deck's side face."""
    h, t = G["parapet_height_m"], G["deck_slab_m"]
    sweep(b, "ROAD_BARRIER", chain, out, [(-0.24, h, -0.45, 0.0, "concrete", 1),        # traffic face
                                          (0.0, h, -0.24, h, "concrete", 1)], closed)   # top
    sweep(b, coll, chain, out, [(0.0, -t, 0.0, h, "concrete", 2)], closed)              # outer face + fascia


def median_barrier(b, chain, out, closed=False):
    """Concrete safety barrier (New Jersey shape) on the median side of an at-grade expressway."""
    h = G["barrier_median_height_m"]
    sweep(b, "ROAD_BARRIER", chain, out, [(-0.36, h, -0.44, 0.33, "concrete", 0), (-0.44, 0.33, -0.60, 0.0, "concrete", 0),
                                          (-0.20, h, -0.36, h, "concrete", 1),
                                          (-0.12, 0.33, -0.20, h, "concrete", 1), (0.0, 0.0, -0.12, 0.33, "concrete", 0)], closed)


def guardrail(b, chain, out, closed=False):
    """Steel W-beam on the outer edge of an at-grade expressway (posts are not modelled)."""
    h = G["guardrail_height_m"]
    sweep(b, "ROAD_BARRIER", chain, out, [(-0.34, h, -0.34, h - 0.32, "steel", 1),      # face towards traffic
                                          (-0.28, h - 0.32, -0.28, h, "steel", 0)], closed)


def limit_rate(values, s, rate):
    """values along a chain (distance s), lowered so that they change by at most `rate` per metre."""
    v = np.asarray(values, float)
    return np.minimum(np.minimum.accumulate(v - rate * s) + rate * s, np.minimum.accumulate((v + rate * s)[::-1])[::-1] - rate * s)


def clear_offset(line, chain, out, d):
    """Outward offsets d (per vertex) of a chain, cut back where the offset point would lie closer to the chain's
    own line than d: on the inside of a bend tighter than the offset (a kerb return of 4 m with a 3 m sidewalk
    and its slope behind it) the offset line would otherwise run past the centre of the bend and fold over."""
    d = np.array(np.broadcast_to(np.asarray(d, float), (len(chain),)))
    for _ in range(2):
        big = d > 0.05
        if not big.any():
            break
        dist = shapely.distance(shapely.points(chain[big, :2] + out[big] * d[big, None]), line)
        d[big] = np.where(dist < d[big] - 0.03, dist, d[big])
    return d


def kerb_and_sidewalk(b, chain, out, sidewalk, closed=False, width=None, ramp=None):
    """Kerb and, behind it, a sidewalk (or a verge / raised median island) `width` wide (per vertex; default
    sidewalk_width_m or 0.6 m). ramp (per vertex, 0..1) scales height and width: a run that ends where no kerb
    follows comes down to the pavement over its last metres (a dropped kerb) instead of ending as an open
    section. Returns (outer offset per vertex, height of the outer edge per vertex)."""
    ramp = np.ones(len(chain)) if ramp is None else np.asarray(ramp, float)
    k = G["kerb_height_m"] * ramp
    w = np.full(len(chain), G["sidewalk_width_m"] if sidewalk else 0.6) if width is None else np.asarray(width, float)
    w = w * ramp
    top = np.minimum(w, 0.22)
    faces = [(0.0, k, 0.0, 0.0, "kerb", 1), (top, k, 0.0, k, "kerb", 1)]
    if (w > top + 0.01).any():
        faces.append((w, k + 0.03 * ramp, top, k, "sidewalk" if sidewalk else "verge", 1))
    sweep(b, "ROAD_ACCESSORIES", chain, out, faces, closed)
    return w, k + 0.03 * ramp


def median_fill(b, chain, out, width, closed=False):
    """Paved strip between an expressway's median barrier and the middle of a narrow median (per-vertex width)."""
    sweep(b, "ROAD_BARRIER", chain, out, [(width, 0.02, 0.0, 0.02, "concrete_dark", 1)], closed)


def skirt(b, terrain, chain, out, o_start, h_start, closed=False, lod=1, wall=None, room=None, line=None, clear=None):
    """Earthwork from the edge structure down to the fitted ground: a short slope where the terrain has been
    built up to the road (embankment) or cut down beside it, a retaining wall where the fill is held by one.
    wall: per-vertex flags decided with the terrain fit (srg.earthwork), so wall and terrain agree.
    room: per-vertex free width outward (to the middle of a gap to the next pavement): the slope gets steeper,
    down to a vertical face, rather than run over the next road.
    line: the whole pavement edge this chain is part of: the toe never runs past the inside of its bends
    (clear_offset).
    clear: function (chain, out, offsets) -> offsets cut back to the middle of the free ground between this
    edge and any other pavement (Assembly.clear_of_pavement); it replaces `room`, which is measured along
    single rays and drops to nothing at a run's last vertex beside a junction."""
    o_start = np.broadcast_to(np.asarray(o_start, float), (len(chain),))
    h_start = np.broadcast_to(np.asarray(h_start, float), (len(chain),))
    if clear is not None and len(chain) >= 2:
        # an inside corner of the pavement: the free ground opens within a metre of the corner, long before the
        # next vertex of the chain - without more vertices there the slope would taper over the whole segment
        # and leave a wedge of bare ground
        verge = G["verge_width_m"]
        tight = clear(chain, out, o_start + verge) - o_start < 0.5 * verge
        if tight.any() and not tight.all():
            seg = np.hypot(*np.diff(chain[:, :2], axis=0).T)
            rows = [chain, out, o_start[:, None], h_start[:, None],
                    np.zeros((len(chain), 1)) if wall is None else np.asarray(wall, float)[:, None]]
            data = np.hstack(rows)
            parts = []
            for k in range(len(chain) - 1):
                parts.append(data[k:k + 1])
                f = []
                if tight[k]:
                    f += [d / seg[k] for d in (0.35, 0.8, 1.5) if d < seg[k] - 0.3]
                if tight[k + 1]:
                    f += [1.0 - d / seg[k] for d in (0.35, 0.8, 1.5) if d < seg[k] - 0.3]
                for x in sorted(set(np.round(f, 4))):
                    parts.append(data[k:k + 1] * (1.0 - x) + data[k + 1:k + 2] * x)
            parts.append(data[-1:])
            data = np.vstack(parts)
            chain, out, o_start, h_start = data[:, :3], data[:, 3:5], data[:, 5], data[:, 6]
            wall = None if wall is None else data[:, 7] > 0.5
            room = None
    top = np.column_stack([unfold(chain[:, :2], chain[:, :2] + out * o_start[:, None]), chain[:, 2] + h_start])
    ground = terrain(top[:, :2])
    fill = np.maximum(top[:, 2] - ground, 0.0)
    # a wall where the fit decided one, and wherever the fill is high anyway (a lower road's cut took the
    # embankment away): a slope there would run out over the lower road
    wall = (fill > G["retaining_wall_above_m"]) | (False if wall is None else (np.asarray(wall, bool) & (fill > 0.6)))
    run = np.where(wall, 0.05, G["verge_width_m"] + G["fill_slope"] * fill)
    if clear is not None:
        run = np.where(wall, run, np.maximum(clear(chain, out, o_start + run) - o_start, 0.05))
    elif room is not None:
        run = np.minimum(run, np.maximum(room, 0.05))
    if line is not None:
        run = np.maximum(clear_offset(line, chain, out, o_start + run) - o_start, 0.05)
    toe_xy = unfold(chain[:, :2], chain[:, :2] + out * (o_start + run)[:, None])
    toe = np.column_stack([toe_xy, np.minimum(terrain(toe_xy), top[:, 2]) - 0.4])
    # split into runs of one type so walls and slopes get their own material
    u = chain_length(chain)
    change = np.flatnonzero(np.diff(wall.astype(int)))
    bounds = np.concatenate([[0], change + 1, [len(chain)]])
    for a, c in zip(bounds[:-1], bounds[1:]):
        hi = min(c + 1, len(chain))
        if hi - a < 2:
            continue
        sl = slice(a, hi)
        loft(b, "ROAD_ACCESSORIES", "retaining_wall" if wall[a] else "verge", toe[sl], top[sl], lod, False, u[sl])


def trench_wall(b, ground, chain, out, closed=False):
    """Retaining walls of an open cut (underpass approach): from the road edge up to the ground + parapet, 0.5 m
    thick; its outer face runs down into the ground on the line where the terrain is cut away (srg.earthwork)."""
    outer_xy = chain[:, :2] + out * 0.5
    g = ground(outer_xy)
    top_z = np.maximum(g, chain[:, 2]) + 0.9
    base = chain.copy()
    inner_top = np.column_stack([chain[:, :2], top_z])
    outer_top = np.column_stack([outer_xy, top_z])
    outer_foot = np.column_stack([outer_xy, np.minimum(g, chain[:, 2]) - 0.3])
    u = chain_length(chain)
    loft(b, "ROAD_UNDERPASS", "retaining_wall", inner_top, base, 2, closed, u, (0.0, 4.0))
    loft(b, "ROAD_UNDERPASS", "concrete", outer_top, inner_top, 1, closed, u, (0.0, 0.5))
    loft(b, "ROAD_UNDERPASS", "retaining_wall", outer_foot, outer_top, 2, closed, u, (0.0, 2.0))


def tunnel_edge(b, coll, chain, out, wall_h, closed=False):
    """Maintenance walkway and wall of a tunnel side: light panels below, dark lining above.
    The outside of the tube is never drawn: it is buried (terrain fitted over it, srg.earthwork)."""
    w, p = G["tunnel_walkway_m"], G["tunnel_panel_m"]
    m = R["edge_margin"]["tunnel"]
    sweep(b, coll, chain, out, [(-m, w, -m, 0.0, "concrete", 1), (0.0, w, -m, w, "concrete", 1),
                                (0.0, p, 0.0, w, "tunnel_panel", 2), (0.0, wall_h, 0.0, p, "tunnel_lining", 2)], closed)


def noise_barrier(b, chain, out, base_h, bridge):
    """Sound barrier on an edge: opaque absorbing panels below, transparent panels above, capped."""
    total = G["noise_barrier_height_m"]
    low = 1.0 if bridge else 2.0
    o = -0.05 if bridge else 0.15
    sweep(b, "ROAD_BARRIER", chain, out, [(o, base_h + low, o, base_h, "noise_panel", 1),           # road side
                                          (o + 0.12, base_h, o + 0.12, base_h + low, "noise_panel", 1),
                                          (o + 0.12, base_h + total, o, base_h + total, "steel", 0)])
    mid = np.column_stack([chain[:, :2] + out * (o + 0.06), chain[:, 2]])
    u = chain_length(chain)
    lo, hi = mid.copy(), mid.copy()
    lo[:, 2] += base_h + low
    hi[:, 2] += base_h + total
    loft(b, "ROAD_BARRIER", "glass", lo, hi, 1, False, u, (0.0, total - low))
    # posts every 2 m (H-beams), close-up only
    n_post = int(u[-1] // 2.0)
    if n_post >= 1:
        at = np.linspace(0.0, u[-1], n_post + 1)
        px = np.column_stack([np.interp(at, u, mid[:, k]) for k in range(3)])
        ox = np.column_stack([np.interp(at, u, out[:, k]) for k in range(2)])
        ox /= np.maximum(np.hypot(*ox.T), 1e-9)[:, None]
        along = np.column_stack([-ox[:, 1], ox[:, 0]])
        corners = [(-0.07, -0.06), (0.07, -0.06), (0.07, 0.06), (-0.07, 0.06)]
        ring = np.stack([px[:, :2] + along * ca + ox * co for ca, co in corners], 1)       # (posts, 4, 2)
        verts = np.concatenate([np.dstack([ring, np.broadcast_to((px[:, 2] + base_h)[:, None, None], ring[..., :1].shape)]),
                                np.dstack([ring, np.broadcast_to((px[:, 2] + base_h + total)[:, None, None], ring[..., :1].shape)])], 1)
        base = (np.arange(len(px)) * 8)[:, None, None]
        q = np.array([[k, k + 4, (k + 1) % 4] for k in range(4)] + [[(k + 1) % 4, k + 4, (k + 1) % 4 + 4] for k in range(4)])
        b.add("ROAD_BARRIER", "steel", verts.reshape(-1, 3), (base + q[None]).reshape(-1, 3), 0)


# ------------------------------------------------------------------ decks and vaults along a strip
def _row(m, idx, off, dz):
    """Points at lateral offset `off` (left positive, array or scalar) and height dz relative to the road surface."""
    off = np.broadcast_to(off, idx.shape).astype(float)
    return np.column_stack([m.xy[idx] + m.nrm[idx] * off[:, None], m.z[idx] + m.cross[idx] * off + dz])


def deck_underside(b, coll, m, idx, girder=True):
    """Slab soffit with a box girder below it, between the two deck edges of a strip."""
    t, d, inset, taper = G["deck_slab_m"], G["girder_depth_m"], G["girder_inset_m"], G["girder_taper_m"]
    wl, wr = m.wl[idx], m.wr[idx]
    u = m.s[idx]
    if not girder or float((wl + wr).min()) < 2 * (inset + taper) + 1.0:
        loft(b, coll, "concrete_dark", _row(m, idx, wl, -t), _row(m, idx, -wr, -t), 1, False, u)
        return -t
    rows = [(wl, -t), (wl - inset, -t), (wl - inset - taper, -d), (-(wr - inset - taper), -d), (-(wr - inset), -t), (-wr, -t)]
    pts = [_row(m, idx, o, h) for o, h in rows]
    for row_a, row_b in zip(pts[:-1], pts[1:]):
        loft(b, coll, "concrete_dark", row_a, row_b, 1, False, u)
    for k, sign in ((0, -1), (len(idx) - 1, 1)):            # end diaphragms close the box
        ring = np.vstack([p[k] for p in pts[1:5]])
        tri = np.array([[0, 1, 2], [0, 2, 3]]) if sign > 0 else np.array([[0, 2, 1], [0, 3, 2]])
        b.add(coll, "concrete_dark", ring, tri, 1)
    return -d


ARCH_SEGMENTS = 10          # the same polygon for the tube's arch and the portal's opening


def arch(half):
    """(spring height, rise) of the arch of a bored tunnel over a carriageway of this half width."""
    return G["tunnel_spring_m"], G["tunnel_arch_rise_m"] + 0.12 * (half - 5.0)


def crown(half, bored):
    """Inner height of a tunnel above the road: arch crown (bored) or slab soffit (cut-and-cover box)."""
    spring, rise = arch(half)
    return spring + rise if bored else G["tunnel_wall_m"]


def oriented(verts, tris, facing):
    """Flip triangles whose normal points away from `facing` (one xy or xyz vector, or one per triangle)."""
    tris = np.array(tris, np.int64)
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    f = np.broadcast_to(np.asarray(facing, float), (len(tris), np.shape(facing)[-1]))
    flip = (n[:, :f.shape[1]] * f).sum(1) < 0
    tris[flip] = tris[flip][:, ::-1]
    return tris


def tunnel_vault(b, coll, m, idx, bored):
    """Ceiling of a tunnel strip (arch for bored tunnels, flat slab for boxes) with two lines of lights."""
    wl, wr = m.wl[idx], m.wr[idx]
    u = m.s[idx]
    centre, half = (wl - wr) / 2, (wl + wr) / 2
    if bored:                                    # per station, so the arch matches the portal opening exactly
        (spring, rise), n = arch(half), ARCH_SEGMENTS
        ang = np.linspace(0.0, np.pi, n + 1)
        prof = [(centre + half * np.cos(a), spring + rise * np.sin(a)) for a in ang]
        wall_h = spring
    else:
        wall_h = G["tunnel_wall_m"]
        prof = [(wl, wall_h), (-wr, wall_h)]
    for (o0, h0), (o1, h1) in zip(prof[:-1], prof[1:]):
        loft(b, coll, "tunnel_lining", _row(m, idx, o0, h0), _row(m, idx, o1, h1), 2, False, u)
    for f in (0.45, -0.45):                                 # continuous lines of luminaires
        o = centre + half * f
        h = (spring + rise * np.sqrt(np.maximum(1 - f * f, 0.0)) if bored else np.full(len(idx), wall_h)) - 0.14
        loft(b, "ROAD_LIGHTING", "light", _row(m, idx, o + 0.16, h), _row(m, idx, o - 0.16, h), 1, False, u)
    return wall_h


def tube_box(b, coll, m, idx, crown_h, ground):
    """Outside of a tube where the terrain cannot cover it (a road beside it runs lower than its roof): the roof
    slab and the side walls of a cut-and-cover box, from the roof down into the fitted ground, closed at both
    ends down to the ground. The terrain is cut away exactly over the box (srg.earthwork)."""
    t = G["tunnel_shell_m"]
    if len(idx) < 2:
        return
    u = m.s[idx]
    wl, wr = m.wl[idx] + t, m.wr[idx] + t
    roof_l, roof_r = _row(m, idx, wl, crown_h + t), _row(m, idx, -wr, crown_h + t)
    loft(b, coll, "portal", roof_r, roof_l, 2, False, u)                                  # roof, facing up
    for roof, sign in ((roof_l, 1.0), (roof_r, -1.0)):
        g = ground(roof[:, :2])
        foot, head = roof.copy(), roof.copy()
        foot[:, 2] = np.minimum(g, roof[:, 2]) - 0.3
        head[:, 2] = np.maximum(g + 0.3, roof[:, 2])            # where the hill stands higher, the wall holds it
        v = np.vstack([foot, head])
        n = len(idx)
        k = np.arange(n - 1)
        tris = np.concatenate([np.stack([k, k + 1, k + n + 1], -1), np.stack([k, k + n + 1, k + n], -1)])
        facing = np.column_stack([m.nrm[idx] * sign, np.zeros(n)])
        tris = oriented(v, tris, np.vstack([facing[:-1], facing[:-1]]))
        b.add(coll, "portal", v, tris, 2)
        if (head[:, 2] > roof[:, 2] + 0.01).any():               # its inner face above the roof
            b.add(coll, "portal", v, tris[:, ::-1], 2)
    for j, sign in ((0, -1.0), (-1, 1.0)):                                                   # end walls
        top_l, top_r = roof_l[j], roof_r[j]
        gl, gr = ground(top_l[None, :2])[0], ground(top_r[None, :2])[0]
        quad = np.array([np.r_[top_l[:2], min(gl, top_l[2]) - 0.3], np.r_[top_l[:2], max(top_l[2], gl + 0.3)],
                         np.r_[top_r[:2], max(top_r[2], gr + 0.3)], np.r_[top_r[:2], min(gr, top_r[2]) - 0.3]])
        b.add(coll, "portal", quad, oriented(quad, [[0, 1, 2], [0, 2, 3]], np.r_[m.tan[idx[j]] * sign, 0.0]), 2)


# ------------------------------------------------------------------ discrete structures
def _box(centre, ax_u, ax_v, hu_bottom, hv_bottom, hu_top, hv_top, z0, z1):
    """Hexahedron (possibly tapering) around `centre`: 8 verts, 12 tris with outward normals, flat faces."""
    def ring(hu, hv, z):
        return np.array([np.r_[centre + su * hu * ax_u + sv * hv * ax_v, z] for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    lo, hi = ring(hu_bottom, hv_bottom, z0), ring(hu_top, hv_top, z1)
    verts, tris = [], []
    for k in range(4):                                      # sides
        j = (k + 1) % 4
        base = len(verts)
        verts += [lo[k], lo[j], hi[j], hi[k]]
        tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    base = len(verts)
    verts += list(hi)
    tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    base = len(verts)
    verts += list(lo)
    tris += [[base, base + 2, base + 1], [base, base + 3, base + 2]]
    return np.array(verts), np.array(tris)


def _cylinder(centre, radius, z0, z1, sides):
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = centre + radius * np.column_stack([np.cos(a), np.sin(a)])
    verts = np.vstack([np.column_stack([ring, np.full(sides, z0)]), np.column_stack([ring, np.full(sides, z1)])])
    k = np.arange(sides)
    j = (k + 1) % sides
    return verts, np.concatenate([np.stack([k, j, j + sides], -1), np.stack([k, j + sides, k + sides], -1)])


def pier(b, centre, tangent, width, soffit_z, ground_z, cross=0.0):
    """One pier: column(s) and a cap beam. Type by deck width (single column / wall column / two-column bent).
    soffit_z is the underside of the deck above the pier centre; the cap beam is tilted with the deck's cross
    slope so it bears on the soffit over its whole width."""
    cap_h = G["pier_cap_height_m"]
    if soffit_z - ground_z < G["pier_min_height_m"]:
        return False
    across = np.array([-tangent[1], tangent[0]])
    cap_top, cap_bottom, base = soffit_z, soffit_z - cap_h, ground_z - 1.0
    cap_w = max(0.72 * width, 2.4)
    v, t = _box(centre, across, tangent, cap_w * 0.30, 0.95, cap_w / 2, 1.05, cap_bottom, cap_top)
    v[:, 2] += cross * ((v[:, :2] - centre) @ across)
    b.add("ROAD_PIER", "concrete", v, t, 1)
    if width < 10.0:
        columns = [(centre, 0.95)]
    elif width < 16.0:
        v, t = _box(centre, across, tangent, width * 0.16, 0.9, width * 0.16, 0.9, base,
                    cap_bottom + abs(cross) * width * 0.16 + 0.05)          # its top stays inside the tilted cap
        b.add("ROAD_PIER", "concrete", v, t, 2)
        columns = []
    else:
        columns = [(centre + across * side * width * 0.27, 0.9) for side in (-1, 1)]
    for c, radius in columns:                               # round columns: 14 sides close up, 6 further away
        top = cap_bottom + cross * float((c - centre) @ across) + 0.05
        v, t = _cylinder(c, radius, base, top, 14)
        b.add("ROAD_PIER", "concrete", v, t, 0)
        v, t = _cylinder(c, radius, base, top, 6)
        b.add("ROAD_PIER", "concrete", v, t, 2, lod_min=1)
    return True


def abutment(b, m, st_idx, direction, soffit_dz, ground):
    """Abutment wall under the end of a deck, facing the approach (direction = +1 / -1 along travel)."""
    idx = np.array([st_idx])
    wl, wr = m.wl[st_idx], m.wr[st_idx]
    top_l, top_r = _row(m, idx, wl, soffit_dz)[0], _row(m, idx, -wr, soffit_dz)[0]
    z0 = min(ground(np.array([top_l[:2], top_r[:2]])).min(), top_l[2]) - 0.6
    if min(top_l[2], top_r[2]) - z0 < 0.8:
        return
    back = m.tan[st_idx] * (-1.8 * direction)
    quad = lambda a, c: np.array([a, c, np.r_[c[:2], z0], np.r_[a[:2], z0]])
    front = quad(top_l, top_r)
    rear = front.copy()
    rear[:, :2] += back
    order = [0, 1, 2, 0, 2, 3] if direction > 0 else [0, 2, 1, 0, 3, 2]
    b.add("ROAD_ELEVATED", "concrete", front, np.array(order).reshape(-1, 3), 1)
    for a, c in ((0, 3), (1, 2)):                           # the two side faces
        side = np.array([front[a], rear[a], rear[c], front[c]])
        flip = (a == 0) == (direction > 0)
        b.add("ROAD_ELEVATED", "concrete", side, np.array([[0, 1, 2], [0, 2, 3]] if flip else [[0, 2, 1], [0, 3, 2]]), 1)


def opening(wl, wr, bored):
    """Outline (offset, height) of a tunnel's inside cross-section, from the left road edge over the top to the right."""
    if not bored:
        h = G["tunnel_wall_m"]
        return [(wl, 0.0), (wl, h), (-wr, h), (-wr, 0.0)]
    centre, half = (wl - wr) / 2, (wl + wr) / 2
    spring, rise = arch(half)
    ang = np.linspace(0.0, np.pi, ARCH_SEGMENTS + 1)
    return [(wl, 0.0)] + [(centre + half * np.cos(a), spring + rise * np.sin(a)) for a in ang] + [(-wr, 0.0)]


def _section_frame(m, st_idx, toward):
    """(o, h, depth) -> xyz at a station: o = offset (left +), h above the road edge level, depth along toward."""
    p0, nrm, z0, cr = m.xy[st_idx], m.nrm[st_idx], m.z[st_idx], m.cross[st_idx]
    wl, wr = float(m.wl[st_idx]), float(m.wr[st_idx])
    return lambda o, h, depth=0.0: np.column_stack([p0[0] + nrm[0] * o + toward[0] * depth,
                                                    p0[1] + nrm[1] * o + toward[1] * depth,
                                                    z0 + cr * np.clip(o, -wr, wl) + h])


def _tri_polygon(poly):
    """Constrained Delaunay triangles of a polygon in its own 2-D frame: (points (k, 2), tris)."""
    if not poly.is_valid:
        poly = shapely.make_valid(poly)
    tri = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    if not len(tri):
        return np.zeros((0, 2)), np.zeros((0, 3), np.int64)
    xy = shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3]
    u, v = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    xy = xy[np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) > 1e-6]
    pts, inverse = np.unique(np.round(xy.reshape(-1, 2), 4), axis=0, return_inverse=True)
    return pts, inverse.reshape(-1, 3).astype(np.int64)


def portal(b, coll, m, st_idx, out_dir, bored, ext_l, ext_r):
    """Tunnel portal head wall (face wall type): a 1 m thick wall across the cut, from below the road to the coping,
    with the tunnel's own cross-section cut out of it, placed square to the road at the first station of the tube.

    ext_l / ext_r: how far the wall reaches beside the road axis (left / right); shortened where a twin tube's
    portal stands next to this one so the two walls meet instead of overlapping. Wing walls, the apron in front
    and the backfill behind are built by srg.earthwork, which also cuts the terrain to fit them.
    """
    wl, wr = float(m.wl[st_idx]), float(m.wr[st_idx])
    t = m.tan[st_idx] * out_dir
    top = crown((wl + wr) / 2, bored) + G["portal_above_m"]
    hole = opening(wl, wr, bored)
    outer = [(ext_l, -0.6), (ext_l, top), (-ext_r, top), (-ext_r, -0.6)]
    face = Polygon(outer + [(-wr, -0.6), (-wr, 0.0)] + hole[::-1][1:-1] + [(wl, 0.0), (wl, -0.6)])
    pts, tris = _tri_polygon(face)
    if not len(tris):
        return
    to3d = _section_frame(m, st_idx, t)
    verts = to3d(pts[:, 0], pts[:, 1])
    b.add(coll, "portal", verts, oriented(verts, tris, t), 2)                    # faces out of the tunnel
    # the wall's thickness: its two outer ends and its top (coping), 1 m back into the hill
    o_arr, h_arr = np.array([o for o, _ in outer]), np.array([h for _, h in outer])
    front, rear = to3d(o_arr, h_arr), to3d(o_arr, h_arr, -1.0)
    nrm = np.r_[m.nrm[st_idx], 0.0]
    for k, facing in ((0, nrm), (1, np.array([0.0, 0.0, 1.0])), (2, -nrm)):
        quad = np.array([front[k], front[k + 1], rear[k + 1], rear[k]])
        b.add(coll, "portal", quad, oriented(quad, [[0, 1, 2], [0, 2, 3]], facing), 1)


def wing_wall(b, coll, back, front, top, base_front, base_back):
    """A wing wall of a portal: a solid wall between two plan lines (back = earth side, front = road side),
    its top following the cut slope it retains. back / front (n, 2); top, base_front, base_back (n,)."""
    n = len(back)
    if n < 2:
        return
    k = np.arange(n - 1)
    band = np.concatenate([np.stack([k, k + 1, k + n + 1], -1), np.stack([k, k + n + 1, k + n], -1)])
    out_front = np.column_stack([front - back, np.zeros(n)])
    for line, lo, facing in ((front, base_front, out_front), (back, base_back, -out_front)):
        v = np.vstack([np.column_stack([line, lo]), np.column_stack([line, top])])
        f = np.vstack([facing[:-1], facing[:-1]])
        b.add(coll, "portal", v, oriented(v, band, f), 1)
    v = np.vstack([np.column_stack([front, top]), np.column_stack([back, top])])
    b.add(coll, "portal", v, oriented(v, band, [0.0, 0.0, 1.0]), 1)                 # coping
    end = np.array([np.r_[front[-1], base_front[-1]], np.r_[back[-1], base_back[-1]], np.r_[back[-1], top[-1]],
                    np.r_[front[-1], top[-1]]])
    b.add(coll, "portal", end, oriented(end, [[0, 1, 2], [0, 2, 3]], np.r_[back[-1] - back[-2], 0.0]), 1)


def bulkhead(b, coll, m, st_idx, ceiling):
    """Where a bored (arched) tube runs into a junction section with a flat ceiling at `ceiling`, the two
    cross-sections differ: this wall closes the difference (the crown above the flat ceiling, and the corners
    beside the arch below it), so neither section can be seen through."""
    wl, wr = float(m.wl[st_idx]), float(m.wr[st_idx])
    rect = Polygon([(-wr, 0.0), (wl, 0.0), (wl, ceiling), (-wr, ceiling)])
    archway = Polygon(opening(wl, wr, True))
    diff = shapely.symmetric_difference(rect, archway)
    pts, tris = _tri_polygon(diff)
    if not len(tris):
        return
    verts = _section_frame(m, st_idx, m.tan[st_idx])(pts[:, 0], pts[:, 1])
    b.add(coll, "tunnel_lining", verts, tris, 2)
    b.add(coll, "tunnel_lining", verts, tris[:, ::-1], 2)


def tunnel_equipment(b, m, i, bored, wall_h):
    """Safety and ventilation equipment inside a tunnel (close-up detail): hydrant cabinets on the right
    wall, lit escape-route signs on the left wall, and pairs of jet fans under the crown of bored tunnels."""
    a, c = m.ptr[i], m.ptr[i + 1]
    s, length = m.s[a:c], m.s[c - 1]
    if length < 60.0:
        return 0

    def at(dist):
        f = lambda arr: np.interp(dist, s, arr)
        tan = np.array([f(m.tan[a:c, 0]), f(m.tan[a:c, 1])])
        tan /= max(np.hypot(*tan), 1e-9)
        return np.array([f(m.xy[a:c, 0]), f(m.xy[a:c, 1])]), tan, np.array([-tan[1], tan[0]]), f(m.z[a:c]), f(m.wl[a:c]), f(m.wr[a:c])
    count = 0
    for dist in np.arange(25.0, length - 10.0, 50.0):
        xy, tan, nrm, z, wl, wr = at(dist)
        v, t = _box(xy - nrm * (wr - 0.14), tan, nrm, 0.40, 0.13, 0.40, 0.13, z + 1.05, z + 2.05)
        b.add("ROAD_ACCESSORIES", "equipment_red", v, t, 0)
        xy, tan, nrm, z, wl, wr = at(min(dist + 25.0, length - 5.0))
        v, t = _box(xy + nrm * (wl - 0.06), tan, nrm, 0.45, 0.05, 0.45, 0.05, z + 2.3, z + 2.7)
        b.add("ROAD_LIGHTING", "exit_sign", v, t, 0)
        count += 2
    if bored and length > 400.0:
        crown = G["tunnel_spring_m"] + G["tunnel_arch_rise_m"]
        for dist in np.arange(120.0, length - 100.0, 180.0):
            xy, tan, nrm, z, wl, wr = at(dist)
            centre = xy + nrm * (wl - wr) / 2
            for side in (-1.3, 1.3):
                ring = np.linspace(0, 2 * np.pi, 10, endpoint=False)
                c0 = centre + nrm * side
                pts = []
                for along in (-2.2, 2.2):
                    for ang in ring:
                        p = c0 + tan * along + nrm * 0.55 * np.cos(ang)
                        pts.append([p[0], p[1], z + crown - 1.15 + 0.55 * np.sin(ang)])
                k = np.arange(10)
                j = (k + 1) % 10
                tri = np.concatenate([np.stack([k, k + 10, j], -1), np.stack([j, k + 10, j + 10], -1)])
                b.add("ROAD_ACCESSORIES", "steel", np.array(pts), tri, 0)
                count += 1
    return count


# ------------------------------------------------------------------ markings
def strip_z(m, i, s, off):
    """Height of edge i's close-up strip surface at (s along the edge, offset to the left): exactly on its
    triangles (each quad between two stations is split from the right corner ahead to the left corner behind,
    see loft), so a marking at a constant lift never dips into a warped quad."""
    a, c = m.ptr[i], m.ptr[i + 1]
    s_all = m.s[a:c]
    k = np.clip(np.searchsorted(s_all, s, side="right") - 1, 0, c - a - 2) + a
    t = np.clip((s - m.s[k]) / np.maximum(m.s[k + 1] - m.s[k], 1e-9), 0.0, 1.0)
    wl, wr = m.wl[k] + (m.wl[k + 1] - m.wl[k]) * t, m.wr[k] + (m.wr[k + 1] - m.wr[k]) * t
    u = np.clip((off + wr) / np.maximum(wl + wr, 1e-9), 0.0, 1.0)            # 0 at the right edge, 1 at the left
    zr0, zl0 = m.z[k] - m.cross[k] * m.wr[k], m.z[k] + m.cross[k] * m.wl[k]
    zr1, zl1 = m.z[k + 1] - m.cross[k + 1] * m.wr[k + 1], m.z[k + 1] + m.cross[k + 1] * m.wl[k + 1]
    return np.where(t + u <= 1.0, zr0 + t * (zr1 - zr0) + u * (zl0 - zr0),
                    zl1 + (1 - t) * (zl0 - zl1) + (1 - u) * (zr1 - zl1))


def line_strip(b, m, i, k0, k1, off_fn, width, mat, lod, dash=None, keep=None, surface=None, clip=None, solid=()):
    """A painted line on edge i between stations k0..k1 at lateral offset off_fn(station indices).

    dash = (painted, gap) or None for solid. keep(xy) -> bool array can drop samples (inside another road).
    surface(xy) -> z overrides the edge's own plane (used inside junction patches).
    clip = (s_min, s_max) limits the line along the edge (it stops at a stop line / crosswalk);
    solid = [(s0, s1)] ranges where a dashed line is drawn solid (no lane changes before a junction).
    """
    a = m.ptr[i]
    idx = np.arange(a + k0, a + k1 + 1)
    if len(idx) < 2:
        return
    s = m.s[idx]
    lo, hi = (s[0], s[-1]) if clip is None else (max(s[0], clip[0]), min(s[-1], clip[1]))
    if hi - lo < 0.5:
        return
    if dash is None:
        runs = [(lo, hi)]
    else:
        # the dash pattern is fixed to the edge's own distance, so a dash cut by the end of this range (a strip
        # meeting a junction surface) is completed by the range that follows
        start = np.arange(np.floor(lo / sum(dash)) * sum(dash), hi - 0.3, sum(dash))
        runs = [(max(x, lo), min(x + dash[0], hi)) for x in start if min(x + dash[0], hi) - max(x, lo) >= 0.3]
        for a0, a1 in solid:
            a0, a1 = max(a0, lo), min(a1, hi)
            if a1 - a0 >= 0.5:
                runs = [r for r in runs if r[1] <= a0 or r[0] >= a1] + [(a0, a1)]
    off_all = off_fn(idx)
    lift = G["marking_lift_m"]
    V, T = [], []
    count = 0
    far = []                                                # (left row, right row) pieces of the middle-distance copy

    def quads(L, R):
        nonlocal count
        for j in range(len(L) - 1):
            V.extend([L[j], R[j], L[j + 1], R[j + 1]])
            T.extend([[count, count + 1, count + 3], [count, count + 3, count + 2]])
            count += 4
    for s0, s1 in runs:
        if surface is not None:                             # on a junction patch: follow its facets closely
            inner = np.arange(s0 + 2.0, s1 - 0.5, 2.0)
        else:
            inner = s[(s > s0 + 0.05) & (s < s1 - 0.05)] if dash is None or s1 - s0 > 4.0 else np.zeros(0)
        at = np.concatenate([[s0], inner, [s1]])
        px = np.column_stack([np.interp(at, s, m.xy[idx, 0]), np.interp(at, s, m.xy[idx, 1])])
        nr = np.column_stack([np.interp(at, s, m.nrm[idx, 0]), np.interp(at, s, m.nrm[idx, 1])])
        off = np.interp(at, s, off_all)
        left = np.column_stack([px + nr * (off + width / 2)[:, None], strip_z(m, i, at, off + width / 2) + lift])
        right = np.column_stack([px + nr * (off - width / 2)[:, None], strip_z(m, i, at, off - width / 2) + lift])
        if surface is not None:
            left[:, 2], right[:, 2] = surface(left[:, :2]) + lift + 0.015, surface(right[:, :2]) + lift + 0.015
        ok = np.ones(len(at), bool) if keep is None else keep(px + nr * off[:, None])
        if surface is None:
            for j in range(len(at) - 1):
                if ok[j] and ok[j + 1]:
                    quads(left[j:j + 2], right[j:j + 2])
            continue
        # on a junction surface the line was sampled every 2 m; each unbroken stretch keeps only the samples the
        # surface needs (1.2 cm), and a solid line gets a coarser copy for the middle distance
        cut = np.flatnonzero(np.diff(ok.astype(np.int8))) + 1
        for a0, a1 in zip(np.r_[0, cut], np.r_[cut, len(ok)]):
            if not ok[a0] or a1 - a0 < 2:
                continue
            L, R = left[a0:a1], right[a0:a1]
            centre = (L + R) / 2
            fine = simplify(centre, 0.012)
            quads(L[fine], R[fine])
            if lod >= 1:
                coarse = simplify(centre, G["lod1_tolerance_m"])
                far.append((L[coarse] + [0.0, 0.0, 0.03], R[coarse] + [0.0, 0.0, 0.03]))
    if V:
        V = np.array(V)
        b.add("ROAD_MARKINGS", mat, V, np.array(T), lod if surface is None else 0)
        b.marks.append(((V[0::4] + V[1::4] + V[2::4] + V[3::4]) / 4).astype(np.float32))
    if far:
        V, T, count = [], [], 0
        for L, R in far:
            quads(L, R)
        b.add("ROAD_MARKINGS", mat, np.array(V), np.array(T), lod, lod_min=1)


def lane_edges(m, i):
    """Lateral offsets (functions of station indices) of the left and right edge lines of edge i."""
    e = m.net.edges[i]
    scale = lambda idx: (m.wl[idx] + m.wr[idx]) / (2 * e["half_width"])          # follows width tapers
    left = lambda idx: m.wl[idx] - (e["margin"] + e["shoulder_l"]) * scale(idx)
    right = lambda idx: -(m.wr[idx] - (e["margin"] + e["shoulder_r"]) * scale(idx))
    return left, right


def edge_xy(m, i, s, off):
    """Map coordinates of points given in edge i's frame: s along the edge, offset to the left of it."""
    a, c = m.ptr[i], m.ptr[i + 1]
    f = lambda arr: np.interp(s, m.s[a:c], arr)
    return np.column_stack([f(m.xy[a:c, 0]) + f(m.nrm[a:c, 0]) * off, f(m.xy[a:c, 1]) + f(m.nrm[a:c, 1]) * off])


def to_map(m, i, shape):
    """Polygons of edge i's frame (s, offset) as polygons in map coordinates (outline divided to 1 m, so it
    follows a curved edge)."""
    out = []
    for part in shapely.get_parts(shape):
        if part.geom_type != "Polygon" or part.area < 1e-4:
            continue
        ring = shapely.get_coordinates(shapely.segmentize(part.exterior, 1.0))
        poly = Polygon(edge_xy(m, i, ring[:, 0], ring[:, 1]))
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            out.append(poly)
    return out


def lane_lines(b, m, i, k0, k1, keep=None, surface=None, lod_solid=1, ends=(None, None), keep_edge=None):
    """All longitudinal markings of edge i over stations k0..k1.

    ends: per end of the edge (start, finish) None, or the approach to a crossing there (junction_plan):
    {"clip": s where all lines stop, "solid": s range of solid lane lines or None, "inbound": lines of the
    lanes that run into the junction (two-way roads: the right half of the travel direction) turn solid there}.
    keep / keep_edge: sample filters for the lane lines / for the two edge lines (default: keep).
    """
    e = m.net.edges[i]
    width = G["line_width_expressway_m"] if e["expressway"] else G["line_width_m"]
    dash = tuple(G["dash_expressway_m"] if e["expressway"] else G["dash_urban_m"])
    left, right = lane_edges(m, i)
    start, finish = ends
    clip = (start["clip"] if start else -np.inf, finish["clip"] if finish else np.inf)
    if clip[1] - clip[0] < 6.0:                     # only a stub left between two junction mouths
        return
    args = dict(keep=keep, surface=surface, clip=clip)
    edge_args = dict(args, keep=keep_edge or keep)

    def solid(j):
        """Solid ranges of lane line j (1..lanes-1, counted from the left edge)."""
        out = []
        for end, cfg in ((0, start), (1, finish)):
            if cfg is None or not cfg["inbound"] or not cfg.get("solid"):
                continue
            if e["oneway"] or (end == 1 and j > e["lanes"] // 2) or (end == 0 and j < e["lanes"] // 2):
                out.append(cfg["solid"])
        return out
    if e["oneway"]:
        line_strip(b, m, i, k0, k1, left, width, "marking_yellow", lod_solid, **edge_args)
        line_strip(b, m, i, k0, k1, right, width, "marking_white", lod_solid, **edge_args)
        for j in range(1, e["lanes"]):
            f = j / e["lanes"]
            line_strip(b, m, i, k0, k1, lambda idx, f=f: left(idx) + (right(idx) - left(idx)) * f, width, "marking_white", 0, dash,
                       solid=solid(j), **args)
    else:
        line_strip(b, m, i, k0, k1, left, width, "marking_white", lod_solid, **edge_args)
        line_strip(b, m, i, k0, k1, right, width, "marking_white", lod_solid, **edge_args)
        centre = e["lanes"] // 2
        for j in range(1, e["lanes"]):
            f = j / e["lanes"]
            mid = lambda idx, f=f: left(idx) + (right(idx) - left(idx)) * f
            if j == centre:
                for d in (0.11, -0.11):
                    line_strip(b, m, i, k0, k1, lambda idx, d=d: mid(idx) + d, 0.12, "marking_yellow", lod_solid, **args)
            else:
                line_strip(b, m, i, k0, k1, mid, width, "marking_white", 0, dash, solid=solid(j), **args)


def arrow(moves, length, reach=None):
    """Lane arrow as a polygon in (u along travel, v to the left), base at u = 0: the union of a straight
    arrow and / or left / right turn arrows ('S', 'L', 'R'), narrowed to stay within `reach` of the lane's
    centre line."""
    w, head_l, head_w = 0.18, 1.4, 0.65
    parts = []
    for mv in moves:
        if mv == "S":
            path = [(0.0, 0.0), (length - head_l, 0.0)]
            tip, d = np.array([length, 0.0]), np.array([1.0, 0.0])
        else:
            side = 1.0 if mv == "L" else -1.0
            bend = length - head_l - 1.6
            path = [(0.0, 0.0), (bend, 0.0), (bend + 0.9, side * 0.9)]
            d = np.array([0.9, side * 0.9]) / np.hypot(0.9, 0.9)
            tip = np.array(path[-1]) + d * head_l
        parts.append(shapely.LineString(path).buffer(w / 2, cap_style="flat", join_style="mitre"))
        base = np.array(path[-1])
        nrm = np.array([-d[1], d[0]])
        parts.append(Polygon([base + nrm * head_w / 2, tip, base - nrm * head_w / 2]))
    shape = shapely.unary_union(parts)
    if reach is not None:
        v = np.abs(shapely.get_coordinates(shape)[:, 1]).max()
        if v > reach > 0:
            shape = shapely.affinity.scale(shape, 1.0, reach / v, origin=(0, 0))
    return shape


def paint(b, m, i, shapes, mat="marking_white", lod=0):
    """Road markings given as polygons in edge i's own frame (x = distance s along the edge, y = offset to the
    left of it), laid on the strip's surface."""
    a, c = m.ptr[i], m.ptr[i + 1]
    s_all = m.s[a:c]
    V, T = [], []
    for poly in shapes:
        for part in shapely.get_parts(poly):
            if part.geom_type != "Polygon" or part.area < 1e-4:
                continue
            tri = shapely.get_parts(shapely.constrained_delaunay_triangles(part))
            if not len(tri):
                continue
            st = shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
            s, off = st[:, 0], st[:, 1]
            f = lambda arr: np.interp(s, s_all, arr)
            nx, ny = f(m.nrm[a:c, 0]), f(m.nrm[a:c, 1])
            xy = np.column_stack([f(m.xy[a:c, 0]) + nx * off, f(m.xy[a:c, 1]) + ny * off])
            z = strip_z(m, i, s, off) + G["marking_lift_m"]
            tri_xy = xy.reshape(-1, 3, 2)
            u, v = tri_xy[:, 1] - tri_xy[:, 0], tri_xy[:, 2] - tri_xy[:, 0]
            flip = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) < 0
            t = np.arange(len(xy)).reshape(-1, 3) + sum(len(v_) for v_ in V)
            t[flip] = t[flip][:, ::-1]
            V.append(np.column_stack([xy, z]))
            T.append(t)
    if V:
        V = np.vstack(V)
        b.add("ROAD_MARKINGS", mat, V, np.vstack(T), lod)
        T_all = np.vstack(T)
        b.marks.append(V[T_all].mean(1).astype(np.float32))


def paint_xy(b, shapes, surface, mat="marking_white", lod=0):
    """Road markings given as polygons in map coordinates, laid on a junction surface (surface: xy -> z).

    The surface is faceted, so close up the paint is divided to marking_step_m: a crosswalk bar reaching
    across two carriageways would otherwise be two long triangles that follow the surface at their corners
    only and dip into it in between. Markings also shown at the middle distance (lod 1) get an undivided
    copy there, lifted a little more. Returns the centres of the painted triangles (close-up copy), for the
    marking checks."""
    def build(polys, lift):
        V, T = [], []
        for poly in polys:
            for part in shapely.get_parts(poly):
                if part.geom_type != "Polygon" or part.area < 1e-4:
                    continue
                tri = shapely.get_parts(shapely.constrained_delaunay_triangles(part))
                if not len(tri):
                    continue
                xy = shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
                tri_xy = xy.reshape(-1, 3, 2)
                u, v = tri_xy[:, 1] - tri_xy[:, 0], tri_xy[:, 2] - tri_xy[:, 0]
                flip = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) < 0
                t = np.arange(len(xy)).reshape(-1, 3) + sum(len(v_) for v_ in V)
                t[flip] = t[flip][:, ::-1]
                V.append(np.column_stack([xy, surface(xy) + lift]))
                T.append(t)
        return (np.vstack(V), np.vstack(T)) if V else (None, None)

    def divided(poly):
        """The polygon cut into slabs of marking_step_m across its longer extent (the triangulation of a
        polygon ignores points added along straight sides, so the pieces are triangulated one by one) - if the
        surface under it is not flat: where its own triangles, laid on their corners, would leave the surface
        by more than 1.2 cm at a side's middle or at a centre."""
        step = G["marking_step_m"]
        x0, y0, x1, y1 = poly.bounds
        if max(x1 - x0, y1 - y0) <= 1.5 * step:
            return [poly]
        tri = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        if len(tri):
            c = shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3]
            zc = surface(c.reshape(-1, 2)).reshape(-1, 3)
            probes = np.concatenate([(c + np.roll(c, -1, axis=1)) / 2, c.mean(1, keepdims=True)], axis=1)   # (t, 4, 2)
            flat = np.concatenate([(zc + np.roll(zc, -1, axis=1)) / 2, zc.mean(1, keepdims=True)], axis=1)
            if np.abs(surface(probes.reshape(-1, 2)).reshape(-1, 4) - flat).max() <= 0.012:
                return [poly]
        if x1 - x0 >= y1 - y0:
            cuts = np.arange(x0, x1, step)
            slabs = shapely.box(cuts, y0 - 1.0, cuts + step, y1 + 1.0)
        else:
            cuts = np.arange(y0, y1, step)
            slabs = shapely.box(x0 - 1.0, cuts, x1 + 1.0, cuts + step)
        return [g for g in shapely.intersection(poly, slabs) if not g.is_empty]

    shapes = [g for g in shapes if not g.is_empty]
    V, T = build([piece for g in shapes for piece in divided(g)], G["marking_lift_m"] + 0.015)
    if V is None:
        return np.zeros((0, 3), np.float32)
    b.add("ROAD_MARKINGS", mat, V, T, 0)
    if lod >= 1:
        V_far, T_far = build(shapes, G["marking_lift_m"] + 0.05)
        b.add("ROAD_MARKINGS", mat, V_far, T_far, lod, lod_min=1)
    centres = V[T].mean(1).astype(np.float32)
    b.marks.append(centres)
    return centres
