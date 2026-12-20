"""Road surface: per-station cross-sections, junction zones, strips and patches.

A road edge is a ribbon around its centreline. Away from junctions the ribbon is
meshed as a regular strip. At a junction (a ramp leaving a carriageway, an intersection)
the roads' pieces near the node are replaced by ONE surface: the union of their footprints
and of the kerb returns between neighbouring roads (corner_fills), reaching along each road
as far as it overlaps another one. Its outline meets every strip along the strip's end
line, so there is a single surface with a single outline: no doubled pavement, no gaps,
and kerbs, barriers and deck edges simply follow that outline. It is meshed by a refined
constrained Delaunay triangulation (triangulate).

Conventions: station normal `nrm` points LEFT of the direction of travel; offsets
are positive to the left; `cross` is the cross slope (left side higher when > 0).
"""
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from .config import R
from .structures import simplify, unfold

G = R["geometry"]


class Model:
    """Everything known per station. Built by prepare()."""

    def __init__(self, net, st, z, info):
        self.net, self.st, self.z, self.info = net, st, z, info
        self.ptr, self.xy, self.s, self.nrm, self.tan = st["ptr"], st["xy"], st["s"], st["nrm"], st["tan"]
        n = np.diff(self.ptr)
        rep = lambda key, dtype=float: np.repeat(np.array([e[key] for e in net.edges], dtype), n)
        self.struct = rep("struct", object)
        self.wl, self.wr = rep("half_width"), rep("half_width")
        self.oneway = rep("oneway", bool)
        self.cross = np.zeros(len(self.xy))

    def rng(self, i):
        return self.ptr[i], self.ptr[i + 1]

    def left(self, idx):
        return np.column_stack([self.edge_l[idx], self.z[idx] + self.cross[idx] * self.wl[idx]])

    def right(self, idx):
        return np.column_stack([self.edge_r[idx], self.z[idx] - self.cross[idx] * self.wr[idx]])

    def edges(self, grow=0.0):
        """The two pavement edges, per station: the centreline offset by the half-widths (+ grow) - and made
        to run forwards only. On the inside of a bend tighter than the half-width (alleys are mapped with
        corners of a few metres) the plain offset runs backwards for a station or two; a strip, a footprint
        or a kerb built on it would be folded over there. Such an edge point stays at the one before it: the
        inside of the bend is a corner."""
        left = self.xy + self.nrm * (self.wl + grow)[:, None]
        right = self.xy - self.nrm * (self.wr + grow)[:, None]
        for i in range(len(self.ptr) - 1):
            a, b = self.ptr[i], self.ptr[i + 1]
            left[a:b], right[a:b] = unfold(self.xy[a:b], left[a:b]), unfold(self.xy[a:b], right[a:b])
        return left, right


def prepare(net, st, z, info):
    """Widths (tapered where a road continues with a different width) and cross slopes."""
    m = Model(net, st, z, info)
    partners = st["partners"]
    # width taper where a road continues (also through a junction): both pieces meet at the mean width
    for (i, end), (j, end_j) in partners.items():
        if partners.get((j, end_j)) != (i, end):
            continue
        hi, hj = net.edges[i]["half_width"], net.edges[j]["half_width"]
        if abs(hi - hj) < 1e-6:
            continue
        a, b = m.rng(i)
        dist = m.s[a:b] if end == 0 else m.s[b - 1] - m.s[a:b]
        reach = min(G["width_taper_m"], (m.s[b - 1] - m.s[a]) / 2)
        f = np.clip(1.0 - dist / max(reach, 1e-6), 0.0, 1.0) * 0.5          # 0.5 at the node, 0 beyond the taper
        m.wl[a:b] += f * (hj - hi)
        m.wr[a:b] += f * (hj - hi)
    match_branches(m)
    separate_neighbours(m)
    fit_to_buildings(m)
    # cross slope: one-way carriageways drain to the outside and bank into curves; two-way roads are flat
    for i, e in enumerate(net.edges):
        if not e["oneway"]:
            continue
        a, b = m.rng(i)
        raw = np.clip(G["crossfall"] - G["superelevation_gain"] * st["curv"][a:b], -G["superelevation_max"], G["superelevation_max"])
        if b - a > 2:                                   # smooth over ~25 m so the surface does not twist abruptly
            s = m.s[a:b]
            w = np.exp(-0.5 * ((s[:, None] - s[None, :]) / 12.0) ** 2)
            raw = (w * raw[None, :]).sum(1) / w.sum(1)
        m.cross[a:b] = raw
    # one cross slope per node (mean of the roads meeting there), blended in over 15 m
    node_cross = defaultdict(list)
    for i, e in enumerate(net.edges):
        a, b = m.rng(i)
        node_cross[e["a"]].append(m.cross[a]), node_cross[e["b"]].append(m.cross[b - 1])
    for i, e in enumerate(net.edges):
        a, b = m.rng(i)
        length = m.s[b - 1]
        for node, dist in ((e["a"], m.s[a:b]), (e["b"], length - m.s[a:b])):
            f = np.clip(1.0 - dist / min(15.0, max(length / 2, 1e-6)), 0.0, 1.0)
            m.cross[a:b] += f * (np.mean(node_cross[node]) - m.cross[a:b])
    m.edge_l, m.edge_r = m.edges()
    plain_l, plain_r = m.xy + m.nrm * m.wl[:, None], m.xy - m.nrm * m.wr[:, None]
    moved_l, moved_r = np.hypot(*(m.edge_l - plain_l).T) > 1e-6, np.hypot(*(m.edge_r - plain_r).T) > 1e-6
    m.unfolded = int(moved_l.sum() + moved_r.sum())
    # the corners on the inside of such bends (to the centimetre): the edge of the road turns there by design
    m.fold_corners = {tuple(p) for p in np.round(np.vstack([m.edge_l[moved_l], m.edge_r[moved_r]]), 2).tolist()}
    return m


def load_buildings():
    """Buildings the heritage layer models (output/heritage/footprints.json, written by build_heritage: measured
    OSM footprints in EPSG:5186 with the height range of each model): (footprints, (base, top) per building,
    records), or None without the file."""
    import json
    from stg.config import ROOT
    path = ROOT / G["buildings_path"]
    if not path.exists():
        return None
    geoms, zr, meta = [], [], []
    for b in json.loads(path.read_text(encoding="utf-8"))["buildings"]:
        g = Polygon(b["ring"], b.get("holes", []))           # holes: the court inside a ring-shaped building
        g = g if g.is_valid else g.buffer(0)
        if g.is_empty or g.area < 1.0:
            continue
        geoms.append(g)
        zr.append((b["base_m"], b["top_m"]))
        meta.append(b)
    return (np.array(geoms, dtype=object), np.array(zr, float), meta) if geoms else None


def building_faces(tree, geoms, zr, a, b, ua, ub, w):
    """For strip pieces from a to b (points (n, 3) with heights) reaching w out along ua at a and ub at b: the
    distance from the piece's inner line to the nearest building standing at its level inside the piece (inf
    where none does). The whole quad is tested, not a ray at each end: an edge drawn straight from a to b passes
    a building corner that lies between them. The quad is taken as its convex hull (valid where the two offset
    directions cross on a tight curve; it only covers more)."""
    face = np.full(len(a), np.inf)
    if not len(a):
        return face
    pts = np.stack([a[:, :2], b[:, :2], b[:, :2] + ub * w[:, None], a[:, :2] + ua * w[:, None]], 1)
    quads = shapely.convex_hull(shapely.multipoints(pts))
    qi, bi = tree.query(quads, predicate="intersects")
    lo, hi = np.minimum(a[qi, 2], b[qi, 2]), np.maximum(a[qi, 2], b[qi, 2])
    ok = (zr[bi, 0] - G["building_below_m"] <= hi) & (lo <= zr[bi, 1])
    qi, bi = qi[ok], bi[ok]
    if not len(qi):
        return face
    inner = shapely.linestrings(np.stack([a[qi, :2], b[qi, :2]], 1))
    dist = shapely.distance(inner, shapely.intersection(quads[qi], geoms[bi]))
    dist = np.where(np.isnan(dist), np.inf, dist)            # (an empty intersection: touching only)
    np.minimum.at(face, qi, dist)
    return face


def fit_to_buildings(m):
    """A carriageway whose lane count is a class default (no lanes tag) is narrowed on the side where a building
    the heritage layer models stands closer to its centreline than that width: the footprint is measured, the
    width an estimate (한국전력's alley, two default lanes with its centreline 1 m from the wall). It keeps
    building_clear_m off the wall, never goes below building_min_half_m on a side and tapers at
    width_change_rate per metre. A road with a mapped lane count keeps its width; srg.checks reports it where it
    still reaches a building (building_on_pavement)."""
    m.building_narrowed = 0
    found = load_buildings()
    if found is None:
        return
    geoms, zr, _ = found
    tree = shapely.STRtree(geoms)
    net = m.net
    est = np.array([not e["lanes_from_tag"] for e in net.edges])[m.st["edge"]] & (m.struct == "ground")
    clear, floor, rate = G["building_clear_m"], G["building_min_half_m"], G["width_change_rate"]
    # pieces between two stations of one edge, tested whole (building_faces): a corner between two stations
    seg = np.flatnonzero(est[:-1] & est[1:] & (m.st["edge"][:-1] == m.st["edge"][1:]))
    p3 = np.column_stack([m.xy, m.z])
    touched = set()                                         # edges narrowed here (only they carry it on)
    for width, sgn in ((m.wl, 1.0), (m.wr, -1.0)):
        if not len(seg):
            break
        face = building_faces(tree, geoms, zr, p3[seg], p3[seg + 1], sgn * m.nrm[seg], sgn * m.nrm[seg + 1],
                              np.maximum(width[seg], width[seg + 1]) + clear)
        hit = np.isfinite(face)
        if not hit.any():
            continue
        target = np.full(len(m.xy), np.inf)
        np.minimum.at(target, seg[hit], np.maximum(face[hit] - clear, floor))
        np.minimum.at(target, seg[hit] + 1, np.maximum(face[hit] - clear, floor))
        for i in np.unique(m.st["edge"][seg[hit]]):            # taper in and out along the edge
            a, b = m.rng(i)
            t, s = target[a:b].copy(), m.s[a:b]
            for k in range(1, b - a):
                t[k] = min(t[k], t[k - 1] + rate * (s[k] - s[k - 1]))
            for k in range(b - a - 2, -1, -1):
                t[k] = min(t[k], t[k + 1] + rate * (s[k + 1] - s[k]))
            narrower = t < width[a:b] - 0.01
            m.building_narrowed += int(narrower.sum())
            width[a:b] = np.where(narrower, t, width[a:b])
            if narrower.any():
                touched.add(int(i))
    if not touched:
        return
    # a road running on through a node continues the narrowed side on its next piece (a free side has no mouth
    # of another road between the two: a step there would be a tooth in the pavement edge)
    end_st = lambda i, end: m.ptr[i] if end == 0 else m.ptr[i + 1] - 1
    for _ in range(4):
        changed = False
        for i1, e1, i2, e2, free, left, right in through_pairs(m):
            for (w1, w2), is_free in ((left, free[0]), (right, free[1])):
                if not is_free:
                    continue
                for wa, ia, sa, wb, ib, eb in ((w1, i1, end_st(i1, e1), w2, i2, e2), (w2, i2, end_st(i2, e2), w1, i1, e1)):
                    sb = end_st(ib, eb)
                    if ia not in touched or wa[sa] >= wb[sb] - 0.01:
                        continue
                    a, b = m.rng(ib)
                    dist = m.s[a:b] - m.s[a] if eb == 0 else m.s[b - 1] - m.s[a:b]
                    wb[a:b] = np.minimum(wb[a:b], wa[sa] + rate * dist)
                    touched.add(int(ib))
                    changed = True
        if not changed:
            break


def match_branches(m):
    """Where a one-way road splits, or two join: the outer edges of the pavement run on without a step.

    Every edge is a ribbon of its own width about its own centreline, so at a split the branches would start
    at the node with their own full widths, wider or narrower than the road they leave, and the pavement edge
    would jump there. The leftmost branch's left edge and the rightmost branch's right edge therefore start at
    the node with the trunk's widths and change to their own at width_change_rate per metre (a taper). The
    branch that simply continues the trunk already meets it at a common width (prepare)."""
    net = m.net
    rate = G["width_change_rate"]
    m.branch_tapers = 0
    for node, ends in net.node_ends.items():
        if len(ends) < 3 or not all(net.edges[i]["oneway"] for i, _ in ends):
            continue
        arriving, leaving = [k for k in ends if k[1] == 1], [k for k in ends if k[1] == 0]
        if len(arriving) == 1 and len(leaving) >= 2:
            trunk, branches = arriving[0], leaving
        elif len(leaving) == 1 and len(arriving) >= 2:
            trunk, branches = leaving[0], arriving
        else:
            continue
        travel = net.end_direction(*trunk) * (1.0 if trunk[1] == 0 else -1.0)
        away = [net.end_direction(*k) for k in branches]
        if any((d if k[1] == 0 else -d) @ travel < np.cos(np.radians(25)) for k, d in zip(branches, away)):
            continue                                        # a side road at an angle: a corner (kerb return), not a taper
        side = [travel[0] * d[1] - travel[1] * d[0] for d in away]          # > 0: on the trunk's left
        st = m.ptr[trunk[0]] if trunk[1] == 0 else m.ptr[trunk[0] + 1] - 1
        for (i, end), width, at_node in ((branches[int(np.argmax(side))], m.wl, m.wl[st]),
                                         (branches[int(np.argmin(side))], m.wr, m.wr[st])):
            a, b = m.rng(i)
            dist = m.s[a:b] - m.s[a] if end == 0 else m.s[b - 1] - m.s[a:b]
            own = width[a:b].copy()
            width[a:b] = np.where(at_node < own, np.minimum(own, at_node + rate * dist), np.maximum(own, at_node - rate * dist))
            m.branch_tapers += 1


def through_pairs(m):
    """Roads running through a node, one piece continuing the other (mutual partners):
    [(edge 1, end 1, edge 2, end 2, (left free, right free), (widths 1, widths 2) left, (widths 1, widths 2) right)].
    Left and right are those of the way through the node from edge 1 into edge 2. A side is free if no other
    road of the node leaves on it: there the edge of the pavement runs straight on from one piece into the
    other, so the two have to end with the same width; on the other side a road joins, and its mouth lies
    between the two pieces."""
    net, partners = m.net, m.st["partners"]
    out = []
    for node, ends in net.node_ends.items():
        for i1, e1 in ends:
            other = partners.get((i1, e1))
            if other is None or (i1, e1) >= other or partners.get(other) != (i1, e1):
                continue
            i2, e2 = other
            u = net.end_direction(i2, e2) - net.end_direction(i1, e1)
            u = u / max(np.hypot(*u), 1e-9)
            free = [True, True]
            for j, end_j in ends:
                if (j, end_j) in ((i1, e1), (i2, e2)):
                    continue
                d = net.end_direction(j, end_j)
                turn = u[0] * d[1] - u[1] * d[0]
                if abs(turn) <= 0.05:
                    free = [False, False]
                else:
                    free[0 if turn > 0 else 1] = False
            left = (m.wl if e1 == 1 else m.wr, m.wl if e2 == 0 else m.wr)
            right = (m.wr if e1 == 1 else m.wl, m.wr if e2 == 0 else m.wl)
            out.append((i1, e1, i2, e2, tuple(free), left, right))
    return out


def _path_close(m, i, j, slack):
    """For station pairs (i, j) of different edges: is the way from one to the other along the network (in
    either direction of travel) at most `slack` longer than the straight line between them?"""
    import heapq
    net, edge = m.net, m.st["edge"]
    ei, ej = edge[i], edge[j]
    length = m.s[m.ptr[1:] - 1] - m.s[m.ptr[:-1]]
    straight = np.hypot(*(m.xy[i] - m.xy[j]).T)
    if not len(i):
        return np.zeros(0, bool)
    reach = float(straight.max()) + slack
    links = defaultdict(list)
    for k, e in enumerate(net.edges):
        links[e["a"]].append((e["b"], float(length[k])))
        links[e["b"]].append((e["a"], float(length[k])))
    cache = {}

    def around(node):
        """{node: distance} of the nodes within `reach` of a node along the network."""
        if node not in cache:
            dist, heap = {node: 0.0}, [(0.0, node)]
            while heap:
                d, n = heapq.heappop(heap)
                if d > dist.get(n, np.inf):
                    continue
                for other, step in links[n]:
                    if d + step <= reach and d + step < dist.get(other, np.inf):
                        dist[other] = d + step
                        heapq.heappush(heap, (d + step, other))
            cache[node] = dist
        return cache[node]

    key, inverse = np.unique(ei.astype(np.int64) * len(net.edges) + ej, return_inverse=True)
    pairs = np.column_stack(np.divmod(key, len(net.edges)))
    between = np.full((len(pairs), 4), np.inf)                # node to node: a-a, a-b, b-a, b-b
    for k, (p, q) in enumerate(pairs):
        ep, eq = net.edges[p], net.edges[q]
        for c, (np_, nq) in enumerate(((ep["a"], eq["a"]), (ep["a"], eq["b"]), (ep["b"], eq["a"]), (ep["b"], eq["b"]))):
            between[k, c] = around(np_).get(nq, np.inf)
    inverse = inverse.ravel()
    si, sj = m.s[i] - m.s[m.ptr[ei]], m.s[j] - m.s[m.ptr[ej]]
    to_i, to_j = (si, length[ei] - si), (sj, length[ej] - sj)
    path = np.full(len(i), np.inf)
    for c, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        path = np.minimum(path, to_i[a] + between[inverse, c] + to_j[b])
    return path <= straight + slack


def separate_neighbours(m):
    """Narrow ribbons that would overlap a neighbouring carriageway they do not join.

    Lane counts and widths are mostly class defaults, so the two carriageways of a divided road (mapped as
    two one-way lines) can come out wider than the gap between their centrelines. Each side is then cut
    back, in proportion to their widths, so that a median of median_gap_m stays between the two (built as a
    raised island by srg.assemble). A width never changes faster than width_change_rate per metre.
    """
    from scipy.spatial import cKDTree
    net = m.net
    pairs = cKDTree(m.xy).query_pairs(G["neighbour_search_m"], output_type="ndarray").reshape(-1, 2)
    edge = m.st["edge"]
    na = np.array([e["a"] for e in net.edges])
    nb = np.array([e["b"] for e in net.edges])
    i, j = pairs[:, 0], pairs[:, 1]
    ei, ej = edge[i], edge[j]
    dz = np.abs(m.z[i] - m.z[j])
    depart = np.abs(m.z - m.info["ground"])
    depart[m.struct != "ground"] = np.inf
    # footprints that lie above each other (a flyover, an underpass) are not neighbours - but two roads that
    # both lie on the ground are, whatever the hillside makes their heights differ: a wall stands between them
    on_ground = (depart <= G["grade_split_m"]) & ~np.asarray(m.info["trench"], bool)
    level = (dz < G["neighbour_level_m"]) | (on_ground[i] & on_ground[j])
    gap = G["median_gap_m"]

    def lying(p, q):
        """Does station p's footprint reach station q's beside it? (hit, offset of q, p's width on that side,
        q's width on the side facing p)"""
        d = m.xy[q] - m.xy[p]
        off = (d * m.nrm[p]).sum(1)
        along = (d * m.tan[p]).sum(1)
        back = (-d * m.nrm[q]).sum(1)                       # where p lies relative to q
        mine = np.where(off > 0, m.wl[p], m.wr[p])
        theirs = np.where(back > 0, m.wl[q], m.wr[q])
        return (np.abs(along) < 9.0) & (np.abs(off) < mine + theirs + gap), off, mine, theirs
    # roads that join at a node share pavement near it: as far as their footprints lie on each other all the
    # way from that node, and beyond wherever they lie at one level. Two roads that fork, run on apart and
    # come together again at different heights (a service road along its main road, above it on the slope)
    # are neighbours there like any others: pavement at two levels is not shared
    length = m.s[m.ptr[1:] - 1]
    shared = ei == ej
    for end_i, ni in enumerate((na, nb)):
        for end_j, nj in enumerate((na, nb)):
            sel = np.flatnonzero((ni[ei] == nj[ej]) & (ei != ej))
            if not len(sel):
                continue
            p, q = i[sel], j[sel]
            from_p = m.s[p] if end_i == 0 else length[ei[sel]] - m.s[p]      # along its edge from the node
            from_q = m.s[q] if end_j == 0 else length[ej[sel]] - m.s[q]
            within = np.ones(len(sel), bool)
            for a_st, b_st, a_edge, b_edge, a_end, a_from in ((p, q, ei[sel], ej[sel], end_i, from_p),
                                                              (q, p, ej[sel], ei[sel], end_j, from_q)):
                on = lying(a_st, b_st)[0] | lying(b_st, a_st)[0]
                key = a_edge * len(net.edges) + b_edge
                covered = set(zip(key[on].tolist(), a_st[on].tolist()))
                keys, inverse = np.unique(key, return_inverse=True)
                parted = np.full(len(keys), np.inf)         # where the two first lie clear of each other
                for n, k in enumerate(keys.tolist()):
                    lo, hi = m.rng(k // len(net.edges))
                    walk = range(lo + 1, hi) if a_end == 0 else range(hi - 2, lo - 1, -1)
                    first = next((st for st in walk if (k, st) not in covered), None)
                    if first is not None:
                        parted[n] = m.s[first] if a_end == 0 else m.s[hi - 1] - m.s[first]
                within &= a_from < parted[inverse]
            shared[sel] |= within | (dz[sel] <= G["joined_split_level_m"])
    # roads that join at a node share pavement near it - until they part vertically (a carriageway diving
    # into an underpass beside its ramp): from there on they are neighbours like any others. Only two
    # different edges leaving their node on the same side of it: never a road and its own continuation, or
    # two stations of one edge, which on a steep bend also lie abreast at different heights
    node_a = np.array([net.node_xy[e["a"]] for e in net.edges], float)
    node_b = np.array([net.node_xy[e["b"]] for e in net.edges], float)
    split = np.zeros(len(i), bool)
    for ni, pi in ((na, node_a), (nb, node_b)):
        for nj in (na, nb):
            at = pi[ei]
            split |= (ni[ei] == nj[ej]) & (((m.xy[i] - at) * (m.xy[j] - at)).sum(1) > 0)
    split &= ei != ej
    # ... and only where one of the two really leaves the ground beside the other on its way to or from a
    # structure (an underpass approach in its trench, the ramp up to a flyover): two streets forking on a
    # hillside stay one surface, however the hill makes their heights differ
    structure = np.array([e["struct"] != "ground" for e in net.edges])
    at_structure = {node for e in net.edges if e["struct"] != "ground" for node in (e["a"], e["b"])}
    for k, e in enumerate(net.edges):
        a0, b0 = m.rng(k)
        structure[k] |= e["a"] in at_structure or e["b"] in at_structure or bool(m.info["trench"][a0:b0].any())
    split &= structure[ei] | structure[ej]
    key = ei[split] * len(net.edges) + ej[split]
    pair, inverse = np.unique(key, return_inverse=True)
    most = np.zeros(len(pair))
    np.maximum.at(most, inverse, np.maximum(depart[i[split]], depart[j[split]]))
    split[split] = most[inverse] > G["grade_split_m"]
    split &= dz > G["joined_split_level_m"]
    m.near_structure = structure
    use = level & (~shared | split) & (np.abs((m.tan[i] * m.tan[j]).sum(1)) > 0.8)
    i, j, split = i[use], j[use], split[use]

    def abreast(p, q):
        """Stations p with a station q beside them, closer than their widths allow: (hit, offset, share)."""
        hit, off, mine, theirs = lying(p, q)
        return hit & (np.abs(off) > 0.5), off, np.abs(off) * mine / (mine + theirs) - gap / 2
    some = abreast(i, j)[0] | abreast(j, i)[0]
    i, j, split = i[some], j[some], split[some]
    # ... and not one road and its continuation beyond a short piece in between (streets are mapped in many
    # short pieces), or two roads at the same small junction: there the way along the network is about as
    # short as the straight line. Real neighbours are joined only by a detour
    apart = split | ~_path_close(m, i, j, G["neighbour_path_slack_m"])
    i, j = i[apart], j[apart]
    limit_l, limit_r = np.full(len(m.xy), np.inf), np.full(len(m.xy), np.inf)
    for p, q in ((i, j), (j, i)):
        hit, off, share = abreast(p, q)
        np.minimum.at(limit_l, p[hit & (off > 0)], share[hit & (off > 0)])
        np.minimum.at(limit_r, p[hit & (off < 0)], share[hit & (off < 0)])
    rate = G["width_change_rate"]

    def gradual(i_edge):
        """No width changes faster than `rate` per metre (lower envelope of cones of that slope)."""
        a, b = m.rng(i_edge)
        s = m.s[a:b]
        for width in (m.wl, m.wr):
            w = width[a:b]
            width[a:b] = np.minimum(np.minimum.accumulate(w - rate * s) + rate * s,
                                    np.minimum.accumulate((w + rate * s)[::-1])[::-1] - rate * s)
    for i_edge in range(len(net.edges)):
        a, b = m.rng(i_edge)
        for width, limit in ((m.wl, limit_l), (m.wr, limit_r)):
            lim = limit[a:b]
            if not np.isfinite(lim).any():
                continue
            lim = np.minimum(lim, np.minimum(np.roll(lim, 1), np.roll(lim, -1)) if b - a > 2 else lim)
            # the neighbour is found only where its stations lie abreast; the limit holds on to both ends of
            # that stretch (up to median_hold_m), so the carriageway does not swell again for its last metres
            # before a junction, where the other carriageway already belongs to another edge
            s = m.s[a:b]
            known = np.flatnonzero(np.isfinite(lim))
            near = known[np.abs(s[:, None] - s[known][None, :]).argmin(1)]
            hold = np.abs(s - s[near]) <= G["median_hold_m"]
            lim = np.where(np.isfinite(lim), lim, np.where(hold, lim[near], np.inf))
            floor = 0.35 * net.edges[i_edge]["half_width"]
            width[a:b] = np.maximum(np.minimum(width[a:b], lim), floor)
    for i_edge in range(len(net.edges)):            # every road: the tapers of surface.prepare too
        gradual(i_edge)
    # where a road continues into its next piece, both pieces end with the same widths, the narrower of the
    # two: on both sides where it simply continues (no junction zone: their strips meet edge to edge), and at a
    # junction on every side where no other road joins (the pavement edge runs straight through the junction;
    # a piece cut back against its neighbour beside a piece that is not would leave a tooth in it)
    through = [t for t in through_pairs(m) if any(t[4])]
    for _ in range(6):
        again = set()
        for i1, e1, i2, e2, free, left, right in through:
            k1 = m.ptr[i1] if e1 == 0 else m.ptr[i1 + 1] - 1
            k2 = m.ptr[i2] if e2 == 0 else m.ptr[i2 + 1] - 1
            for (w1, w2), is_free in ((left, free[0]), (right, free[1])):
                if not is_free:
                    continue
                w = min(w1[k1], w2[k2])
                for arr, k, edge_i in ((w1, k1, i1), (w2, k2, i2)):
                    if arr[k] > w + 1e-6:
                        arr[k] = w
                        again.add(edge_i)
        for i_edge in again:
            gradual(i_edge)
        if not again:
            break
    m.narrowed = int((np.isfinite(limit_l) | np.isfinite(limit_r)).sum())


def ribbon(m, i, k0, k1, grow=0.0):
    """Footprint polygon of edge i between its stations k0..k1 (inclusive, k0 < k1).
    grow widens it sideways only (the ends stay on their cross-sections)."""
    a = m.ptr[i]
    idx = np.arange(a + k0, a + k1 + 1)
    if grow:
        left = unfold(m.xy[idx], m.xy[idx] + m.nrm[idx] * (m.wl[idx] + grow)[:, None])
        right = unfold(m.xy[idx], m.xy[idx] - m.nrm[idx] * (m.wr[idx] + grow)[:, None])
    else:
        left, right = m.edge_l[idx], m.edge_r[idx]
    ring = np.vstack([left, right[::-1]])
    poly = Polygon(ring)
    return poly if poly.is_valid else shapely.make_valid(poly).buffer(0)


def _cross_section(m, i, k):
    idx = np.array([m.ptr[i] + k])
    return m.left(idx)[0], m.right(idx)[0]


def _leg_chain(m, i, end, length, plain):
    """Leg of edge i at its end `end` for `length` metres, walking away from the node and on through plain
    nodes (plain(node) -> bool): a road is cut into edges wherever a tag changes, often a few metres before a
    junction, and its leg is the road, not that first piece. Returns (station indices, left edge, right edge,
    footprint, whether the road goes on beyond), left and right as seen walking away from the node."""
    net = m.net
    idx, left, right, polys = [], [], [], []
    done, seen = 0.0, set()
    while True:
        seen.add(i)
        a, b = m.rng(i)
        dist = m.s[a:b] if end == 0 else m.s[b - 1] - m.s[a:b]
        count = min(max(int(np.searchsorted(np.sort(dist), length - done)), 2), b - a)
        k = np.arange(a, a + count) if end == 0 else np.arange(b - 1, b - 1 - count, -1)
        skip = 1 if idx else 0                              # the node shared with the piece before
        idx.extend(k[skip:])
        left.extend((m.edge_l if end == 0 else m.edge_r)[k[skip:]])
        right.extend((m.edge_r if end == 0 else m.edge_l)[k[skip:]])
        polys.append(ribbon(m, i, *((0, count - 1) if end == 0 else (b - a - count, b - a - 1))))
        if count < b - a:
            more = True
            break
        done += float(m.s[b - 1] - m.s[a])
        node = net.edges[i]["b" if end == 0 else "a"]
        if not plain(node):
            more = False
            break
        j, end_j = next(x for x in net.node_ends[node] if x != (i, 1 - end))
        if done >= length or j in seen:
            more = True
            break
        i, end = j, end_j
    poly = polys[0] if len(polys) == 1 else shapely.union_all(polys)
    return np.array(idx), np.array(left), np.array(right), poly, more


def corner_radius(e):
    radii = G["corner_radius_m"]
    return radii["minor"] if e["minor"] else radii.get(e["cls"].replace("_link", ""), radii["tertiary"])


def _round_join(c, p0, p1):
    """Fan from c sweeping counter-clockwise from p0 to p1 (radius blended between theirs)."""
    a0, a1 = np.arctan2(*(p0 - c)[::-1]), np.arctan2(*(p1 - c)[::-1])
    span = (a1 - a0) % (2 * np.pi)
    if span < 1e-3 or span > 2 * np.pi - 0.3:
        return None
    t = np.linspace(0.0, 1.0, max(int(np.ceil(span / np.radians(15))), 1) + 1)
    rad = np.hypot(*(p0 - c)) * (1 - t) + np.hypot(*(p1 - c)) * t
    ring = np.vstack([c, c + rad[:, None] * np.column_stack([np.cos(a0 + span * t), np.sin(a0 + span * t)])])
    poly = shapely.make_valid(Polygon(ring))
    return poly if poly.area > 0.01 else None


def corner_fills(m, legs):
    """Pavement between neighbouring legs of a junction.

    legs: [(edge, end, ribbon, centreline LineString, left edge, right edge)] of the roads meeting at one node,
    edges walking away from it - or at the nodes of one junction that lie so close together that the pieces
    between them have no sides of their own (find_zones: those pieces are not legs). Legs are taken in angular
    order around the junction; between two neighbours:
      * nearly parallel (< 25 deg), or a one-way split / join (both leaving or both arriving, < 60 deg): a
        median or a gore - left open;
      * a corner (25..178 deg): a kerb return, a curve tangent to both pavement edges with the radius of the
        lower road class, from where the two edges cross (for legs at different nodes: where their edges would
        cross if drawn on backwards) along each to the tangent points;
      * the outside of a bend (>= 178 deg, or edges that never cross): a round join between the two road ends.
    Returns (fills, reach, cross): fill polygons; per (edge, end), the distance from the node along the
    centreline that the junction surface has to cover (up to the far tangent point); and the same distance
    counting only the corners where two roads really cross (30..150 deg), which is where an approach to the
    crossing ends (crossing_layout).
    """
    n = len(legs)
    fills, reach, cross = [], defaultdict(float), defaultdict(float)
    if n < 2:
        return fills, reach, cross
    net = m.net
    node_of = [net.edges[i]["a" if end == 0 else "b"] for i, end, *_ in legs]
    starts = np.array([leg[3].coords[0] for leg in legs])
    centre = np.unique(np.round(starts, 3), axis=0).mean(0)
    spread = float(np.hypot(*(starts - centre).T).max())
    ang = []
    for leg in legs:
        p = leg[3].interpolate(min(6.0 + spread, leg[3].length / 2))
        ang.append(np.arctan2(p.y - centre[1], p.x - centre[0]))
    order = np.argsort(ang)
    dirs = [net.end_direction(i, end) for i, end, *_ in legs]
    flows = [(None if not net.edges[i]["oneway"] else end) for i, end, *_ in legs]   # end 1 = arrives at the node

    def drawn_back(pts, by):
        if by <= 0.0:
            return LineString(pts)
        v = pts[0] - pts[1]
        return LineString(np.vstack([pts[0] + v / max(np.hypot(*v), 1e-9) * by, pts]))
    for k in range(n):
        ia, ib = order[k], order[(k + 1) % n]
        A, B = legs[ia], legs[ib]
        delta = (ang[ib] - ang[ia]) % (2 * np.pi)
        if n == 2 and k == 1 and delta < 1e-9:
            break
        same = node_of[ia] == node_of[ib]
        # legs at different nodes: by their directions (seen from the middle of the junction, two parallel
        # carriageways are an angle apart)
        turn = delta if same else float(np.arccos(np.clip(dirs[ia] @ dirs[ib], -1.0, 1.0)))
        if delta < np.radians(178) and (turn < np.radians(25) or (flows[ia] is not None and flows[ia] == flows[ib]
                                                                   and turn < np.radians(60))):
            continue
        back = 0.0 if same else (float(np.hypot(*(starts[ia] - starts[ib]))) + float(np.hypot(*(A[4][0] - starts[ia])))
                                 + float(np.hypot(*(B[5][0] - starts[ib]))) + 10.0)
        la, lb = drawn_back(A[4], back), drawn_back(B[5], back)   # A's counter-clockwise edge, B's clockwise edge
        hit = shapely.get_coordinates(la.intersection(lb)) if delta < np.radians(178) else np.zeros((0, 2))
        if not len(hit):
            join = _round_join(centre, A[4][0], B[5][0])
            if join is not None:
                fills.append(join)
            continue
        da_all = shapely.line_locate_point(la, shapely.points(hit))
        P = hit[int(np.argmin(da_all))]
        da, db = float(da_all.min()), float(lb.project(shapely.Point(P)))
        need = max(back - da, back - db, 0.0)                  # the return has to reach the legs themselves

        def tangent(line, d):
            p0, p1 = line.interpolate(max(d - 0.5, 0.0)), line.interpolate(min(d + 0.5, line.length))
            v = np.array([p1.x - p0.x, p1.y - p0.y])
            return v / max(np.hypot(*v), 1e-9)
        ua, ub = tangent(la, da), tangent(lb, db)
        phi = float(np.arccos(np.clip(ua @ ub, -1.0, 1.0)))
        if phi < np.radians(15):
            continue
        r = min(corner_radius(net.edges[A[0]]), corner_radius(net.edges[B[0]]))
        others = [leg[2] for j, leg in enumerate(legs) if j not in (ia, ib)]
        for _ in range(3):
            t = min(r / np.tan(phi / 2), 3.0 * r)
            if need > 0.0:
                t = max(t, need + 0.3)
            t = min(t, la.length - da - 0.5, lb.length - db - 0.5)
            if t < max(0.3, need):
                break
            ta, tb = la.interpolate(da + t), lb.interpolate(db + t)
            ta, tb = np.array([ta.x, ta.y]), np.array([tb.x, tb.y])
            u = np.linspace(0.0, 1.0, max(int(np.ceil(np.degrees(np.pi - phi) / 10)), 2) + 1)[:, None]
            curve = (1 - u) ** 2 * ta + 2 * (1 - u) * u * P + u ** 2 * tb   # tangent to both edges at ta, tb
            fill = shapely.make_valid(Polygon(np.vstack([P, curve])))
            extra = shapely.difference(fill, shapely.union(A[2], B[2]))
            if not others or all(shapely.intersection(extra, o).area < 0.5 for o in others):
                if fill.area > 0.05:
                    fills.append(fill)
                    for leg, pt in ((A, ta), (B, tb)):
                        far = float(leg[3].project(shapely.Point(pt)))
                        reach[(leg[0], leg[1])] = max(reach[(leg[0], leg[1])], far)
                        if np.radians(30) <= turn <= np.radians(150):
                            cross[(leg[0], leg[1])] = max(cross[(leg[0], leg[1])], far)
                break
            r *= 0.5                                         # crowds another leg: a tighter return
    return fills, reach, cross


def _run_direction(net, i, end, d0=15.0, d1=30.0):
    """Unit vector along edge i between d0 and d1 metres from its end (less on a shorter edge): where the road
    is heading once it is clear of the node."""
    xy = net.edges[i]["xy"] if end == 0 else net.edges[i]["xy"][::-1]
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    at = lambda dist: np.array([np.interp(dist, d, xy[:, 0]), np.interp(dist, d, xy[:, 1])])
    v = at(min(d1, d[-1])) - at(min(d0, 0.5 * d[-1]))
    return v / max(np.hypot(*v), 1e-9)


def crossing_kind(m, ends):
    """Is this node a crossing, where streams of traffic meet and have to take turns?

    ends: [(edge, end)] of the node. 'signal' if two marked roads that are not simply one road passing through
    run into the node from different directions (one-way roads joining at under 60 deg are a merge, not a
    crossing, and so is a one-way road coming in within join_angle_deg of a two-way one); 'yield' at a
    roundabout; 'join' where every such meeting turns out to be one road going on with a one-way roadway
    joining or leaving it:
      - a one-way road arriving alongside the other arm of the road it meets, within join_angle_deg (a slip road
        joining it); or, if that arm is a one-way roadway leaving the node, within split_angle_deg at the node
        and within join_angle_deg 15-30 m further on (the road becomes a divided one, its two carriageways
        opening like a V and then running side by side. The corner of a triangular junction looks the same at
        the node, but its two roadways keep going apart: that is a crossing);
      - two two-way roads meeting head-on (within the through angle) that are not each other's first
        continuation only because a one-way roadway alongside one of them is.
    The traffic of a join crosses nothing: it has no markings of its own (crossing_layout). None otherwise (a
    marked road passing the mouths of back streets, a bend). Only at-grade nodes."""
    net, partners = m.net, m.st["partners"]
    if len(ends) < 3 or any(net.edges[i]["struct"] != "ground" for i, _ in ends):
        return None
    marked = [(i, end) for i, end in ends if not net.edges[i]["minor"]]
    if any(net.edges[i].get("roundabout") for i, _ in marked):
        return "yield" if len(marked) >= 3 else None
    inbound = [(i, end) for i, end in marked if not net.edges[i]["oneway"] or end == 1]
    dirs = {k: net.end_direction(*k) for k in marked}
    angle = lambda ka, kb: float(np.degrees(np.arccos(np.clip(dirs[ka] @ dirs[kb], -1.0, 1.0))))
    head_on = 180.0 - R["alignment"]["through_angle_deg"]

    beside = lambda ka, kb: _run_direction(net, *ka) @ _run_direction(net, *kb) >= np.cos(np.radians(G["join_angle_deg"]))

    def joins(ka, kb):
        """The one-way ka arrives alongside the other arm of the two-way road kb, and goes on along kb (a one-way
        road that goes on across kb's road, however skewed, crosses it)."""
        arm = partners.get(kb)
        if not net.edges[ka[0]]["oneway"] or net.edges[kb[0]]["oneway"] or partners.get(ka) not in (None, kb):
            return False
        if arm not in dirs or arm == ka or partners.get(arm) != kb:
            return False
        if net.edges[arm[0]]["oneway"] and arm[1] == 0:         # the two carriageways: a V that closes further on
            return angle(ka, arm) <= G["split_angle_deg"] and beside(ka, arm)
        return angle(ka, arm) <= G["join_angle_deg"]

    def through(ka, kb):
        """The two-way roads ka and kb meet head-on: one road going on. Where one of them is not the other's
        first continuation, a one-way roadway alongside it is (a slip road joining, a roadway leaving)."""
        if net.edges[ka[0]]["oneway"] or net.edges[kb[0]]["oneway"] or angle(ka, kb) < head_on:
            return False
        for k, other in ((ka, kb), (kb, ka)):
            first = partners.get(k)
            if first != other and not (first in dirs and net.edges[first[0]]["oneway"]
                                       and angle(first, other) <= G["join_angle_deg"]):
                return False
        return True
    join = False
    for a in range(len(inbound)):
        for b in range(a + 1, len(inbound)):
            ka, kb = inbound[a], inbound[b]
            if partners.get(ka) == kb and partners.get(kb) == ka:
                continue                                    # one road passing through the node
            oneway = net.edges[ka[0]]["oneway"] + net.edges[kb[0]]["oneway"]
            if angle(ka, kb) > (30.0, G["join_angle_deg"], 60.0)[oneway]:   # side by side: they merge
                if not (through(ka, kb) or joins(ka, kb) or joins(kb, ka)):
                    return "signal"
                join = True
    return "join" if join else None


def _until(centre, side, d):
    """Points of an edge line `side` (per station, walking away from the node along `centre`) up to the
    distance d along the centreline, the last one interpolated."""
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(centre, axis=0).T))])
    k = int(np.searchsorted(dist, d))
    if k >= len(dist):
        return side
    if k == 0:
        return side[:1]
    f = (d - dist[k - 1]) / max(dist[k] - dist[k - 1], 1e-9)
    return np.vstack([side[:k], side[k - 1] + (side[k] - side[k - 1]) * f])


def crossing_layout(m, node_parts, cross_far):
    """Approaches to crossings: where each road's lanes end before the crossing, laid out per road, not per
    carriageway and not by where the junction's surface happens to end.

    node_parts: {node: legs as in corner_fills}; cross_far: {(edge, end): distance from the node at which the
    road is clear of the roads crossing it and of the kerb returns towards them}. For every leg of a crossing
    node (crossing_kind) the mouth distance d0 is that distance; the two carriageways of a divided road (two
    one-way legs side by side, one arriving and one leaving, at neighbouring nodes) get one common mouth line
    square to the road, the farther of the two, so that their crosswalks and stop lines line up. A crosswalk
    is laid out if the edge is long enough for it, and then the junction surface reaches past it
    (need) and the median between the two carriageways is paved up to its far side (fills): one continuous
    crosswalk on one surface, the median ending before it. The crossing itself (the area between the nodes
    of one crossing) is paved too.

    A join (crossing_kind: a slip road joining a road, a road becoming a divided one) is no crossing of its own.
    It is laid out only as the far end of a crossing next to it, when the road between them has no room for that
    crossing's own crosswalk: the crosswalk then lies beyond the join, and the piece in between is inside the
    crossing. With room, the crossing's crosswalk lies on that piece and the join gets no markings. (Taken as
    crossings, 1 in 10 of all crossings were such joins, each with crosswalks across all its arms 20-40 m behind
    the crossing's own.)

    Returns (approaches, fills, need): approaches {(edge, end): dict(node, kind, d0, lay, crosswalk, budget,
    interior, pair, per_dir)}, fills {node: [Polygon]}, need {(edge, end): metres the zone has to reach}.
    """
    from scipy.spatial import cKDTree
    net = m.net
    J = G["junction_rebuild"]
    std = {"cross": G["crosswalk_m"], "stop": G["stop_line_m"], "arrow": G["arrow_m"], "solid": G["approach_solid_m"]}
    wide = dict(std, cross=J["crosswalk_large_m"], stop=J["stop_line_large_m"], arrow=J["arrow_large_m"])
    legs, geom, crossing_nodes, joins = {}, {}, [], set()
    for node, parts in node_parts.items():
        kind = crossing_kind(m, [(p[0], p[1]) for p in parts])
        if kind is None:
            continue
        if kind == "join":
            joins.add(node)
            kind = "signal"
        if kind == "signal":
            crossing_nodes.append(node)
        for i, end, _, line, left, right in parts:
            e = net.edges[i]
            if e.get("roundabout"):
                continue
            r = float(np.clip(cross_far.get((i, end), 0.0), 0.5, 0.45 * line.length))
            p = line.interpolate(r)
            legs[(i, end)] = dict(node=node, kind=kind, d0=r, minor=e["minor"], pair=None,
                                  per_dir=e["lanes"] / (1 if e["oneway"] else 2))
            geom[(i, end)] = dict(u=net.end_direction(i, end), P=np.asarray(net.node_xy[node], float),
                                  M=np.array([p.x, p.y]), centre=np.asarray(line.coords), left=left, right=right)
    def back_to_crossing(i, end):
        """Along edge i away from its end, through nodes where the road simply goes on: (the leg of the crossing
        it reaches, the length of road up to that crossing's node), or (None, length)."""
        length = 0.0
        for _ in range(8):
            a, b = m.rng(i)
            length += float(m.s[b - 1] - m.s[a])
            far = (i, 1 - end)
            if far in legs:
                return far, length
            others = [k for k in net.node_ends[net.edges[i]["b" if end == 0 else "a"]] if k != far]
            if len(others) != 1 or length > 60.0:
                break
            i, end = others[0]
        return None, length
    inside = set()                                   # legs of a join that look back into the crossing it belongs to
    m.joins_free = 0
    at_node = defaultdict(list)
    for key, leg in legs.items():
        at_node[leg["node"]].append(key)
    for node in sorted(joins):
        back = set()
        for i, end in at_node[node]:
            if legs[(i, end)]["minor"]:
                continue
            far, length = back_to_crossing(i, end)
            if far is not None and legs[far]["node"] not in joins and length - legs[far]["d0"] < std["cross"][1] + 1.0:
                back.add((i, end))
        if back:
            inside |= back
            continue
        for key in at_node[node]:
            del legs[key], geom[key]
        crossing_nodes.remove(node)
        m.joins_free += 1
    m.joins_kept = len(joins) - m.joins_free
    by_edge = defaultdict(list)
    for (i, end) in legs:
        by_edge[i].append(end)
    inner = set()                                    # edges inside a crossing: between two of its nodes, no room left
    for i, ends in by_edge.items():
        a, b = m.rng(i)
        if len(ends) == 2 and float(m.s[b - 1] - m.s[a]) - sum(legs[(i, end)]["d0"] for end in ends) < 6.0:
            inner.add(i)
    def pair_up(a, b):
        """One mouth line, square to the road, for the arriving leg a and the leaving leg b beside it."""
        A, B = geom[a], geom[b]
        axis = A["u"] + B["u"]
        axis /= np.hypot(*axis)
        at = {a: float((A["M"] - A["P"]) @ axis), b: float((B["M"] - A["P"]) @ axis)}
        common = max(at.values())
        if common - min(at.values()) > 25.0:                    # a strongly skewed junction: leave them apart
            return False
        for k in (a, b):
            legs[k]["d0"] += common - at[k]
        legs[a]["pair"], legs[b]["pair"] = b, a
        legs[a]["per_dir"] = legs[b]["per_dir"] = max(legs[a]["per_dir"], legs[b]["per_dir"])
        return True
    # the two carriageways of a divided road: one mouth line for both
    keys = [k for k, v in legs.items() if net.edges[k[0]]["oneway"] and not v["minor"] and k[0] not in inner]
    if len(keys) > 1:
        tree = cKDTree(np.array([geom[k]["P"] for k in keys]))
        for a_idx, a in enumerate(keys):
            if legs[a]["pair"] is not None or a[1] != 1:        # start from the carriageway that arrives
                continue
            A = geom[a]
            left_of_travel = np.array([A["u"][1], -A["u"][0]])  # travel runs against u: its left
            best, score = None, np.inf
            for b_idx in tree.query_ball_point(A["P"], 60.0):
                b = keys[b_idx]
                if b[1] != 0 or legs[b]["pair"] is not None or legs[b]["node"] == legs[a]["node"]:
                    continue
                B = geom[b]
                d = B["P"] - A["P"]
                lateral = float(d @ left_of_travel)
                if A["u"] @ B["u"] < np.cos(np.radians(25)) or abs(d @ A["u"]) > 40.0 or not 2.0 < lateral < 45.0:
                    continue
                if lateral < score:
                    best, score = b, lateral
            if best is not None:
                pair_up(a, best)
    # The same road on the far side of its crossing, where one of its halves is mapped as a two-way road (a short
    # piece before the one-way carriageways begin): the pair goes on through the crossing. Unpaired, the two halves
    # had their crosswalks 11 m apart and the median between them ran on into the crossing.
    partners = m.st["partners"]
    m.pairs_continued = 0
    for a in [k for k, v in legs.items() if v["pair"] is not None and k[1] == 1 and net.edges[k[0]]["oneway"]]:
        out, arr = partners.get(a), partners.get(legs[a]["pair"])  # where a's traffic leaves, where its mate's arrives
        if out not in legs or arr not in legs or legs[out]["pair"] is not None or legs[arr]["pair"] is not None:
            continue
        e_out, e_arr = net.edges[out[0]], net.edges[arr[0]]
        if (e_out["oneway"] and e_arr["oneway"]) or legs[out]["minor"] or legs[arr]["minor"] or {out[0], arr[0]} & inner:
            continue
        if not (e_out["oneway"] or out[1] == 0) or not (e_arr["oneway"] or arr[1] == 1):
            continue                                            # drawn against the direction it stands in for
        A, B = geom[arr], geom[out]
        d = B["P"] - A["P"]
        lateral = float(d @ np.array([A["u"][1], -A["u"][0]]))
        if A["u"] @ B["u"] < np.cos(np.radians(25)) or abs(d @ A["u"]) > 40.0 or not 2.0 < lateral < 45.0:
            continue
        m.pairs_continued += bool(pair_up(arr, out))
    # room for the markings: the edge's length clear of its mouths, shared by its ends that are approaches
    for i, ends in by_edge.items():
        a, b = m.rng(i)
        clear = float(m.s[b - 1] - m.s[a]) - sum(legs[(i, end)]["d0"] for end in ends)
        for end in ends:
            leg = legs[(i, end)]
            budget = clear / len(ends)
            lay = wide if leg["per_dir"] >= J["large_lanes_per_direction"] else std
            fits = lambda L: (budget >= L["cross"][1] + 1.0, budget >= L["stop"][1] + 1.0, budget >= L["arrow"][1] + 1.5)
            if lay is wide and fits(wide) != fits(std):
                lay = std                                       # the wide layout must not cost a marking
            back = (i, end) in inside
            leg.update(budget=budget, lay=lay, wide=lay is wide, crosswalk=budget >= lay["cross"][1] + 1.0 and not back,
                       interior=i in inner or (len(ends) == 2 and clear < 6.0) or back)   # inside the crossing: no markings
    fills, need = defaultdict(list), {}
    for k, leg in legs.items():
        mate = leg["pair"]
        if mate is not None and leg["crosswalk"] and legs[mate]["crosswalk"] and leg["lay"] is not legs[mate]["lay"]:
            leg["lay"] = legs[mate]["lay"] = std
            leg["wide"] = legs[mate]["wide"] = False
    for k, leg in legs.items():
        if leg["crosswalk"]:
            need[k] = leg["d0"] + leg["lay"]["cross"][1] + 0.3
    for k, leg in legs.items():
        if not leg["crosswalk"]:
            continue
        mate = leg["pair"]
        if mate is None or k[1] != 1 or not legs[mate]["crosswalk"]:
            continue
        # the median between the two carriageways, from the crossing to the far side of the crosswalk
        A, B = geom[k], geom[mate]
        side_a = _until(A["centre"], A["right"], need[k])        # the arriving carriageway's median edge
        side_b = _until(B["centre"], B["left"], need[mate])      # the leaving carriageway's median edge
        if len(side_a) < 2 or len(side_b) < 2:
            continue
        gap = float(np.hypot(*(side_a[-1] - side_b[-1])))
        if gap > G["median_island_max_m"]:
            continue
        poly = shapely.make_valid(Polygon(np.vstack([side_a, side_b[::-1]])))
        if poly.area > 0.05:
            fills[leg["node"]].append(shapely.convex_hull(poly) if poly.geom_type != "Polygon" else poly)
    # the crossing itself: the area between the nodes of one crossing (its medians do not run through it)
    if len(crossing_nodes) >= 3:
        P = np.array([net.node_xy[n] for n in crossing_nodes], float)
        parent = list(range(len(P)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, b in cKDTree(P).query_pairs(G["crossing_core_link_m"]):
            parent[find(a)] = find(b)
        cluster = defaultdict(list)
        for k in range(len(P)):
            cluster[find(k)].append(k)
        for members in cluster.values():
            if len(members) < 3:
                continue
            hull = shapely.convex_hull(shapely.multipoints(P[members]))
            if hull.geom_type == "Polygon" and 1.0 < hull.area <= G["crossing_core_max_m2"]:
                fills[crossing_nodes[members[0]]].append(hull)
    return legs, fills, need


def _overlap_reach(poly, other, line, m=None, idx=None, idx_other=None):
    """How far along `line` (from its start) the footprint `poly` overlaps `other` (0 if not). With the stations
    of both roads (idx: this road's, walking along `line`; idx_other): only where the two are at about the
    same level - footprints that merely lie above each other are not shared pavement."""
    inter = shapely.intersection(poly, other)
    if inter.is_empty:
        return 0.0
    pts = shapely.get_coordinates(inter)
    if not len(pts):
        return 0.0
    d = shapely.line_locate_point(line, shapely.points(pts))
    if m is not None:
        dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(m.xy[idx], axis=0).T))])
        mine = np.interp(d, dist, m.z[idx])
        near = np.hypot(pts[:, None, 0] - m.xy[idx_other][None, :, 0], pts[:, None, 1] - m.xy[idx_other][None, :, 1]).argmin(1)
        d = d[np.abs(mine - m.z[idx_other][near]) < G["neighbour_level_m"]]
    return float(d.max()) if len(d) else 0.0


def footprint_overlaps(m, items):
    """Pairs of road footprints of different edges that lie on each other at about the same level.

    items: [(edge, first station, last station, tag)] - plain strips (tag None) and the pieces of junction
    zones (tag = zone). Footprints are tested in pieces of 6 stations. Returns [(item a, item b, shared
    polygon)] for pairs that are not both in the same zone. Two pieces of one road meeting end to end at a
    node (a small wedge at a bend) are not a pair."""
    net, partners = m.net, m.st["partners"]
    geoms, owner, level = [], [], []
    for k, (i, k0, k1, _) in enumerate(items):
        a = m.ptr[i]
        for s0 in range(int(k0), int(k1), 6):
            s1 = min(s0 + 6, int(k1))
            geoms.append(ribbon(m, i, s0, s1))
            owner.append(k)
            level.append(float(m.z[a + s0:a + s1 + 1].mean()))
    if len(geoms) < 2:
        return []
    geoms, owner, level = np.array(geoms, dtype=object), np.array(owner), np.array(level)
    edge = np.array([it[0] for it in items])[owner]
    p, q = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    sel = (edge[p] < edge[q]) & (np.abs(level[p] - level[q]) < 1.5)
    found = {}
    for a, b in zip(p[sel], q[sel]):
        ka, kb = int(owner[a]), int(owner[b])
        ta, tb = items[ka][3], items[kb][3]
        if ta is not None and ta == tb:
            continue                                        # both in one zone: one surface already
        ei, ej = net.edges[items[ka][0]], net.edges[items[kb][0]]
        shared = shapely.intersection(geoms[a], geoms[b])
        if shared.is_empty or shared.area < G["footprint_overlap_min_m2"]:
            continue
        if shared.area < 6.0:                               # the wedge between two pieces of ONE road at a bend:
            wedge = False                                   # only where one continues the other at their node
            for node in {ei["a"], ei["b"]} & {ej["a"], ej["b"]}:
                for end_i in [k for k, key in enumerate(("a", "b")) if ei[key] == node]:
                    for end_j in [k for k, key in enumerate(("a", "b")) if ej[key] == node]:
                        ki, kj = (items[ka][0], end_i), (items[kb][0], end_j)
                        wedge |= partners.get(ki) == kj or partners.get(kj) == ki
            if wedge:
                continue
        found[(ka, kb)] = shapely.union(found[(ka, kb)], shared) if (ka, kb) in found else shared
    return [(ka, kb, g) for (ka, kb), g in found.items()]

def find_zones(m):
    """Where does each edge stop being a plain strip?

    Returns (k0, k1, groups, fills, approaches): the strip of edge i covers stations k0[i]..k1[i] (no strip if
    k0 >= k1); groups maps a zone id to the list of (edge, first station, last station) pieces forming its
    patch; fills maps a zone id to the corner fills (kerb returns, round joins) of its nodes (corner_fills)
    and the paved medians and crossing areas of its crossings; approaches are the legs of crossings
    (crossing_layout). A zone reaches along each road as far as its footprint overlaps another road of the
    junction, at least to the far end of its kerb returns and past the crosswalk of an approach, plus
    zone_margin_m.
    """
    net, partners = m.net, m.st["partners"]
    n_st = np.diff(m.ptr)
    reach, reach_m, search = {}, {}, {}             # (edge, end) -> stations / metres the zone covers, search ribbon
    zone_nodes = []
    node_fills = {}
    node_parts, node_legs, far_geom, cross_far = {}, {}, {}, {}

    def set_reach(i, end, far):
        a, b = m.rng(i)
        dist = m.s[a:b] if end == 0 else (m.s[b - 1] - m.s[a:b])[::-1]
        reach_m[(i, end)] = far
        reach[(i, end)] = min(max(int(np.searchsorted(dist, far + G["zone_margin_m"])), 1), b - a - 1)
        # a road cut into pieces shorter than the junction (a tag changes a few metres before it): the zone
        # carries on along the next piece, or it would end at that plain node with its corner cut off
        over = far - float(m.s[b - 1] - m.s[a])
        node = net.edges[i]["b" if end == 0 else "a"]
        if over > 0 and plain(node):
            j, end_j = next(x for x in net.node_ends[node] if x != (i, 1 - end))
            if j != i and over > reach_m.get((j, end_j), -1.0):
                if (j, end_j) not in search:
                    aj, bj = m.rng(j)
                    search[(j, end_j)] = (ribbon(m, j, 0, bj - aj - 1),
                                          LineString(m.xy[aj:bj] if end_j == 0 else m.xy[aj:bj][::-1]))
                if node not in node_fills:
                    node_fills[node] = []
                    zone_nodes.append(node)
                m.reach_carried += 1
                set_reach(j, end_j, over)

    def is_junction(node):
        ends = net.node_ends[node]
        if len(ends) == 2:
            (i, ei), (j, ej) = ends
            # the road just continues: strips meet cleanly
            return not (partners.get((i, ei)) == (j, ej) and partners.get((j, ej)) == (i, ei))
        return len(ends) > 2

    def plain(node):
        """One road simply continuing, on the same kind of structure: not the end of a bridge or a portal -
        a junction's surface does not run on over a bridge that begins a few metres from it."""
        ends = net.node_ends[node]
        return (len(ends) == 2 and not is_junction(node)
                and net.edges[ends[0][0]]["struct"] == net.edges[ends[1][0]]["struct"])

    # Junction nodes joined by a piece so short that it has no side of its own - it lies within the roads that
    # cross at its two ends (streets are mapped with many such offsets of a few metres) - are ONE junction:
    # its corners lie between its outer legs, not between a leg and that piece
    cluster, internal = {}, set()

    def root(x):
        cluster.setdefault(x, x)
        while cluster[x] != x:
            cluster[x] = cluster[cluster[x]]
            x = cluster[x]
        return x
    for i, e in enumerate(net.edges):
        if e["a"] == e["b"] or not (is_junction(e["a"]) and is_junction(e["b"])):
            continue
        a, b = m.rng(i)
        room = G["cluster_margin_m"]
        for node, end in ((e["a"], 0), (e["b"], 1)):
            along = net.end_direction(i, end)
            across = [0.0]                                   # the roads that cross the piece here (not the road
            for j, end_j in net.node_ends[node]:             # that continues it, within 30 deg of its line)
                if j != i and abs(float(along @ net.end_direction(j, end_j))) < np.cos(np.radians(30)):
                    k = m.ptr[j] if end_j == 0 else m.ptr[j + 1] - 1
                    across.append(max(m.wl[k], m.wr[k]))
            room += max(across)
        if m.s[b - 1] - m.s[a] <= room:
            internal.add(i)
            cluster[root(e["a"])] = root(e["b"])
    m.cluster_links, m.reach_carried = len(internal), 0
    overlap_far = {}
    for node, ends in net.node_ends.items():
        if not is_junction(node):
            continue
        zone_nodes.append(node)
        search_m = G["zone_search_m"]
        while True:
            parts, own, cut_short, idx_of = [], [], {}, {}
            for i, end in ends:
                idx, left, right, poly, cut_short[(i, end)] = _leg_chain(m, i, end, search_m, plain)
                idx_of[(i, end)] = idx
                parts.append((i, end, poly, LineString(m.xy[idx]), left, right))
                a, b = m.rng(i)
                if len(idx) > b - a:                         # the leg's own edge alone (crossing_layout)
                    idx, left, right, poly, _ = _leg_chain(m, i, end, search_m, lambda node: False)
                    own.append((i, end, poly, LineString(m.xy[idx]), left, right))
                else:
                    own.append(parts[-1])
            dirs = [net.end_direction(i, end) for i, end, *_ in parts]
            found, saturated = {}, False
            for pa, (i, end, poly, line, _, _) in enumerate(parts):
                far, crossing = 0.0, 0.0
                for pb, (j, end_j, other, *_) in enumerate(parts):
                    if (j, end_j) != (i, end):
                        over = _overlap_reach(poly, other, line, m, idx_of[(i, end)], idx_of[(j, end_j)])
                        far = max(far, over)
                        if abs(dirs[pa] @ dirs[pb]) < np.cos(np.radians(30)):    # a road crossing this one
                            crossing = max(crossing, over)
                found[(i, end)] = (far, crossing, poly, line)
                saturated |= cut_short[(i, end)] and far > line.length - 2.0
            # two roads running side by side for longer than the search length (a ramp along its carriageway):
            # look further, or the zone would end while they still overlap and their strips would lie on each other
            if not saturated or search_m >= 8 * G["zone_search_m"]:
                break
            search_m *= 2
        node_fills[node], node_parts[node], node_legs[node] = [], own, parts
        for key, (far, crossing, poly, line) in found.items():
            search[key] = (poly, line)
            overlap_far[key] = (far, crossing)
    members = defaultdict(list)
    for node in zone_nodes:
        members[root(node)].append(node)
    for nodes in members.values():
        legs = [p for node in nodes for p in node_legs[node] if p[0] not in internal]
        fills_here, corner_reach, corner_cross = corner_fills(m, legs)
        node_fills[nodes[0]] = fills_here
        for node in nodes:
            for i, end, *_ in node_parts[node]:
                far, crossing = overlap_far[(i, end)]
                far_geom[(i, end)] = max(far, corner_reach.get((i, end), 0.0))
                cross_far[(i, end)] = max(crossing, corner_cross.get((i, end), 0.0))

    approaches, extra_fills, need = crossing_layout(m, node_parts, cross_far)
    for node, polys in extra_fills.items():
        node_fills[node] = list(node_fills[node]) + polys
    for key, far in far_geom.items():
        set_reach(key[0], key[1], max(far, need.get(key, 0.0)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def regroup():
        """Union the zones joined by swallowed edges; strip ranges of the others."""
        parent.clear()
        parent.update({node: node for node in zone_nodes})
        k0, k1 = np.zeros(len(net.edges), int), n_st - 1
        whole = np.zeros(len(net.edges), bool)
        for i, e in enumerate(net.edges):
            r0, r1 = reach.get((i, 0), 0), reach.get((i, 1), 0)
            a = m.ptr[i]
            short = (i, 0) in reach and (i, 1) in reach and m.s[a + n_st[i] - 1 - r1] - m.s[a + r0] < G["zone_min_strip_m"]
            if (r0 + r1 >= n_st[i] - 1 and (r0 or r1)) or short or i in internal:
                whole[i] = True                             # the zones swallow the whole edge
                for nd in (e["a"], e["b"]):                 # (through a plain node too: two zones swallowing
                    parent.setdefault(nd, nd)               # the two pieces of one road become one)
                parent[find(e["a"])] = find(e["b"])
            else:
                k0[i], k1[i] = r0, n_st[i] - 1 - r1
        for n1, n2 in forced:                               # zones that share pavement are one zone
            parent[find(n1)] = find(n2)
        return k0, k1, whole

    parent, forced = {}, []
    k0, k1, whole = regroup()
    # a zone made of several nodes: each road also has to clear the pieces of the junction's other nodes
    for _ in range(3):
        members = defaultdict(list)
        for (i, end) in reach:
            node = net.edges[i]["a" if end == 0 else "b"]
            members[find(node)].append((i, end))
        grown = False
        for ends in members.values():
            if len({net.edges[i]["a" if end == 0 else "b"] for i, end in ends}) < 2:
                continue
            pieces = {}
            for i, end in ends:
                ka, kb = (0, n_st[i] - 1) if whole[i] else ((0, k0[i]) if end == 0 else (k1[i], n_st[i] - 1))
                if kb > ka:
                    pieces[(i, end)] = ribbon(m, i, ka, kb)
            for i, end in ends:
                if whole[i]:
                    continue
                poly, line = search[(i, end)]
                far = reach_m[(i, end)]
                for (j, ej), other in pieces.items():
                    if j != i:
                        far = max(far, _overlap_reach(poly, other, line))
                if far > reach_m[(i, end)] + 0.01:
                    set_reach(i, end, far)
                    grown = True
        if not grown:
            break
        k0, k1, whole = regroup()
    # footprints of different roads lying on each other where no zone covers both (a ramp running on beside
    # the next piece of its carriageway, past the node where the zone search stopped; two zones reaching into
    # each other): that pavement would be built twice. A strip in such a pair is taken into a zone over the
    # overlap, and the zones involved become one.
    m.footprint_overlaps, m.footprint_left = [], []
    for _ in range(6):
        items = []
        for i, e in enumerate(net.edges):
            if whole[i]:
                items.append((i, 0, n_st[i] - 1, find(e["a"])))
                continue
            if k1[i] > k0[i]:
                items.append((i, k0[i], k1[i], None))
            if (i, 0) in reach and k0[i] > 0:
                items.append((i, 0, k0[i], find(e["a"])))
            if (i, 1) in reach and k1[i] < n_st[i] - 1:
                items.append((i, k1[i], n_st[i] - 1, find(e["b"])))
        hits = footprint_overlaps(m, items)
        m.footprint_overlaps.append(len(hits))
        if not hits:
            break
        for ka, kb, shared in hits:
            pts = shapely.points(shapely.get_coordinates(shared))
            nodes = []
            for e, _, _, tag in (items[ka], items[kb]):
                if tag is not None:
                    nodes.append(tag)                       # a zone piece: its zone joins the other side's
                    continue
                a, b = m.rng(e)
                along = shapely.line_locate_point(LineString(m.xy[a:b]), pts)
                length = float(m.s[b - 1] - m.s[a])
                end = 0 if along.mean() < length / 2 else 1
                far = float(along.max()) if end == 0 else length - float(along.min())
                key = (e, end)
                node = net.edges[e]["a" if end == 0 else "b"]
                nodes.append(node)
                if node not in node_fills:
                    node_fills[node] = []
                    zone_nodes.append(node)
                if key not in search:
                    search[key] = (ribbon(m, e, 0, b - a - 1), LineString(m.xy[a:b] if end == 0 else m.xy[a:b][::-1]))
                if far > reach_m.get(key, -1.0):
                    set_reach(e, end, far)
            forced.append(tuple(nodes))
        k0, k1, whole = regroup()
    else:
        m.footprint_left = [np.asarray(g.representative_point().coords[0]) for _, _, g in hits]
    groups = defaultdict(list)
    for i, e in enumerate(net.edges):
        if whole[i]:
            node = e["a"] if e["a"] in parent else e["b"]
            groups[find(node)].append((i, 0, n_st[i] - 1))
            k0[i], k1[i] = 1, 0
            continue
        if (i, 0) in reach:
            groups[find(e["a"])].append((i, 0, k0[i]))
        if (i, 1) in reach:
            groups[find(e["b"])].append((i, k1[i], n_st[i] - 1))
    fills = defaultdict(list)
    for node in zone_nodes:
        if find(node) in groups:
            fills[find(node)] += node_fills.get(node, [])
    # a junction's id is the smallest OSM node id among its nodes: stable from build to build
    # (the union-find representative depends on the order the zones were joined)
    members = defaultdict(list)
    for node in parent:
        members[find(node)].append(node)
    canon = {g: min(members[g]) if members[g] else g for g in groups}
    return (k0, k1, {canon[g]: p for g, p in groups.items()}, {canon[g]: f for g, f in fills.items() if g in canon},
            approaches)


def project(m, i, pts, k0, k1):
    """Each point's position relative to edge i (stations k0..k1): (surface z there, offset, how far outside)."""
    a = m.ptr[i]
    idx = np.arange(a + k0, a + k1 + 1)
    p0, p1 = m.xy[idx[:-1]], m.xy[idx[1:]]
    ab = p1 - p0
    t = np.clip(((pts[:, None, :] - p0[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-12)[None], 0.0, 1.0)
    q = p0[None] + ab[None] * t[:, :, None]
    d2 = ((pts[:, None, :] - q) ** 2).sum(2)
    j = d2.argmin(1)
    rows = np.arange(len(pts))
    tt = t[rows, j]
    lerp = lambda arr: arr[idx[j]] * (1 - tt) + arr[idx[j + 1]] * tt
    nrm = m.nrm[idx[j]] * (1 - tt[:, None]) + m.nrm[idx[j + 1]] * tt[:, None]
    off = ((pts - q[rows, j]) * nrm).sum(1)
    dist = np.sqrt(d2[rows, j])
    outside = np.maximum(dist - np.where(off >= 0, lerp(m.wl), lerp(m.wr)), 0.0)
    return lerp(m.z) + lerp(m.cross) * off, off, outside


def zone_height(m, pieces, pts):
    """Height of the merged surface at points of a zone: each road's own plane, weighted towards the road
    the point actually lies on."""
    num, den = np.zeros(len(pts)), np.zeros(len(pts))
    for i in sorted({p[0] for p in pieces}):
        z, _, outside = project(m, i, pts, 0, m.ptr[i + 1] - m.ptr[i] - 1)
        w = 1.0 / (outside + 0.2) ** 2
        num += w * z
        den += w
    return num / den


def vertex_normals(verts, tris):
    n = np.zeros_like(verts)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def strip(m, i, k0, k1):
    """Regular strip of edge i over stations k0..k1: (verts, tris), 2 vertices per station (left, right)."""
    idx = np.arange(m.ptr[i] + k0, m.ptr[i] + k1 + 1)
    verts = np.empty((2 * len(idx), 3))
    verts[0::2], verts[1::2] = m.left(idx), m.right(idx)
    q = np.arange(len(idx) - 1) * 2
    tris = np.concatenate([np.stack([q, q + 1, q + 3], -1), np.stack([q, q + 3, q + 2], -1)])
    return verts, tris


def _on_segments(xy, seg, tol=0.003):
    """For points xy (n, 2): index of the segment (k, 2, 2) each lies on (within tol), else -1; and its parameter."""
    if not len(seg) or not len(xy):
        return np.full(len(xy), -1), np.zeros(len(xy))
    a, d = seg[None, :, 0], seg[None, :, 1] - seg[None, :, 0]
    t = np.clip(((xy[:, None] - a) * d).sum(2) / np.maximum((d * d).sum(2), 1e-12), 0.0, 1.0)
    dist = np.hypot(*(a + d * t[..., None] - xy[:, None]).transpose(2, 0, 1))
    j = dist.argmin(1)
    rows = np.arange(len(xy))
    return np.where(dist[rows, j] < tol, j, -1), t[rows, j]


def _clean_ring(ring, seg):
    """Outline ring (k, 2) made fit for meshing: without the vertices that only split a strip's end line (so
    each cut is one edge again), and simplified (Douglas-Peucker, zone_mesh simplify_m) between the corners of
    the strip ends, which are kept exactly. Vertices within 10 cm of a strip's end line are put onto it, so
    the surface meets the strip along the whole line (no hairline notches left by the boolean operations)."""
    j, t = _on_segments(ring, seg, 0.10)
    if (j >= 0).any():
        ring = ring.copy()
        ring[j >= 0] = seg[j[j >= 0], 0] + (seg[j[j >= 0], 1] - seg[j[j >= 0], 0]) * t[j >= 0, None]
    on, _ = _on_segments(ring, seg)
    prev, nxt = np.roll(on, 1), np.roll(on, -1)
    corner = np.zeros(len(ring), bool)
    if len(seg):
        ends = seg.reshape(-1, 2)
        corner = np.hypot(ring[:, None, 0] - ends[None, :, 0], ring[:, None, 1] - ends[None, :, 1]).min(1) < 0.003
    keep = corner | (on < 0) | (prev != on) | (nxt != on)
    ring, corner = ring[keep], corner[keep]
    n = len(ring)
    if n < 4:
        return ring
    split = np.flatnonzero(corner)
    if len(split) < 2:
        far = int(np.argmax(np.hypot(*(ring - ring[split[0] if len(split) else 0]).T)))
        split = np.unique(np.r_[split if len(split) else [0], far])
    keep = np.zeros(n, bool)
    keep[split] = True
    for a, b in zip(split, np.r_[split[1:], split[0] + n]):
        idx = np.arange(a, b + 1) % n
        keep[idx[simplify(ring[idx], G["zone_mesh"]["simplify_m"])]] = True
    return ring[keep]


def _densify(ring, step):
    out = []
    for p, q in zip(ring, np.roll(ring, -1, 0)):
        n = int(np.ceil(np.hypot(*(q - p)) / step))
        out.append(p + (q - p) * (np.arange(max(n, 1)) / max(n, 1))[:, None])
    return np.vstack(out)


def _resample(ring, step):
    if len(ring) < 3:                                # a ring that collapsed to nothing in an inward offset
        return np.zeros((0, 2))
    closed = np.vstack([ring, ring[:1]])
    length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    t = np.linspace(0.0, length[-1], max(int(length[-1] / step), 3), endpoint=False)
    return np.column_stack([np.interp(t, length, closed[:, 0]), np.interp(t, length, closed[:, 1])])


def _cdt(poly):
    tri = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    return shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3] if len(tri) else np.zeros((0, 3, 2))


def mesh_outline(poly):
    """The outline as the close-up mesh has it: every ring divided to at most zone_mesh edge_m."""
    step = G["zone_mesh"]["edge_m"]
    return Polygon(_densify(np.asarray(poly.exterior.coords)[:-1], step),
                   [_densify(np.asarray(r.coords)[:-1], step) for r in poly.interiors])


def triangulate(poly, refine=True):
    """Triangles (t, 3, 2) covering a polygon exactly (constrained Delaunay: every outline edge is kept).

    refine: the outline is divided (mesh_outline) and interior points are added - rings at the zone_mesh
    levels_m distances in from the outline, then a hexagonal grid (grid_m, by the polygon's size) - so the
    surface has no slivers and follows its height field closely. The interior points enter the constrained
    triangulation as tiny holes that are collapsed back to points afterwards. Without refine: the outline's
    own constrained triangulation (far levels of detail)."""
    from scipy.spatial import cKDTree
    if not refine:
        return _cdt(poly)
    cfg = G["zone_mesh"]
    poly = mesh_outline(poly)
    if not poly.is_valid:
        return _cdt(poly.buffer(0))
    spacing = float(np.clip(np.sqrt(poly.area) / 4.0, *cfg["grid_m"]))
    pts, last = [], 0.0
    for d, step in cfg["levels_m"]:
        if d >= 0.55 * spacing:
            break
        for part in shapely.get_parts(poly.buffer(-d)):
            if part.geom_type == "Polygon":
                for r in [part.exterior] + list(part.interiors):
                    pts.append(_resample(np.asarray(r.coords)[:-1], step))
        last = d
    inner = poly.buffer(-max(0.55 * spacing, last + 0.6 * spacing))
    if not inner.is_empty:
        x0, y0, x1, y1 = inner.bounds
        dy = spacing * 0.866
        gy = np.arange(y0, y1 + dy, dy)
        X, Y = np.meshgrid(np.arange(x0, x1 + spacing, spacing), gy)
        X = (X + (np.arange(len(gy)) % 2)[:, None] * spacing / 2).ravel()
        Y = Y.ravel()
        ok = shapely.contains_xy(inner, X, Y)
        pts.append(np.column_stack([X[ok], Y[ok]]))
    P = np.vstack(pts) if pts else np.zeros((0, 2))
    if len(P):
        P = P[shapely.contains_xy(poly.buffer(-0.2), P[:, 0], P[:, 1])]
    if len(P):
        keep = np.ones(len(P), bool)
        for a, b in cKDTree(P).query_pairs(0.3):
            if keep[a] and keep[b]:
                keep[b] = False
        P = P[keep]
    if not len(P):
        return _cdt(poly)
    eps = 1e-3
    holes = [np.array([[x, y - eps], [x + eps, y + eps], [x - eps, y + eps]]) for x, y in P]
    xy = _cdt(Polygon(poly.exterior.coords, [r.coords for r in poly.interiors] + holes))
    flat = xy.reshape(-1, 2)
    d, j = cKDTree(P).query(flat, distance_upper_bound=3 * eps)
    hit = np.isfinite(d)
    flat[hit] = P[j[hit]]
    xy = flat.reshape(-1, 3, 2)
    u, v = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    return xy[np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) > 1e-6]


def zone_outline(m, pieces, kind, fills=(), k0=None, k1=None):
    """The outline of a junction zone: one polygon set covering the footprints of its pieces and the corner
    fills of its nodes, closed by zone_close_m (gores: fillet_merge_m) against slivers between them, cut back
    where plain strips continue, small holes filled. Returns None if degenerate, else a dict with
      parts  [Polygon]                          the surface, cleaned (each strip end is a single edge)
      cuts   [(left point, right point)]        the cross-sections where plain strips attach, and the end
                                                caps of roads that end at the zone (joins: False for those)
      legs   [(edge, station, step)]            for those cuts: the edge, its station index and on which
                                                side the strip lies (-1: lower stations, the zone is ahead)
    """
    polys, cuts, joins, beyond, beyond_of, legs = [], [], [], [], [], []
    for i, ka, kb in pieces:
        if kb <= ka:
            continue
        polys.append(ribbon(m, i, ka, kb))
        n = m.ptr[i + 1] - m.ptr[i]
        for k, step in ((ka, -1), (kb, 1)):
            at_node = k in (0, n - 1) and (k == 0) == (step == -1)      # the piece ends at a graph node
            if not at_node:                                 # the edge's own plain strip continues from here
                lo = 0 if k0 is None else int(k0[i])           # (not past the strip's far end)
                hi = n - 1 if k1 is None else int(k1[i])
                if step == -1 and max(k - 3, lo) < k:
                    beyond.append(ribbon(m, i, max(k - 3, lo), k))
                    beyond_of.append((i, m.ptr[i] + k))
                elif step == 1 and min(k + 3, hi) > k:
                    beyond.append(ribbon(m, i, k, min(k + 3, hi)))
                    beyond_of.append((i, m.ptr[i] + k))
                cuts.append(_cross_section(m, i, k))
                joins.append(True)
                legs.append((i, k, step))
                continue
            node = m.net.edges[i]["a" if k == 0 else "b"]
            if not any(node in (m.net.edges[j]["a"], m.net.edges[j]["b"]) for j, _, _ in pieces if j != i):
                # another road continues past this node (its strip starts here: the zone stops at its first
                # cross-section), or nothing does
                cont = False
                for j, end_j in m.net.node_ends[node]:
                    if j == i or k0 is None or k0[j] >= k1[j]:
                        continue
                    nj = m.ptr[j + 1] - m.ptr[j]
                    if end_j == 0 and k0[j] == 0:
                        beyond.append(ribbon(m, j, 0, min(3, int(k1[j]))))
                        beyond_of.append((j, m.ptr[j]))
                        kj = 0
                    elif end_j == 1 and k1[j] == nj - 1:
                        beyond.append(ribbon(m, j, max(nj - 4, int(k0[j])), nj - 1))
                        beyond_of.append((j, m.ptr[j] + nj - 1))
                        kj = nj - 1
                    else:
                        continue
                    cuts.append(_cross_section(m, j, kj))
                    joins.append(True)
                    # the two end lines differ a little (each square to its own road): cover the sliver between them
                    caps = np.array([p[:2] for p in _cross_section(m, i, k) + _cross_section(m, j, kj)])
                    polys.append(shapely.convex_hull(shapely.multipoints(caps)))
                    cont = True
                if not cont:
                    cuts.append(_cross_section(m, i, k))
                    joins.append(False)                     # the road simply ends here: an end cap, no strip
    if not polys:
        return None
    union = shapely.unary_union(polys + [f for f in fills if f is not None])
    radius = G["fillet_merge_m"] if kind == "merge" else G["zone_close_m"]
    shape = shapely.unary_union([union.buffer(radius, quad_segs=3).buffer(-radius, quad_segs=3), union])
    if beyond:
        cut_away = []
        for strip, (j, st) in zip(beyond, beyond_of):
            # the strip takes over its own pavement from here - not that of another road of the zone that lies
            # at another level there (a ramp beside a carriageway that has dived away below it)
            for i, ka, kb in pieces:
                if i == j or kb <= ka:
                    continue
                piece = ribbon(m, i, ka, kb)
                shared = shapely.intersection(strip, piece)
                if shared.is_empty or shared.area < 0.2:
                    continue
                c = np.asarray(shared.representative_point().coords[0])
                a = m.ptr[i]
                near = a + ka + int(np.hypot(*(m.xy[a + ka:a + kb + 1] - c).T).argmin())
                if abs(m.z[near] - m.z[st]) > G["zone_level_m"]:
                    strip = shapely.difference(strip, piece)
            cut_away.append(strip)
        shape = shapely.difference(shape, shapely.unary_union(cut_away))
    seg = np.array([[c[0][:2], c[1][:2]] for c in cuts]).reshape(-1, 2, 2)
    parts = []
    for p in shapely.get_parts(shape):
        if p.geom_type != "Polygon" or p.area <= 0.5:
            continue
        if kind == "merge":
            holes = [r for r in p.interiors if Polygon(r).area >= G["zone_hole_min_m2"]]
        else:
            # inside an intersection only a real traffic island stays open: slivers of median and small
            # leftovers between the roads' footprints are pavement
            holes = [r for r in p.interiors if Polygon(r).area >= G["zone_island_min_m2"]
                     and not Polygon(r).buffer(-G["zone_island_min_width_m"] / 2).is_empty]
        rings = [_clean_ring(np.asarray(r.coords)[:-1], seg) for r in [p.exterior] + holes]
        if len(rings[0]) < 3:
            continue
        q = Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3])
        if q.is_valid:
            parts.append(shapely.geometry.polygon.orient(q, 1.0))
            continue
        # the simplified ring touches itself somewhere (a hairline median gap): keep every polygon of its repair
        todo = [shapely.make_valid(q)]
        while todo:
            g = todo.pop()
            if g.geom_type == "Polygon":
                if g.area > 0.5:
                    parts.append(shapely.geometry.polygon.orient(g, 1.0))
            elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
                todo += list(shapely.get_parts(g))
    if not parts:
        return None
    return {"parts": parts, "cuts": cuts, "legs": legs, "joins": joins}


def zone_mesh(m, pieces, outline):
    """Surface of a junction zone from its outline: verts / tris for the close-up level (refined, see
    triangulate), verts_far / tris_far for the far levels (the outline's own triangulation), rings (closed
    outline loops with heights, pavement on the left). Heights: zone_height, except on the strip ends, which
    take the strip's own end line exactly (corners and any point between them), so strip and zone meet
    without a step."""
    cuts = outline["cuts"]
    seg = np.array([[c[0][:2], c[1][:2]] for c in cuts]).reshape(-1, 2, 2)
    seg_z = np.array([[c[0][2], c[1][2]] for c in cuts]).reshape(-1, 2)

    def heights(xy):
        z = zone_height(m, pieces, xy)
        j, t = _on_segments(xy, seg)
        on = j >= 0
        if on.any():
            xy = xy.copy()
            xy[on] = seg[j[on], 0] + (seg[j[on], 1] - seg[j[on], 0]) * t[on, None]
            z[on] = seg_z[j[on], 0] + (seg_z[j[on], 1] - seg_z[j[on], 0]) * t[on]
        return np.column_stack([xy, z])

    def mesh(refine):
        all_v, all_t = [], []
        for poly in outline["parts"]:
            xy = triangulate(poly, refine)
            if not len(xy):
                continue
            u, v = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
            area2 = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            xy = xy[np.abs(area2) > 1e-4]
            area2 = area2[np.abs(area2) > 1e-4]
            xy[area2 < 0] = xy[area2 < 0][:, ::-1]
            pts, inverse = np.unique(np.round(xy.reshape(-1, 2), 4), axis=0, return_inverse=True)
            all_t.append(inverse.reshape(-1, 3) + sum(len(p) for p in all_v))
            all_v.append(pts)
        if not all_v:
            return None, None
        verts, tris = heights(np.vstack(all_v)), np.vstack(all_t).astype(np.int64)
        p = verts[tris]                              # slivers that snapping to a strip's end line turned over
        u, v = p[:, 1, :2] - p[:, 0, :2], p[:, 2, :2] - p[:, 0, :2]
        tris = tris[u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] > 1e-6]
        if refine and len(tris):
            # each road brings its own height: two carriageways of one road may differ by a few decimetres, and
            # where the surface crosses from one to the other (a paved median under a crosswalk) the blend
            # would be a ridge a metre wide. The interior is relaxed towards its neighbours; the outline, which
            # the strips, kerbs and the terrain fit rely on, stays as it is
            e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
            pairs, count = np.unique(e, axis=0, return_counts=True)
            fixed = np.zeros(len(verts), bool)
            fixed[pairs[count == 1].ravel()] = True
            free = ~fixed
            if free.any():
                degree = np.zeros(len(verts))
                np.add.at(degree, pairs[:, 0], 1.0)
                np.add.at(degree, pairs[:, 1], 1.0)
                z = verts[:, 2].copy()
                for _ in range(G["zone_mesh"]["relax_rounds"]):
                    total = np.zeros(len(verts))
                    np.add.at(total, pairs[:, 0], z[pairs[:, 1]])
                    np.add.at(total, pairs[:, 1], z[pairs[:, 0]])
                    z[free] += 0.5 * (total[free] / np.maximum(degree[free], 1.0) - z[free])
                verts[:, 2] = z
        return verts, tris

    verts, tris = mesh(True)
    if verts is None:
        return None
    verts_far, tris_far = mesh(False)
    rings, holes = [], []
    for poly in outline["parts"]:
        fine = mesh_outline(poly)
        for k, ring in enumerate([fine.exterior] + list(fine.interiors)):
            rings.append(heights(np.asarray(ring.coords)[:-1]))
            holes.append(k > 0)
    if verts_far is None:
        verts_far, tris_far = verts, tris
    return {"verts": verts, "tris": tris, "verts_far": verts_far, "tris_far": tris_far, "rings": rings, "cuts": cuts,
            "holes": holes}


def patch(m, pieces, kind, fills=(), k0=None, k1=None):
    """One surface for a junction zone (zone_outline + zone_mesh); None if degenerate."""
    outline = zone_outline(m, pieces, kind, fills, k0, k1)
    return None if outline is None else zone_mesh(m, pieces, outline)


def zone_kind(m, pieces):
    """'merge' for a one-way split or join (ramp gore), 'cross' for an intersection."""
    edges = {p[0] for p in pieces}
    return "merge" if all(m.net.edges[i]["oneway"] for i in edges) and len(edges) <= 4 else "cross"
