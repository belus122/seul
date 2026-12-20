"""Vertical profile of the whole road network, solved as one system.

There is no surveyed road elevation in the sources, so heights are MODELLED:

    ground roads   follow the terrain (upper envelope across the road width), smoothed
    bridges        rise from their abutments at a limited grade to a typical clearance,
                   and must clear whatever they cross (roads, water, ground)
    tunnels        run smoothly between their portals, below the surface and below
                   whatever they pass under; approaches dip into an open trench if needed

All of it is one sparse least-squares problem over every station of the network
(junction nodes are single unknowns, so roads that meet share one height), with
lower/upper bounds enforced by an active-set loop. Bounds are spread along the
network at the class's maximum grade, which is what makes approaches ramp up to a
bridge or down to an underpass instead of stepping.

Official spot heights that lie on bridge decks (the ones the terrain build rejected
as "not ground") are real measurements; they can be fed in as observations.
"""
import numpy as np
import rasterio
import shapely
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu

from stg import contour
from stg.config import CFG, ROOT, SPACING

from .config import R
from .network import STRUCT_RANK

P = R["profile"]
PROCESSED = ROOT / "data" / "processed"


class Terrain:
    """Terrain rasters the road model reads. `top` = ground, or the water surface where there is water."""

    def __init__(self):
        def read(name):
            with rasterio.open(PROCESSED / name) as ds:
                return ds.read(1)
        self.extent = CFG["master_extent"]
        self.dem = read("master_dem.tif")
        self.water = read("master_water.tif") > 0
        level = read("master_waterlevel.tif")
        self.top = np.where(self.water & np.isfinite(level), level, self.dem).astype(np.float32)

    def sample(self, grid, xy):
        return contour.sample_bilinear(grid, self.extent, SPACING, xy[:, 0], xy[:, 1])

    def on_water(self, xy):
        col = np.clip(np.round((xy[:, 0] - self.extent["e_min"]) / SPACING).astype(int), 0, self.water.shape[1] - 1)
        row = np.clip(np.round((self.extent["n_max"] - xy[:, 1]) / SPACING).astype(int), 0, self.water.shape[0] - 1)
        return self.water[row, col]


def across(terrain, st, half_width):
    """(highest, median) terrain across the road width at every station."""
    samples = np.stack([terrain.sample(terrain.top, st["xy"] + st["nrm"] * (half_width * f)[:, None])
                        for f in (-1.0, -0.5, 0.0, 0.5, 1.0)])
    return np.nanmax(samples, axis=0), np.nanmedian(samples, axis=0)


def find_crossings(net, st):
    """Grade-separated crossings: centrelines that intersect without sharing a node there.

    Returns arrays (upper station, lower station, upper edge, lower edge) and a list of
    same-level crossings that cannot be ordered (source data problems, reported not fixed).
    """
    ptr = st["ptr"]
    lines = np.array([shapely.LineString(st["xy"][ptr[i]:ptr[i + 1]]) for i in range(len(net.edges))], dtype=object)
    tree = shapely.STRtree(lines)
    a, b = tree.query(lines, predicate="intersects")
    keep = a < b
    upper, lower, eu, el, unordered = [], [], [], [], []
    for i, j in zip(a[keep], b[keep]):
        ei, ej = net.edges[i], net.edges[j]
        shared = {ei["a"], ei["b"]} & {ej["a"], ej["b"]}
        pts = shapely.get_coordinates(shapely.intersection(lines[i], lines[j]))
        for p in pts:
            if any(np.hypot(*(np.array(net.node_xy[n]) - p)) < 1.0 for n in shared):
                continue                                           # they simply meet at a node
            si = ptr[i] + int(np.argmin(np.hypot(*(st["xy"][ptr[i]:ptr[i + 1]] - p).T)))
            sj = ptr[j] + int(np.argmin(np.hypot(*(st["xy"][ptr[j]:ptr[j + 1]] - p).T)))
            ri = ei["layer"] * 10 + STRUCT_RANK[ei["struct"]] * 5
            rj = ej["layer"] * 10 + STRUCT_RANK[ej["struct"]] * 5
            if ri == rj:
                unordered.append({"edges": [ei["way"], ej["way"]], "easting": float(p[0]), "northing": float(p[1]),
                                  "struct": ei["struct"], "layer": ei["layer"]})
                continue
            hi, lo, ehi, elo = (si, sj, i, j) if ri > rj else (sj, si, j, i)
            upper.append(hi), lower.append(lo), eu.append(ehi), el.append(elo)
    return np.array(upper, int), np.array(lower, int), np.array(eu, int), np.array(el, int), unordered


def _spread(seed, graph_g, n, sign):
    """Spread a bound along the network at maximum grade.

    sign=+1: upper bound  U(s') = min_s U(s) + grade * dist      (an underpass pulls its approaches down)
    sign=-1: lower bound  L(s') = max_s L(s) - grade * dist      (a bridge lifts its approaches)
    """
    ok = np.isfinite(seed)
    if not ok.any():
        return seed
    value = sign * seed[ok]
    shift = value.min() - 1.0
    idx = np.nonzero(ok)[0]
    src = sparse.csr_matrix((value - shift, (np.full(len(idx), n), idx)), shape=(n + 1, n + 1))
    g = sparse.bmat([[graph_g, None], [None, sparse.csr_matrix((1, 1))]], format="csr") + src
    dist = csgraph.dijkstra(g, directed=True, indices=n)[:n]
    return sign * (dist + shift)


def solve(net, st, terrain, deck_obs=None):
    """Heights for every station. Returns (z, info dict of per-station arrays and statistics)."""
    edges, ptr, n_st = net.edges, st["ptr"], len(st["xy"])
    node_index = {node: k for k, node in enumerate(net.node_ends)}
    unk = np.empty(n_st, int)
    count = len(node_index)
    for i, e in enumerate(edges):
        a, b = ptr[i], ptr[i + 1]
        unk[a], unk[b - 1] = node_index[e["a"]], node_index[e["b"]]
        unk[a + 1:b - 1] = count + np.arange(b - a - 2)
        count += b - a - 2
    n = count

    per = lambda key, dtype=float: np.repeat(np.array([e[key] for e in edges], dtype), np.diff(ptr))
    struct = per("struct", object)
    is_bridge, is_tunnel = struct == "bridge", struct == "tunnel"
    is_ground = ~is_bridge & ~is_tunnel
    half, grade, layer = per("half_width"), per("grade_max"), per("layer")
    smooth_len, cut_allow = per("smooth_len"), np.where(per("expressway", bool), P["max_cut_expressway_m"], P["max_cut_urban_m"])
    env, centre = across(terrain, st, half)
    wet = terrain.on_water(st["xy"])

    # tributary length of each station, and the station graph
    ds = np.zeros(n_st)
    first, second = [], []
    for i in range(len(edges)):
        a, b = ptr[i], ptr[i + 1]
        d = np.diff(st["s"][a:b])
        ds[a:b - 1] += d / 2
        ds[a + 1:b] += d / 2
        first.append(np.column_stack([np.arange(a, b - 1), np.arange(a + 1, b), d]))
        if b - a > 2:
            second.append(np.column_stack([np.arange(a, b - 2), np.arange(a + 1, b - 1), np.arange(a + 2, b), d[:-1], d[1:]]))
    for (i, end), (j, end_j) in st["partners"].items():            # vertical continuity through junctions
        a, b = ptr[i], ptr[i + 1]
        c, d = ptr[j], ptr[j + 1]
        if b - a < 2 or d - c < 2:
            continue
        mine = (a + 1, a) if end == 0 else (b - 2, b - 1)          # (inner station, node station)
        theirs = c + 1 if end_j == 0 else d - 2
        second.append(np.array([[theirs, mine[1], mine[0], abs(st["s"][theirs] - st["s"][c if end_j == 0 else d - 1]),
                                 abs(st["s"][mine[0]] - st["s"][mine[1]])]]))
    first, second = np.vstack(first), np.vstack(second)
    i0, i1, d01 = unk[first[:, 0].astype(int)], unk[first[:, 1].astype(int)], np.maximum(first[:, 2], 0.2)
    link_grade = np.minimum(grade[first[:, 0].astype(int)], grade[first[:, 1].astype(int)])
    graph_g = sparse.coo_matrix((np.r_[link_grade * d01, link_grade * d01], (np.r_[i0, i1], np.r_[i1, i0])),
                                shape=(n, n)).tocsr()
    graph_d = sparse.coo_matrix((np.r_[d01, d01], (np.r_[i0, i1], np.r_[i1, i0])), shape=(n, n)).tocsr()

    def to_unknown(values, how):
        out = np.full(n, -np.inf if how == "max" else np.inf)
        (np.maximum if how == "max" else np.minimum).at(out, unk, values)
        return out

    def distance_from(mask_sources, mask_allowed):
        """Along-network distance (per unknown) from source stations, travelling only through allowed ones."""
        allowed = np.zeros(n, bool)
        allowed[unk[mask_allowed]] = True
        keep = allowed[i0] & allowed[i1]
        g = sparse.coo_matrix((np.r_[d01[keep], d01[keep]], (np.r_[i0[keep], i1[keep]], np.r_[i1[keep], i0[keep]])),
                              shape=(n, n)).tocsr()
        src = np.unique(unk[mask_sources])
        if len(src) == 0:
            return np.full(n, np.inf)
        return csgraph.dijkstra(g, directed=False, indices=src, min_only=True)

    # Abutments / portals: junction unknowns where a bridge (tunnel) meets something that is not one.
    kinds = [set() for _ in range(n)]
    for s_idx in np.concatenate([ptr[:-1], ptr[1:] - 1]):
        kinds[unk[s_idx]].add(struct[s_idx])
    mixed = lambda kind: np.array([kind in k and len(k) > 1 for k in kinds])
    abut_u, portal_u = mixed("bridge"), mixed("tunnel")
    d_abut = distance_from(abut_u[unk] & is_bridge, is_bridge)[unk]
    d_portal = distance_from(portal_u[unk] & is_tunnel, is_tunnel)[unk]
    d_abut[~is_bridge], d_portal[~is_tunnel] = 0.0, 0.0
    d_abut, d_portal = np.minimum(d_abut, 1e5), np.minimum(d_portal, 1e5)

    # Short pieces of ordinary road caught between two bridges are approach fills, not ground-level road.
    fill = np.zeros(n_st, bool)
    touches_bridge = np.zeros(n, bool)
    touches_bridge[unk[is_bridge]] = True
    for i, e in enumerate(edges):
        if e["struct"] == "ground" and e["length"] < P["fill_between_bridges_m"] \
                and touches_bridge[node_index[e["a"]]] and touches_bridge[node_index[e["b"]]]:
            fill[ptr[i]:ptr[i + 1]] = True

    def harmonic(mask, pins, fallback):
        """Straight-grade profile through a set of structures: Laplace along them, fixed at abutments / portals."""
        inside = mask[first[:, 0].astype(int)] & mask[first[:, 1].astype(int)]
        a, b, c = i0[inside], i1[inside], 1.0 / d01[inside]
        lap = sparse.coo_matrix((np.r_[c, c, -c, -c], (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(n, n))
        pin_w = np.where(pins, 1e3, 1e-7)
        fb = np.zeros(n)
        cnt = np.bincount(unk[mask], minlength=n)
        fb[cnt > 0] = np.bincount(unk[mask], fallback[mask], n)[cnt > 0] / cnt[cnt > 0]
        ground_at = np.bincount(unk, centre, n) / np.maximum(np.bincount(unk, minlength=n), 1)
        rhs = np.where(pins, 1e3 * ground_at, 1e-7 * fb)
        return splu((lap + sparse.diags(pin_w)).tocsc()).solve(rhs)[unk]

    # ---- targets and weights -------------------------------------------------------------------
    wide_water = wet & is_bridge
    typical = np.where(wide_water, P["clearance_water_m"],
                       P["clearance_land_m"] + P["clearance_per_layer_m"] * np.maximum(layer - 1, 0))
    over = centre + np.minimum(typical, P["abutment_height_m"] + grade * d_abut)
    under = centre - np.minimum(P["tunnel_depth_m"], grade * d_portal)
    base_bridge = harmonic(is_bridge, abut_u, over)
    base_tunnel = harmonic(is_tunnel, portal_u, under)
    target = np.where(is_ground, centre + P["ground_lift_m"], 0.0)
    target = np.where(is_bridge, np.maximum(base_bridge, over), target)
    target = np.where(is_tunnel, np.minimum(base_tunnel, under), target)
    weight = np.where(is_ground, 1.0, np.where(is_bridge, P["weight_bridge"], P["weight_tunnel"])) * ds
    weight[fill] = P["weight_bridge"] * ds[fill]
    if deck_obs is not None and len(deck_obs["station"]):
        target[deck_obs["station"]] = deck_obs["z"]
        weight[deck_obs["station"]] = P["weight_deck_observation"] * np.maximum(ds[deck_obs["station"]], 5.0)

    lower0 = np.where(is_ground, np.where(wet, centre + 0.3, env - cut_allow), -np.inf)
    lower0 = np.where(is_bridge, centre + np.where(wet, np.minimum(P["min_clear_water_m"], 0.3 + grade * d_abut),
                                                  np.minimum(P["min_clear_land_m"], 0.1 + grade * d_abut)), lower0)
    upper0 = np.where(is_tunnel, centre - np.minimum(P["tunnel_depth_m"], grade * d_portal), np.inf)

    cu, cl, ceu, cel, unordered = find_crossings(net, st)
    need = np.array([P["clear_under_bridge_m"] if edges[a]["struct"] == "bridge" or edges[b]["struct"] != "tunnel"
                     else P["clear_in_tunnel_m"] for a, b in zip(ceu, cel)]) if len(cu) else np.zeros(0)
    # who has to move: the bridge goes up, the tunnel goes down; ground stays on the ground
    lift_upper = np.array([edges[a]["struct"] == "bridge" or edges[b]["struct"] != "tunnel" for a, b in zip(ceu, cel)], bool)

    # ---- system matrix (data + smoothness) -----------------------------------------------------
    rows = []
    c0 = 2.0 / (second[:, 3] * (second[:, 3] + second[:, 4]))
    c2 = 2.0 / (second[:, 4] * (second[:, 3] + second[:, 4]))
    c1 = -(c0 + c2)
    m2 = smooth_len[second[:, 1].astype(int)] ** 4 * (second[:, 3] + second[:, 4]) / 2
    u = [unk[second[:, k].astype(int)] for k in range(3)]
    for ka, ca in zip(u, (c0, c1, c2)):
        for kb, cb in zip(u, (c0, c1, c2)):
            rows.append((ka, kb, m2 * ca * cb))
    m1 = P["lambda_grade"] / d01
    rows += [(i0, i0, m1), (i1, i1, m1), (i0, i1, -m1), (i1, i0, -m1)]
    smooth = sparse.coo_matrix((np.concatenate([r[2] for r in rows]),
                                (np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]))),
                               shape=(n, n)).tocsc()

    def least_squares(t, w):
        wu = np.bincount(unk, w, n)
        rhs = np.bincount(unk, w * t, n)
        return splu((smooth + sparse.diags(wu + 1e-9)).tocsc()).solve(rhs)

    z = least_squares(target, weight)[unk]
    pinned = np.zeros(n_st, int)
    history = []
    for round_ in range(P["rounds"]):
        lower_seed, upper_seed = lower0.copy(), upper0.copy()
        if len(cu):
            np.maximum.at(lower_seed, cu[lift_upper], (z[cl] + need)[lift_upper])
            np.minimum.at(upper_seed, cl[~lift_upper], (z[cu] - need)[~lift_upper])
        upper = _spread(to_unknown(upper_seed, "min"), graph_g, n, +1)[unk]
        lower = _spread(to_unknown(np.where(is_ground, -np.inf, lower_seed), "max"), graph_g, n, -1)[unk]
        lower = np.maximum(lower, lower_seed)                   # ground keeps its own floor, never spread
        trench = upper < lower                                  # an underpass approach has to cut into the ground
        lower = np.where(trench, -np.inf, lower)
        t, w = target.copy(), weight.copy()
        t = np.clip(t, np.where(np.isfinite(lower), lower, -1e9), np.where(np.isfinite(upper), upper, 1e9))
        for _ in range(P["active_set_iterations"]):
            z = least_squares(t, w)[unk]
            low, high = z < lower - 0.01, z > upper + 0.01
            if not (low.any() or high.any()):
                break
            t[low], t[high] = lower[low] + 0.03, upper[high] - 0.03
            w[low | high] = P["weight_hard"] * np.maximum(ds[low | high], 1.0)
            pinned[low], pinned[high] = 1, -1
        violation = float(np.maximum(lower - z, z - upper).max())
        sep = (z[cu] - z[cl] - need) if len(cu) else np.zeros(0)
        history.append({"round": round_, "bound_violation_max_m": round(violation, 3),
                        "crossings_short_of_clearance": int((sep < -0.05).sum())})
        if round_ and history[-1]["crossings_short_of_clearance"] == 0 and violation < 0.05:
            break

    slope = np.zeros(n_st)
    for i in range(len(edges)):
        a, b = ptr[i], ptr[i + 1]
        slope[a:b] = np.gradient(z[a:b], st["s"][a:b]) if b - a > 1 else 0.0
    info = {"env": env, "ground": centre, "wet": wet, "fill": fill, "d_abut": d_abut, "d_portal": d_portal,
            "slope": slope, "lower": lower, "upper": upper, "pinned": pinned,
            # open cut = ground-level road pulled below the surface by an underpass / tunnel it leads into
            "trench": is_ground & np.isfinite(upper) & (upper < env - 0.3) & (z < env - P["trench_depth_m"]),
            "base_bridge": base_bridge, "base_tunnel": base_tunnel, "target": target,
            "crossings": {"upper": cu, "lower": cl, "need": need, "separation": (z[cu] - z[cl]) if len(cu) else np.zeros(0)},
            "unordered_crossings": unordered, "history": history, "unknowns": n}
    return z, info
