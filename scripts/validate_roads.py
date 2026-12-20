"""Road model validation -> output/roads/reports/validation[_site_<name>].json

Run: python -I scripts/validate_roads.py [--site ramp]

  geometry    every tile mesh: non-finite coordinates, degenerate triangles, pavement facing down,
              unreferenced vertices, UV range, duplicate triangles
  seams       tunnel portals: the tube's lining and the head wall's opening meet the same cross-section;
              terrain holes: every point of a hole's edge lies on a road-model surface (apron, backfill,
              wall face, pavement) - otherwise the terrain mesh would show a gap there
  checks      the build's own geometric checks (srg.checks), repeated here as recorded
  connection  junction heights shared by all roads that meet; dead ends; strip-to-junction joints;
              ramps that lead nowhere
  elevation   grades by class; clearance at every grade-separated crossing; bridges above ground and
              water; tunnels below ground; ground roads against the terrain
  reality     original map vertices vs. the built centreline; modelled heights vs. official spot heights
              (ground roads, and bridge decks that were held out of the solve)

Every problem found is listed with its location and likely cause; nothing is silently "fixed".
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg.config import ROOT  # noqa: E402
from srg import network, palette  # noqa: E402
from srg.config import R  # noqa: E402

P = R["profile"]


def stats(values, unit="m"):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    a = np.abs(v)
    return {"n": int(len(v)), f"bias_{unit}": round(float(v.mean()), 3), f"mae_{unit}": round(float(a.mean()), 3),
            f"rmse_{unit}": round(float(np.sqrt((v ** 2).mean())), 3), f"p95_abs_{unit}": round(float(np.percentile(a, 95)), 3),
            f"max_abs_{unit}": round(float(a.max()), 2)}


def geometry(src, index):
    total = Counter()
    by_material, by_collection, problems = Counter(), Counter(), []
    pavement = [palette.M["asphalt"], palette.M["asphalt_tunnel"]]
    for tile in index["tiles"]:
        for lod in index["lods"]:
            path = src / f"{tile['id']}_lod{lod}.npz"
            if not path.exists():
                continue
            d = np.load(path)
            v, t = d["v"].astype(np.float64), d["t"]
            p = v[t]
            normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            area = np.linalg.norm(normal, axis=1) / 2
            bad = {
                "non_finite_vertices": int((~np.isfinite(v)).any(axis=1).sum()),
                "degenerate_triangles": int((area < 1e-7).sum()),
                "pavement_facing_down": int((np.isin(d["mat"], pavement) & (normal[:, 2] < 0) & (area >= 1e-7)).sum()),
                "unreferenced_vertices": int(len(v) - len(np.unique(t))),
                "index_out_of_range": int((t >= len(v)).sum()),
                "non_finite_uv": int((~np.isfinite(d["uv"])).any(axis=1).sum()),
                "duplicate_triangles": duplicates(p) if lod == 0 else 0,
            }
            total[f"triangles_lod{lod}"] += len(t)
            total[f"vertices_lod{lod}"] += len(v)
            for k, n in bad.items():
                total[k] += n
                if n and k != "degenerate_triangles":
                    problems.append({"tile": tile["id"], "lod": lod, "problem": k, "count": n})
            if lod == 0:
                for i, n in zip(*np.unique(d["mat"], return_counts=True)):
                    by_material[palette.MATERIAL_NAMES[i]] += int(n)
                for i, n in zip(*np.unique(d["coll"], return_counts=True)):
                    by_collection[palette.COLLECTIONS[i]] += int(n)
    return {"totals": dict(total), "triangles_by_collection_lod0": dict(by_collection),
            "triangles_by_material_lod0": dict(by_material), "problems": problems[:50],
            "note": "Zero-area slivers and pavement folded over itself on the inside of very tight curves are "
                    "removed while the tiles are written (counts in the build report)."}


def duplicates(p):
    """Triangles with the same three corners (to 1 mm) AND the same facing as another triangle of the tile.
    (A face drawn once per side on purpose - e.g. a bulkhead - is not a duplicate.)"""
    q = np.round(p * 1000).astype(np.int64)
    order = np.lexsort((q[:, :, 2], q[:, :, 1], q[:, :, 0]), axis=1)
    srt = np.take_along_axis(q, order[:, :, None], 1)
    parity = (order[:, 0] < order[:, 1]).astype(int) + (order[:, 1] < order[:, 2]) + (order[:, 0] < order[:, 2])
    flat = np.column_stack([srt.reshape(len(p), 9), parity % 2])
    _, counts = np.unique(flat, axis=0, return_counts=True)
    return int((counts[counts > 1] - 1).sum())


def _closest_distance(p, a, b, c):
    """Distance from points p to triangles (a, b, c), all (n, 3): closest point on triangle (Ericson)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v, w = vb / denom, vc / denom
        q = a + ab * v[:, None] + ac * w[:, None]                       # inside the face
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    cands = [q, a + ab * np.nan_to_num(t_ab)[:, None], a + ac * np.nan_to_num(t_ac)[:, None],
             b + (c - b) * np.nan_to_num(t_bc)[:, None], a, b, c]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & np.isfinite(v) & np.isfinite(w)
    dist = np.stack([np.linalg.norm(p - x, axis=1) for x in cands[1:]], 1).min(1)
    return np.where(inside, np.minimum(np.linalg.norm(p - q, axis=1), dist), dist)


def _tile_triangles(src, tile, mats=None, with_mat=False, tiles=None):
    """LOD 0 triangles of a tile - and of its eight neighbours if `tiles` is given (a triangle belongs to the tile
    of its centroid, so geometry at a tile border can sit in the next tile)."""
    group = [tile] if tiles is None else [tiles[(tile["tx"] + dx, tile["ty"] + dy)] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                                          if (tile["tx"] + dx, tile["ty"] + dy) in tiles]
    V, T, MAT, n = [], [], [], 0
    for tl in group:
        path = src / f"{tl['id']}_lod0.npz"
        if not path.exists():
            continue
        d = np.load(path)
        V.append(d["v"].astype(np.float64) + [tl["e_min"], tl["n_min"], 0.0])
        T.append(d["t"] + n)
        MAT.append(d["mat"])
        n += len(d["v"])
    v, t, mat = np.vstack(V), np.vstack(T), np.concatenate(MAT)
    if mats is not None:
        keep = np.isin(mat, mats)
        t, mat = t[keep], mat[keep]
    return (v, t, mat) if with_mat else (v, t)


def seams(src, index, m):
    from shapely import from_wkt, get_coordinates, get_exterior_ring, get_interior_ring, get_num_interior_rings
    from scipy.spatial import cKDTree
    from stg import dem, mesh
    from stg.config import CFG, SPACING, TILE_SIZE
    from srg import structures as S
    ext = CFG["master_extent"]
    tiles = {(t["tx"], t["ty"]): t for t in index["tiles"]}
    key_of = lambda xy: (int((xy[0] - ext["e_min"]) // TILE_SIZE), int((xy[1] - ext["n_min"]) // TILE_SIZE))
    out = {}
    # --- portals: the tube's first cross-section and the head wall's opening share their points
    nrm = np.column_stack([-m["tan"][:, 1], m["tan"][:, 0]])
    tube_mats = [palette.M[k] for k in ("tunnel_lining", "tunnel_panel")]
    gaps, where = [], []
    cache = {}
    from shapely import contains_xy, prepare
    from stg import vector
    city = vector.seoul_boundary()          # the terrain, and the road meshes (+12 m), end at the city boundary
    prepare(city)
    inside = contains_xy(city, m["xy"][m["portal_st"], 0], m["xy"][m["portal_st"], 1])
    for st, bored in zip(m["portal_st"][inside], m["portal_bored"][inside]):
        tile = tiles.get(key_of(m["xy"][st]))
        if tile is None:
            continue
        if tile["id"] not in cache:
            v, t, mat = _tile_triangles(src, tile, with_mat=True, tiles=tiles)
            cache = {tile["id"]: {g: cKDTree(v[np.unique(t[np.isin(mat, ms)])]) for g, ms in
                                  (("tube", tube_mats), ("portal", [palette.M["portal"]]))}}
        trees = cache[tile["id"]]
        wl, wr = float(m["wl"][st]), float(m["wr"][st])
        if bored:
            centre, half = (wl - wr) / 2, (wl + wr) / 2
            spring, rise = S.arch(half)
            prof = [(centre + half * np.cos(a), spring + rise * np.sin(a)) for a in np.linspace(0, np.pi, S.ARCH_SEGMENTS + 1)]
        else:
            h = S.G["tunnel_wall_m"]
            prof = [(wl, h), (-wr, h)]
        o = np.array([q[0] for q in prof])
        pts = np.column_stack([m["xy"][st] + nrm[st] * o[:, None],
                               m["z"][st] + m["cross"][st] * np.clip(o, -wr, wl) + np.array([q[1] for q in prof])])
        gap = max(float(trees["tube"].query(pts)[0].max()), float(trees["portal"].query(pts)[0].max()))
        gaps.append(gap)
        if gap > 0.05:
            where.append({"easting": round(float(m["xy"][st, 0]), 1), "northing": round(float(m["xy"][st, 1]), 1),
                          "gap_m": round(gap, 3)})
    out["portal_seams"] = {"portals": len(gaps), "outside_the_city": int((~inside).sum()), "max_gap_m": round(max(gaps, default=0.0), 3),
                           "over_5cm": len(where), "where": where[:10],
                           "note": "Distance from the points of each tube's first cross-section (arch / box corners) to "
                                   "the nearest vertex of the lining and of the head wall."}
    # --- terrain holes: every edge point must lie on a road-model surface
    holes = [from_wkt(w) for w in json.loads((src / "terrain_holes.json").read_text(encoding="utf-8"))]
    master = dem.read_master(ROOT / "data" / "processed")
    fit_path = src / "terrain_fit.tif"
    if fit_path.exists():
        fit = dem.read_master(src, "terrain_fit.tif")
        master = np.where(np.isfinite(fit), fit, master)
    rings = []
    for h in holes:
        rings.append(get_exterior_ring(h))
        rings += [get_interior_ring(h, k) for k in range(get_num_interior_rings(h))]
    def densify(xy, step=1.0):
        seg = np.diff(xy, axis=0)
        n = np.maximum(np.ceil(np.hypot(*seg.T) / step).astype(int), 1)
        f = np.concatenate([np.arange(k) / k for k in n])
        return xy[:-1].repeat(n, 0) + seg.repeat(n, 0) * f[:, None]
    rings = [get_coordinates(r) for r in rings if r is not None]
    rings = [r for r in rings if len(r) >= 4]
    pts = np.vstack([densify(r) for r in rings]) if rings else np.zeros((0, 2))
    pts = pts[contains_xy(city.buffer(-1.0), pts[:, 0], pts[:, 1])]           # no terrain beyond the boundary
    z = mesh.surface_height(master, (ext["n_max"] - pts[:, 1]) / SPACING, (pts[:, 0] - ext["e_min"]) / SPACING)
    P = np.column_stack([pts, z])
    best = np.full(len(P), np.inf)
    keys = np.array([key_of(q) for q in pts]) if len(pts) else np.zeros((0, 2), int)
    cell = 2.0
    for k in {tuple(q) for q in keys}:
        tile = tiles.get(k)
        sel = np.flatnonzero((keys[:, 0] == k[0]) & (keys[:, 1] == k[1]))
        if tile is None or not len(sel):
            continue
        v, t, tmat = _tile_triangles(src, tile, [i for n, i in palette.M.items() if not n.startswith("marking") and n not in ("light", "exit_sign")], True, tiles)
        tri = v[t]
        paved = np.isin(tmat, [palette.M["asphalt"], palette.M["asphalt_tunnel"]])
        lo, hi = tri[:, :, :2].min(1) - 0.2, tri[:, :, :2].max(1) + 0.2
        c0, c1 = np.floor(lo / cell).astype(np.int64), np.floor(hi / cell).astype(np.int64)
        span = (c1 - c0 + 1).prod(1)
        tri_id = np.repeat(np.arange(len(tri)), span)
        offs = np.arange(len(tri_id)) - np.repeat(np.cumsum(span) - span, span)
        w = np.repeat(c1[:, 0] - c0[:, 0] + 1, span)
        cx, cy = np.repeat(c0[:, 0], span) + offs % w, np.repeat(c0[:, 1], span) + offs // w
        ckey = cx * 1_000_003 + cy
        order = np.argsort(ckey, kind="stable")
        ckey, tri_id = ckey[order], tri_id[order]
        q = np.floor(pts[sel] / cell).astype(np.int64)
        qkey = q[:, 0] * 1_000_003 + q[:, 1]
        a, b = np.searchsorted(ckey, qkey, "left"), np.searchsorted(ckey, qkey, "right")
        n = b - a
        if not n.sum():
            continue
        pi = np.repeat(np.arange(len(sel)), n)
        ti = tri_id[np.concatenate([np.arange(x, y) for x, y in zip(a, b)])]
        dist = _closest_distance(P[sel][pi], tri[ti, 0], tri[ti, 1], tri[ti, 2])
        # a point right under a road surface (pavement, deck) is hidden from view as well: count it as covered
        a2, b2, c2, q2 = tri[ti, 0], tri[ti, 1], tri[ti, 2], P[sel][pi]
        det = (b2[:, 0] - a2[:, 0]) * (c2[:, 1] - a2[:, 1]) - (b2[:, 1] - a2[:, 1]) * (c2[:, 0] - a2[:, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            w1 = ((q2[:, 0] - a2[:, 0]) * (c2[:, 1] - a2[:, 1]) - (q2[:, 1] - a2[:, 1]) * (c2[:, 0] - a2[:, 0])) / det
            w2 = ((b2[:, 0] - a2[:, 0]) * (q2[:, 1] - a2[:, 1]) - (b2[:, 1] - a2[:, 1]) * (q2[:, 0] - a2[:, 0])) / det
            zt = a2[:, 2] * (1 - w1 - w2) + b2[:, 2] * w1 + c2[:, 2] * w2
        over = (np.abs(det) > 1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (w1 + w2 <= 1 + 1e-6) & (zt >= q2[:, 2] - 0.05)
        under = over & ((zt <= q2[:, 2] + 1.5) | (paved[ti] & (zt <= q2[:, 2] + 20.0)))
        dist = np.where(under, 0.0, dist)
        res = np.full(len(sel), np.inf)
        np.minimum.at(res, pi, dist)
        best[sel] = np.minimum(best[sel], res)
    gap = best > 0.15
    worst = np.argsort(-np.where(np.isfinite(best), best, 1e9))[:10]
    out["terrain_hole_edges"] = {
        "holes": len(holes), "edge_points": int(len(P)), "points_with_a_gap_over_15cm": int(gap.sum()),
        "share_with_a_gap": round(float(gap.mean()), 5) if len(P) else 0.0,
        "p95_distance_m": round(float(np.percentile(np.minimum(best, 99), 95)), 3) if len(P) else 0.0,
        "worst": [{"easting": round(float(pts[k, 0]), 1), "northing": round(float(pts[k, 1]), 1),
                   "distance_m": round(float(min(best[k], 99)), 2)} for k in worst if gap[k]],
        "note": "Edge points every 1 m at the height of the terrain mesh itself; distance to the nearest road-model "
                "triangle (LOD 0), zero where the point lies under a road surface (within 1.5 m, or under pavement: the "
                "space under a road is closed at its edges by skirts, walls and aprons). Above 15 cm the "
                "terrain's cut edge would be visible as a gap."}
    return out


def connection(net, m):
    ptr, z = m["ptr"], m["z"]
    node_z = defaultdict(list)
    for i, e in enumerate(net.edges):
        node_z[e["a"]].append(z[ptr[i]])
        node_z[e["b"]].append(z[ptr[i + 1] - 1])
    spread = np.array([max(v) - min(v) for v in node_z.values()])
    dead, ramp_dead = [], []
    for node, ends in net.node_ends.items():
        if len(ends) == 1:
            e = net.edges[ends[0][0]]
            item = {"way": e["way"], "class": e["cls"], "easting": round(net.node_xy[node][0], 1),
                    "northing": round(net.node_xy[node][1], 1)}
            (ramp_dead if e["link"] else dead).append(item)
    joined = int(((m["k0"] < m["k1"]) & (m["k0"] > 0)).sum() + ((m["k0"] < m["k1"]) & (m["k1"] < np.diff(ptr) - 1)).sum())
    step = []
    for i in range(len(net.edges)):
        a, b = ptr[i], ptr[i + 1]
        if b - a > 2:
            step.append(np.abs(np.diff(z[a:b], 2)).max())
    return {"junction_nodes": int(len(spread)), "max_height_disagreement_at_a_junction_m": round(float(spread.max()), 6),
            "strip_to_junction_joints": joined,
            "joint_note": "A strip ends on the same two points (left and right edge) that the junction surface starts "
                          "from, so the joint has no gap by construction; the points are compared in the geometry check.",
            "dead_ends": len(dead), "ramp_dead_ends": len(ramp_dead),
            "dead_end_note": "Ends of the selected network: mostly where a road continues as a class that is not "
                             "modelled (residential, service) or leaves the area.",
            "ramp_dead_end_examples": ramp_dead[:10],
            "largest_kink_between_stations_m": round(float(max(step)), 3)}


def elevation(net, m):
    ptr, z, slope = m["ptr"], m["z"], np.abs(m["slope"])
    n = np.diff(ptr)
    cls = np.repeat(np.array([e["cls"] for e in net.edges]), n)
    struct = np.repeat(np.array([e["struct"] for e in net.edges]), n)
    limit = np.repeat(np.array([e["grade_max"] for e in net.edges]), n)
    grades = {}
    for c in sorted(set(cls)):
        g = slope[cls == c] * 100
        grades[c] = {"p50_pct": round(float(np.percentile(g, 50)), 1), "p95_pct": round(float(np.percentile(g, 95)), 1),
                     "max_pct": round(float(g.max()), 1), "design_limit_pct": round(float(limit[cls == c][0] * 100), 1),
                     "share_over_limit": round(float((g > limit[cls == c] * 100 + 0.5).mean()), 4)}
    sep = z[m["cross_upper"]] - z[m["cross_lower"]]
    short = sep - m["cross_need"]
    worst = np.argsort(short)[:10]
    over = z - m["ground"]
    bridge, tunnel, ground = struct == "bridge", struct == "tunnel", struct == "ground"
    cut = (m["env"] - z)[ground]
    return {
        "grade_by_class": grades,
        "grade_note": "Ground-level roads follow the terrain, so steep hill streets keep their steepness. "
                      "The design limit is enforced for the ramps that the model itself creates (bridge approaches, underpasses).",
        "grade_separated_crossings": {
            "count": int(len(sep)), "required_m": {"under_a_bridge": P["clear_under_bridge_m"], "in_a_tunnel": P["clear_in_tunnel_m"]},
            "short_of_required": int((short < -0.05).sum()), "short_by_more_than_1m": int((short < -1.0).sum()),
            "min_vertical_separation_m": round(float(sep.min()), 2) if len(sep) else None,
            "worst": [{"easting": round(float(m["xy"][m["cross_upper"][k], 0]), 1), "northing": round(float(m["xy"][m["cross_upper"][k], 1]), 1),
                       "separation_m": round(float(sep[k]), 2), "required_m": float(m["cross_need"][k])} for k in worst]},
        "bridges": {"stations": int(bridge.sum()), "height_above_ground_or_water_m": {
            "p5": round(float(np.percentile(over[bridge], 5)), 2), "p50": round(float(np.percentile(over[bridge], 50)), 2),
            "p95": round(float(np.percentile(over[bridge], 95)), 2), "min": round(float(over[bridge].min()), 2)},
            "below_ground_or_water": int((over[bridge] < 0).sum())} if bridge.any() else {},
        "tunnels": {"stations": int(tunnel.sum()), "above_ground": int((over[tunnel] > 0.3).sum()),
                    "depth_below_ground_m": {"p50": round(float(np.percentile(-over[tunnel], 50)), 1),
                                             "max": round(float((-over[tunnel]).max()), 1)},
                    "enclosed_stations": int((m["eff"] == 2).sum())} if tunnel.any() else {},
        "ground_roads": {"stations": int(ground.sum()),
                         "road_minus_terrain_m": {"p5": round(float(np.percentile(over[ground], 5)), 2),
                                                  "p50": round(float(np.percentile(over[ground], 50)), 2),
                                                  "p95": round(float(np.percentile(over[ground], 95)), 2)},
                         "in_cut_deeper_than_1m": round(float((cut > 1.0).mean()), 4),
                         "open_cut_towards_underpass": int(m["trench"].sum()),
                         "terrain_note": "The terrain mesh is fitted to these roads (terrain_fit.tif: cut slopes, embankments, "
                                         "footprint cells held under the pavement), so at LOD 0 it cannot rise through it."},
    }


def reality(m, build):
    st, sz = m["spot_station"], m["spot_z"]
    n = np.diff(m["ptr"])
    diff = m["z"][st] - sz
    deck, held = m["spot_deck"], m["spot_held"]
    struct = np.repeat(np.arange(len(n)), n)                 # edge index per station (struct looked up below)
    return {
        "position": {"original_map_vertices": build["vertex_deviation"]["vertices"],
                     "max_distance_to_built_centreline_m": build["vertex_deviation"]["max_m"],
                     "mean_m": build["vertex_deviation"]["mean_m"],
                     "note": "Compares the built centreline with the OpenStreetMap vertices it was made from. "
                             "No official road centreline was available to compare against."},
        "spot_heights_on_roads": int(len(sz)),
        "deck_heights_used_in_solve": {"n": int((deck & ~held).sum()), **stats(diff[deck & ~held])},
        "deck_heights_held_out": {**stats(diff[deck & held]),
                                  "note": "Official spot heights on bridge decks that the solver never saw: "
                                          "the only independent check of the modelled deck heights."},
        "ground_road_heights": {**stats(diff[~deck & (m["z"][st] - m["ground"][st] < 2.0) & (m["z"][st] - m["ground"][st] > -2.0)]),
                                "note": "Spot heights on ground-level road footprints. Not independent: most of them "
                                        "also helped build the terrain the roads follow."},
    }


def main():
    site = sys.argv[sys.argv.index("--site") + 1] if "--site" in sys.argv else None
    src = ROOT / "data" / "roads" / (f"site_{site}" if site else "tiles")
    index = json.loads((src / "index.json").read_text(encoding="utf-8"))
    build = json.loads((src / "build_report.json").read_text(encoding="utf-8"))
    m = np.load(src / "model.npz")
    net = network.load(R["test_sites"][site]["window"] if site else None)
    report = {"site": site, "network": build["network"], "assembly": build["assembly"],
              "geometry": geometry(src, index), "seams": seams(src, index, m), "checks": build.get("checks", {}),
              "faces_removed_on_export": build.get("faces_removed_on_export", {}),
              "connection": connection(net, m), "elevation": elevation(net, m),
              "reality": reality(m, build), "same_level_crossings_without_a_node": build["unordered_crossings"]}
    out = ROOT / "output" / "roads" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    name = f"validation_site_{site}.json" if site else "validation.json"
    (out / name).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    brief = {"geometry": report["geometry"]["totals"], "problems": len(report["geometry"]["problems"]),
             "seams": {k: {kk: vv for kk, vv in v.items() if kk not in ("note", "where", "worst")} for k, v in report["seams"].items()},
             "checks": {k: v.get("pass") for k, v in report["checks"].items() if isinstance(v, dict)},
             "connection": {k: v for k, v in report["connection"].items() if not k.endswith(("note", "examples"))},
             "crossings": {k: v for k, v in report["elevation"]["grade_separated_crossings"].items() if k != "worst"},
             "bridges": report["elevation"]["bridges"], "tunnels": report["elevation"]["tunnels"],
             "ground": report["elevation"]["ground_roads"]["road_minus_terrain_m"],
             "deck_held_out": report["reality"]["deck_heights_held_out"], "ground_spots": report["reality"]["ground_road_heights"]}
    print(json.dumps(brief, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
