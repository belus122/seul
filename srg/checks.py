"""Geometric checks of the assembled model, run at the end of every build (scripts/build_roads.py).

Each check measures a relation that must hold between road, structures and the fitted terrain, and has a
limit. A failed check is reported with locations; nothing is hidden. Mesh-level checks on the written
tiles (seams at portals, terrain hole edges, duplicate / degenerate / flipped faces) are in
scripts/validate_roads.py.

  portal_alignment        how much the tube turns right behind its head wall: angle between the wall
                          normal (square to the tube at the portal station, by construction) and the
                          chord over the tube's first 10 m. Reported, not a gate: a large value means
                          the mapped tunnel bends sharply at its mouth
  portal_tube_gap         the tube's ceiling starts at the portal: distance along the road from the
                          portal to the first station with a ceiling (strip vault or enclosed junction)
  tunnel_unclosed_ends    an enclosed tube that ends without a portal and without continuing
  tunnel_floor_step       road height at the portal sill vs. the tube's road surface there
  terrain_over_road       fitted terrain (as meshed) above the surface of an open road
  road_above_terrain      open ground road more than 1 m above the fitted terrain (void under the pavement;
                          reported, not a gate - the road's skirt or wall closes it at the edge)
  tube_exposed            fitted terrain over an enclosed tube lower than its crown + 0.3 m
  bridge_clearance        fitted terrain reaching the underside of a deck slab

Junctions and road edges (each defect is also written, with the junction id, the Blender object -
collection + tile - and its position, to junction_issues.json by scripts/build_roads.py):
  junction_surface_missing   a junction zone that produced no surface (a hole in the road)
  junction_seam_gap          a strip's end line not met along its whole length by the junction surface
  junction_level_mix         a zone beside a tunnel or bridge whose roads lie above one another by more than
                             level_mix_m (reported): one surface cannot serve both; a seam gap there is counted
                             as junction_seam_gap_level_mix (reported)
  junction_slope_mix         the same height difference in a zone away from any structure (reported): streets
                             forking or doubling back on a slope share one warped surface
  junction_folded_faces      junction triangles facing down
  junction_steep_faces       junction triangles steeper than 20 deg (twisted surface; reported)
  junction_slivers           junction triangles with an angle under 3 deg (reported)
  junction_crease            strip and junction surface meeting at more than 10 deg (reported)
  terrain_over_junction      fitted terrain (as meshed) above a junction surface
  kerb_over_pavement         the outer edge of a kerb / sidewalk / median island lying on another pavement
  kerb_overlap               two kerb / sidewalk runs overlapping (reported)
  marking_off_pavement       a painted marking (lane line, crosswalk, stop line, arrow) off the pavement
  junction_new_marking_off   a marking of the new junction generator (turn guide lines) off the pavement, per
                             junction: such a junction goes back to the legacy generator (config/junction_overrides.json)
  crosswalk_stacked          two crosswalks one behind the other on the same roadway, their centres under 14 m
                             apart along the road (reported): a node taken for a crossing right behind another
  width_jump                 carriageway width changing faster than 0.25 m per m between stations
  width_pinched              stations where the pavement is under 60 % of the road's class width (reported): the
                             road was cut back against a neighbouring carriageway mapped closer than their widths
  junction_edge_step         the pavement edge stepping sideways where a strip meets a junction surface, by more
                             than the zone's own closing of narrow gaps
  width_step_at_node         a road that runs through a node with different widths on its two pieces (more than
                             0.5 m) on a side where no other road joins: a tooth in the pavement edge
  junction_outline_invalid   a junction outline that intersects itself
  footprint_overlap          pavement of two roads lying on each other outside any zone (reported)
  building_on_pavement       carriageway reaching the footprint of a building the heritage layer models (shrunk
                             0.3 m, at the same level) by more than 0.5 m2 (reported: two sources disagree)
  centreline_offset          pavement centre more than 2 m off the mapped centreline (reported)

Every defect becomes a record (records): error id, type, severity, road (OSM way), junction, Blender object,
position, value, fixed.
"""
import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import structures as S
from .config import R

G = R["geometry"]

LIMITS = {
    "portal_alignment_deg": None,    # reported: the wall is square to the tube at its first station by construction
    "portal_tube_gap_m": 0.05,
    "tunnel_unclosed_ends": 0,
    "tunnel_floor_step_m": 0.02,
    "terrain_over_road": 0,
    "road_above_terrain": None,      # reported, not a gate: see the note in the result
    "tube_exposed": 0,
    "bridge_clearance": 0,
    "junction_surface_missing": 0,
    "junction_seam_gap": 0,
    "junction_seam_gap_level_mix": None,   # reported: part of junction_level_mix
    "junction_level_mix": None,            # reported: roads of one zone lying above one another (source data: a
                                           # tunnel or bridge mapped shorter than the road it carries or covers)
    "junction_slope_mix": None,            # reported: streets forking on a slope, one warped surface
    "junction_outline_invalid": 0,
    "junction_marking_error": 0,       # a junction whose markings could not be built (the error is in its record)
    "footprint_overlap": None,         # reported: pavement of two roads lying on each other outside any zone
    "centreline_offset": None,         # reported: pavement centre away from the mapped centreline (narrowed side)
    "junction_folded_faces": 0,
    "junction_steep_faces": None,
    "junction_slivers": None,
    "junction_crease": None,
    "terrain_over_junction": 0,
    "kerb_over_pavement": 0,
    "kerb_overlap": None,
    "marking_off_pavement": 0,
    "junction_new_marking_off": 0,
    "crosswalk_stacked": None,         # reported: two crosswalks one behind the other within 14 m
    "building_on_pavement": None,      # reported: carriageway reaching a modelled building (two sources disagree)
    "width_jump": 0,
    "width_pinched": None,             # reported: cut back against a neighbouring carriageway
    "junction_edge_step": 0,
    "width_step_at_node": 0,
}


SEVERITY = {
    "critical": ("junction_surface_missing", "junction_folded_faces", "junction_outline_invalid", "junction_marking_error",
                 "terrain_over_junction",
                 "terrain_over_road", "bridge_clearance", "tube_exposed"),
    "major": ("junction_seam_gap", "junction_seam_gap_level_mix", "junction_level_mix", "footprint_overlap",
              "kerb_over_pavement", "marking_off_pavement", "junction_new_marking_off", "width_jump",
              "junction_edge_step", "width_step_at_node", "building_on_pavement"),
    "minor": ("junction_steep_faces", "junction_crease", "kerb_overlap", "centreline_offset", "width_pinched",
              "junction_slope_mix", "crosswalk_stacked"),
    "info": ("junction_slivers",),
}


def records(asm):
    """The defects found (asm.issues) as validation records: error id, type, severity, road id (OSM way of the
    nearest centreline), junction id, Blender object, position, value, fixed. `fixed` is False for all of them:
    what the build repairs on its own (zero-area and folded faces dropped on export, zones stretched over
    overlapping footprints, junctions sent back to the legacy generator) never becomes a record; those repairs
    are counted in the build report."""
    m = asm.m
    severity = {kind: level for level, kinds in SEVERITY.items() for kind in kinds}
    out = []
    if asm.issues:
        xy = np.array([[i["easting"], i["northing"]] for i in asm.issues])
        _, near = cKDTree(m.xy).query(xy)
        edge = m.st["edge"][near]
        for k, issue in enumerate(asm.issues):
            out.append({"id": f"E{k + 1:06d}", "type": issue["type"], "severity": severity.get(issue["type"], "minor"),
                        "road": m.net.edges[int(edge[k])]["way"], "junction": issue["junction"], "object": issue["object"],
                        "easting": issue["easting"], "northing": issue["northing"], "value": issue["value"], "fixed": False,
                        **({"error": issue["error"]} if "error" in issue else {}),
                        **({"building": issue["building"]} if "building" in issue else {})})
    return out


def _where(m, st):
    return [{"easting": round(float(m.xy[k, 0]), 1), "northing": round(float(m.xy[k, 1]), 1)} for k in st[:10]]


def run(asm):
    m, work, eff = asm.m, asm.work, asm.eff
    out = {}
    holes = shapely.unary_union(asm.holes) if asm.holes else None
    if holes is not None:
        shapely.prepare(holes)

    def outside_holes(xy):
        return np.ones(len(xy), bool) if holes is None else ~shapely.contains_xy(holes, xy[:, 0], xy[:, 1])

    # --- portals
    angles, gaps, steps, where_gap = [], [], [], []
    short_tubes = 0
    open_st = np.flatnonzero(eff != "tunnel")
    open_tree = cKDTree(m.xy[open_st])
    for p in work.portals:
        st, i = p["st"], p["edge"]
        a, c = m.rng(i)
        # head wall square to the road: wall normal vs. the centreline chord across the portal, from 5 m inside
        # the tube to 5 m out on the open road (a chord centred on the portal is not biased by a curve)
        a, c = m.rng(i)
        own = np.arange(a, c)
        own = own[(np.abs(m.s[own] - m.s[st]) <= 10.0) & (((m.xy[own] - p["P"]) @ p["t"]) <= 0.01)]   # 10 m into the tube
        if len(own) < 2:
            short_tubes += 1                         # tube edge too short to give an axis
        else:
            chord = m.xy[own[np.argmax(np.abs(m.s[own] - m.s[st]))]] - p["P"]
            chord = -chord / np.linalg.norm(chord)
            angles.append(np.degrees(np.arccos(np.clip(chord @ p["t"], -1.0, 1.0))))
        # first station with a ceiling, walking into the tube
        k0, k1 = asm.k0[i], asm.k1[i]
        into = np.arange(st, c) if p["out"] < 0 else np.arange(st, a - 1, -1)
        covered = np.array([(k0 <= k - a <= k1 and k0 < k1) or (eff[k] == "tunnel" and not (k0 <= k - a <= k1)) for k in into])
        first = into[np.argmax(covered)] if covered.any() else into[-1]
        gap = abs(m.s[first] - m.s[st])
        gaps.append(gap)
        if gap > LIMITS["portal_tube_gap_m"]:
            where_gap.append(st)
        # the head wall's sill is built from the same station as the tube's road surface
        sill = m.z[st] + m.cross[st] * np.array([m.wl[st], -m.wr[st]])
        road = np.array([m.left(np.array([st]))[0, 2], m.right(np.array([st]))[0, 2]])
        steps.append(float(np.abs(sill - road).max()))
    a = np.array(angles)
    out["portal_alignment_deg"] = {"max": round(float(a.max()), 2) if len(a) else 0.0, "n": len(a),
                                   "p95": round(float(np.percentile(a, 95)), 2) if len(a) else 0.0,
                                   "over_5_deg": int((a > 5).sum()), "not_measured_short_tubes": short_tubes}
    out["portal_tube_gap_m"] = {"max": round(float(max(gaps, default=0.0)), 3), "n": len(gaps),
                                "over_limit": len(where_gap), "where": _where(m, np.array(where_gap, int))}
    out["tunnel_floor_step_m"] = {"max": round(float(max(steps, default=0.0)), 4)}

    # --- tubes that end without a portal
    portal_st = {p["st"] for p in work.portals}
    unclosed = []
    for i, e in enumerate(m.net.edges):
        if e["struct"] != "tunnel":
            continue
        a, c = m.rng(i)
        flags = eff[a:c] == "tunnel"
        for k in np.flatnonzero(flags):
            for nb in (k - 1, k + 1):
                inside = 0 <= nb < c - a
                if inside and not flags[nb] and a + k not in portal_st:
                    unclosed.append(a + k)
    out["tunnel_unclosed_ends"] = {"count": len(unclosed), "where": _where(m, np.array(unclosed, int)),
                                   "tubes_leaving_the_data": len(asm.ends["open_tunnel_ends"])}

    # --- terrain against the roads (fitted terrain exactly as meshed; points inside holes have no terrain)
    stride = max(1, len(m.xy) // 400000)
    k = np.arange(0, len(m.xy), stride)
    ground = (eff[k] == "ground") & ~asm.trench[k]
    for name, sel in (("ground", ground),):
        st = k[sel]
        pts = []
        for f in (-0.9, 0.0, 0.9):                      # across the pavement, short of the edges
            off = np.where(f >= 0, m.wl[st], m.wr[st]) * f
            pts.append((m.xy[st] + m.nrm[st] * off[:, None], m.z[st] + m.cross[st] * off))
        over, high = np.zeros(len(st), bool), np.zeros(len(st), bool)
        for xy, z in pts:
            keep = outside_holes(xy)
            t = asm.conformed(xy)
            over |= keep & (t > z + 0.02)
            high |= keep & (z - t > 1.0)
        # a void under a road is expected (and hidden by its skirt or retaining wall) where a lower road runs
        # within one terrain cell beside it: the shared cell must follow the lower road, or it would bury it
        open_st = np.flatnonzero((eff == "ground") & ~asm.trench)
        tree = cKDTree(m.xy[open_st])
        stacked = np.zeros(len(st), bool)
        for n, j in enumerate(st[high]):
            near = open_st[tree.query_ball_point(m.xy[j], 30.0)]
            near = near[m.st["edge"][near] != m.st["edge"][j]]
            stacked[np.flatnonzero(high)[n]] = bool((m.z[near] < m.z[j] - 0.5).any())
        void = high & ~stacked
        out["terrain_over_road"] = {"count": int(over.sum()), "checked": int(len(st)), "where": _where(m, st[over])}
        out["road_above_terrain"] = {"count": int(void.sum()), "checked": int(len(st)), "where": _where(m, st[void]),
                                     "beside_a_lower_road": int((high & stacked).sum()),
                                     "note": "Centre or edge of an open road more than 1 m above the fitted terrain. Cases "
                                             "beside a lower road (centrelines within 30 m: their footprints share terrain cells) are counted apart: there the "
                                             "terrain must follow the lower road and the higher road's skirt or wall "
                                             "closes the side. Reported, not a gate: under-pavement voids are "
                                             "closed at the road edge by the skirt or retaining wall, which "
                                             "always reaches the fitted terrain; they remain where a 10 m terrain "
                                             "cell cannot follow a steep or winding road."}
    st = k[(eff[k] == "tunnel") & ~np.isin(k, list(portal_st))]          # a portal station is closed by its head wall
    if len(st):
        keep = outside_holes(m.xy[st])
        crown = np.array([S.crown((m.wl[j] + m.wr[j]) / 2, asm.bored.get(int(m.st["edge"][j]), False)) for j in st])
        bad = keep & (asm.conformed(m.xy[st]) < m.z[st] + crown + 0.3)
        out["tube_exposed"] = {"count": int(bad.sum()), "checked": int(len(st)), "where": _where(m, st[bad]),
                               "built_as_exposed_box": int(asm.work.stats.get("tube_stations_exposed", 0)),
                               "note": "Counts tube stations whose cover the terrain cannot give and that are NOT inside "
                                       "a terrain hole: inside one, the exposed cut-and-cover box closes the tube."}
    else:
        out["tube_exposed"] = {"count": 0, "checked": 0}
    st = k[eff[k] == "bridge"]
    if len(st):
        slab = m.z[st] - np.abs(m.cross[st]) * np.maximum(m.wl[st], m.wr[st]) - G["deck_slab_m"]
        bad = outside_holes(m.xy[st]) & (asm.conformed(m.xy[st]) > slab - 0.05)
        out["bridge_clearance"] = {"count": int(bad.sum()), "checked": int(len(st)), "where": _where(m, st[bad])}
    else:
        out["bridge_clearance"] = {"count": 0, "checked": 0}

    # --- junctions, kerbs, markings, widths
    value_j = junction_checks(asm, out, outside_holes)

    # --- verdict
    value = {**value_j, "portal_alignment_deg": out["portal_alignment_deg"]["max"], "portal_tube_gap_m": out["portal_tube_gap_m"]["max"],
             "tunnel_unclosed_ends": out["tunnel_unclosed_ends"]["count"], "tunnel_floor_step_m": out["tunnel_floor_step_m"]["max"],
             "terrain_over_road": out["terrain_over_road"]["count"], "road_above_terrain": out["road_above_terrain"]["count"],
             "tube_exposed": out["tube_exposed"]["count"], "bridge_clearance": out["bridge_clearance"]["count"]}
    for key, v in value.items():
        out[key]["limit"] = LIMITS[key]
        out[key]["pass"] = True if LIMITS[key] is None else bool(v <= LIMITS[key])
    out["passed"] = all(out[key]["pass"] for key in value)
    return out


def junction_checks(asm, out, outside_holes):
    """Junction surfaces, kerbs, markings and widths (see the module doc). Fills `out`, records every defect as
    an issue on the assembly (asm.issues) and returns {check: value} for the verdict."""
    m, b = asm.m, asm.b
    stats = asm.stats
    value = {}
    for key in ("junction_surface_missing", "junction_seam_gap", "junction_seam_gap_level_mix", "junction_level_mix",
                "junction_slope_mix",
                "junction_outline_invalid", "junction_marking_error", "junction_folded_faces", "junction_steep_faces",
                "junction_slivers", "junction_crease", "junction_edge_step"):
        value[key] = int(stats.get(f"issue_{key}", 0))
        out[key] = {"count": value[key], "where": [dict(easting=i["easting"], northing=i["northing"], junction=i["junction"])
                                                   for i in asm.issues if i["type"] == key][:10]}
    types = {}
    for rec in asm.junctions:
        types[rec["type"]] = types.get(rec["type"], 0) + 1
    tri = np.array([rec["triangles"] for rec in asm.junctions] or [0])
    out["junctions"] = {"count": len(asm.junctions), "by_type": dict(sorted(types.items())),
                        "triangles_mean": round(float(tri.mean()), 1), "triangles_max": int(tri.max()),
                        "crosswalks": int(stats.get("crosswalks", 0)), "stop_lines": int(stats.get("stop_lines", 0)),
                        "lane_arrows": int(stats.get("lane_arrows", 0)),
                        "new_generator": sum(rec.get("generator") == "new" for rec in asm.junctions),
                        "legacy_overrides": len(asm.legacy),
                        "turn_guide_junctions": len(asm.new_marks), "turn_guide_dashes": int(stats.get("turn_guide_dashes", 0)),
                        "under_structure": sum(bool(rec.get("under_structure")) for rec in asm.junctions)}

    # terrain over the junction surfaces (the same sample points the terrain fit respected)
    zp = asm.zone_points()
    sel = ~zp["deck"]
    xy, z = zp["xy"][sel], zp["z"][sel]
    keep = outside_holes(xy) if len(xy) else np.zeros(0, bool)
    bad = keep & (asm.conformed(xy) > z + 0.02) if len(xy) else np.zeros(0, bool)
    for k in np.flatnonzero(bad)[:2000]:
        asm._issue("terrain_over_junction", int(zp["gid"][sel][k]), "ROAD_MAIN", xy[k], asm.conformed(xy[k:k + 1])[0] - z[k])
    value["terrain_over_junction"] = int(bad.sum())
    out["terrain_over_junction"] = {"count": int(bad.sum()), "checked": int(keep.sum()), "where": [dict(easting=round(float(p[0]), 1), northing=round(float(p[1]), 1)) for p in xy[bad][:10]]}

    # kerbs: outer edge on another pavement; two kerb runs overlapping
    runs = asm.kerb_runs
    over, overlap = 0, 0
    if runs:
        inner = np.vstack([r[0] for r in runs]).astype(float)
        outer = np.vstack([r[1] for r in runs]).astype(float)
        zk = np.concatenate([r[2] for r in runs]).astype(float)
        run_id = np.concatenate([np.full(len(r[0]), k) for k, r in enumerate(runs)])
        wide = np.hypot(*(outer - inner).T) > 0.05
        on = np.zeros(len(outer), bool)
        on[wide] = asm.pavement_at(outer[wide], zk[wide] - 0.18, 0.5)
        for k in np.flatnonzero(on)[:2000]:
            asm._issue("kerb_over_pavement", None, runs[run_id[k]][3], outer[k], 1)
        over = int(on.sum())
        polys = []
        for r in runs:
            ring = np.vstack([r[0], r[1][::-1]]).astype(float)
            if len(ring) >= 4 and np.hypot(*(r[1] - r[0]).T).max() > 0.05:
                g = shapely.make_valid(shapely.Polygon(ring))
                polys.append(g)
            else:
                polys.append(shapely.Point(ring[0]).buffer(0.0))
        polys = np.array(polys, dtype=object)
        tree = shapely.STRtree(polys)
        mid = (inner + outer) / 2                            # a point inside each kerb strip, between its two edges
        test = np.flatnonzero(wide)[::2]
        pi, gi = tree.query(shapely.points(mid[test]), predicate="within")
        other = run_id[test[pi]] != gi
        if other.any():
            zr = np.array([np.mean(runs[g][2]) for g in gi[other]])
            level = np.abs(zr - zk[test[pi[other]]]) < 0.5
            hits = np.unique(test[pi[other][level]])
            for k in hits[:2000]:
                asm._issue("kerb_overlap", None, runs[run_id[k]][3], mid[k], 1)
            overlap = int(len(hits))
    value["kerb_over_pavement"], value["kerb_overlap"] = over, overlap
    out["kerb_over_pavement"] = {"count": over, "checked": int(sum(len(r[0]) for r in runs))}
    out["kerb_overlap"] = {"count": overlap}

    # markings on the pavement
    marks = np.vstack(b.marks).astype(float) if b.marks else np.zeros((0, 3))
    off = ~asm.pavement_at(marks[:, :2], marks[:, 2] - G["marking_lift_m"], 0.3) if len(marks) else np.zeros(0, bool)
    for k in np.flatnonzero(off)[:2000]:
        asm._issue("marking_off_pavement", None, "ROAD_MARKINGS", marks[k], 1)
    value["marking_off_pavement"] = int(off.sum())
    out["marking_off_pavement"] = {"count": int(off.sum()), "checked": int(len(marks))}
    # the new junction generator's markings, junction by junction
    bad, checked = 0, 0
    for gid, pts in asm.new_marks.items():
        pts = np.asarray(pts, float)
        miss = ~asm.pavement_at(pts[:, :2], pts[:, 2] - G["marking_lift_m"], 0.3)
        checked += len(pts)
        if miss.any():
            bad += 1
            asm._issue("junction_new_marking_off", gid, "ROAD_MARKINGS", pts[miss][0], int(miss.sum()))
    value["junction_new_marking_off"] = bad
    out["junction_new_marking_off"] = {"count": bad, "checked": checked, "junctions": len(asm.new_marks)}
    # crosswalks one behind the other on one roadway: parallel, overlapping across the road, centres under 14 m apart
    # along it (the two halves of a divided road's crosswalk lie side by side and do not count)
    cw = np.array([c[:5] for c in asm.crosswalk_log], float).reshape(-1, 5)
    stacked = 0
    if len(cw) > 1:
        for a, c in sorted(cKDTree(cw[:, :2]).query_pairs(20.0)):
            across, d = cw[a, 2:4], cw[c, :2] - cw[a, :2]
            side = abs(float(d @ across))
            along = float(np.hypot(*d) ** 2 - side ** 2) ** 0.5
            if abs(float(across @ cw[c, 2:4])) > np.cos(np.radians(30)) and 3.0 < along < 14.0 and side < max(cw[a, 4], cw[c, 4]):
                stacked += 1
                asm._issue("crosswalk_stacked", asm.crosswalk_log[a][5], "ROAD_MARKINGS", (cw[a, :2] + cw[c, :2]) / 2, along)
    value["crosswalk_stacked"] = stacked
    out["crosswalk_stacked"] = {"count": stacked, "crosswalks": int(len(cw))}

    # pavement of two roads still lying on each other outside any zone (surface.find_zones stretches zones over
    # such overlaps; what is left after its last round)
    left = list(getattr(m, "footprint_left", []))
    for xy in left[:2000]:
        asm._issue("footprint_overlap", None, "ROAD_MAIN", xy, 1)
    value["footprint_overlap"] = len(left)
    out["footprint_overlap"] = {"count": len(left), "rounds": [int(v) for v in getattr(m, "footprint_overlaps", [])],
                                "where": [dict(easting=round(float(p[0]), 1), northing=round(float(p[1]), 1)) for p in left[:10]]}
    # carriageway under a building the heritage layer models (output/heritage/footprints.json). The sidewalk and
    # verge already stop at its face (Assembler.building_room); a carriageway that still reaches it is a conflict
    # of two sources - a centreline mapped off the street's middle, a standard width wider than the street, a
    # footprint drawn too large - reported with both ids, never repaired by moving either
    on_bld = []
    if asm.bld_tree is not None:
        shrunk = shapely.buffer(asm.bld_geom, -0.3)
        bi, gi = asm.pave_tree.query(shrunk, predicate="intersects")
        level = (asm.pave_z[gi, 1] >= asm.bld_z[bi, 0] - G["building_below_m"]) & (asm.pave_z[gi, 0] <= asm.bld_z[bi, 1])
        bi, gi = bi[level], gi[level]
        inter = shapely.intersection(asm.pave_geom[gi], shrunk[bi])
        area = shapely.area(inter)
        for b in np.unique(bi):
            sel = (bi == b) & (area > 1e-3)
            total = float(area[sel].sum())
            if total < 0.5:
                continue
            p = shapely.unary_union(inter[sel]).representative_point()
            meta = asm.bld_meta[b]
            on_bld.append(dict(building=meta["osm"], name=meta["name"], item=meta["item"], area_m2=round(total, 2),
                               easting=round(p.x, 1), northing=round(p.y, 1)))
            asm._issue("building_on_pavement", None, "ROAD_MAIN", (p.x, p.y), total, building=meta["osm"])
    value["building_on_pavement"] = len(on_bld)
    out["building_on_pavement"] = {"count": len(on_bld), "buildings": len(asm.bld_meta),
                                   "where": sorted(on_bld, key=lambda h: -h["area_m2"])[:30]}
    # the pavement's centre against the mapped centreline: a carriageway narrowed on one side (against its
    # neighbour, at a taper) is no longer centred on the line it was drawn from
    shift = np.abs(m.wl - m.wr) / 2
    far = np.flatnonzero(shift > 2.0)
    prev = np.r_[-10, far[:-1]]
    for k in far[(far - prev > 5)][:2000]:              # one record per stretch
        asm._issue("centreline_offset", None, asm.coll(int(m.st["edge"][k])), m.xy[k], shift[k])
    value["centreline_offset"] = int(len(far))
    out["centreline_offset"] = {"count": int(len(far)), "stations": int(len(shift)), "max_m": round(float(shift.max()), 2),
                                "p95_m": round(float(np.percentile(shift, 95)), 3), "where": _where(m, far),
                                "note": "Stations whose pavement centre lies more than 2 m from the mapped centreline. "
                                        "The centreline itself is never moved; widths are class defaults, cut back on "
                                        "one side where two carriageways would overlap."}
    # widths: no sudden change along a road, nor where it continues into its next piece (surface.prepare)
    w = m.wl + m.wr
    same = m.st["edge"][1:] == m.st["edge"][:-1]
    ds = np.maximum(np.diff(m.s), 1e-6)
    dw = np.abs(np.diff(w))
    jump = same & (dw > 0.3) & (dw / ds > 0.25)
    for k in np.flatnonzero(jump)[:2000]:
        asm._issue("width_jump", None, asm.coll(int(m.st["edge"][k])), m.xy[k], dw[k])
    value["width_jump"] = int(jump.sum())
    out["width_jump"] = {"count": int(jump.sum()), "where": _where(m, np.flatnonzero(jump))}
    # a road running through a junction node keeps its width there, side by side
    from .surface import through_pairs
    steps = []
    for i, end, j, end_j, free, left, right in through_pairs(m):
        ki = m.ptr[i] if end == 0 else m.ptr[i + 1] - 1
        kj = m.ptr[j] if end_j == 0 else m.ptr[j + 1] - 1
        step = max([abs(w1[ki] - w2[kj]) for (w1, w2), is_free in ((left, free[0]), (right, free[1])) if is_free], default=0.0)
        if step > 0.5:
            steps.append(ki)
            if len(steps) <= 2000:
                asm._issue("width_step_at_node", None, asm.coll(i), m.xy[ki], step)
    value["width_step_at_node"] = len(steps)
    out["width_step_at_node"] = {"count": len(steps), "where": _where(m, np.array(steps, int))}
    # roads far narrower than their class says: cut back against a neighbour (surface.separate_neighbours)
    full = 2.0 * np.repeat([e["half_width"] for e in m.net.edges], np.diff(m.ptr))
    minor = np.repeat([bool(e["minor"]) for e in m.net.edges], np.diff(m.ptr))
    thin = np.flatnonzero(w < 0.6 * full)
    prev = np.r_[-10, thin[:-1]]
    for k in thin[(thin - prev > 5)][:2000]:            # one record per stretch
        asm._issue("width_pinched", None, asm.coll(int(m.st["edge"][k])), m.xy[k], w[k] / full[k])
    value["width_pinched"] = int(len(thin))
    out["width_pinched"] = {"count": int(len(thin)), "stations": int(len(w)), "back_streets": int(minor[thin].sum()),
                            "marked_roads": int((~minor[thin]).sum()), "where": _where(m, thin)}
    return value
