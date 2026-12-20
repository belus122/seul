"""Move footprints off the modelled roads by the smallest possible translation.

Decided by the user on 2026-12-19: a building that stands on the road model's carriageway or sidewalk is shifted
a little instead of being left overlapping. Everything else about the building stays as mapped: shape, size and
orientation are untouched, only the position changes, and the shift is recorded per building
(source_reference.displacement), so the mapped position is footprint minus that vector.

Rules
  - only buildings the validator would flag are moved (more than trigger.carriageway_m2 on the carriageway or
    more than trigger.sidewalk_m2 on a sidewalk)
  - shifts are whole 0.5 m cells of the road raster, at most max_shift_m from the MAPPED position in any direction
  - wanted, in this order: no carriageway overlap; sidewalk overlap not above the trigger; no sidewalk overlap
    at all if that costs less than 1 m more; then the shortest shift
  - a shift must not push the footprint into another building (more than 0.3 m2 beyond what already overlaps)
  - when no shift clears the carriageway, the one that leaves the least overlap is taken if it at least halves it;
    otherwise the building stays where it is and remains flagged
  - the pass is repeated (a neighbour that moved away may have made room) until nothing changes
"""
import numpy as np
import shapely
import shapely.affinity

from .roads import CELL

ROUNDS = 4


def resolve(records, occupancy, cfg):
    """Shift the 'footprint' of the records that stand on a road. Returns statistics. 'records' are the database
    build's dicts ('footprint', '_ref', 'building_id')."""
    reach = int(round(cfg["max_shift_m"] / CELL))
    trig_car, trig_walk = cfg["trigger"]["carriageway_m2"], cfg["trigger"]["sidewalk_m2"]
    mapped = np.array([r["footprint"] for r in records], dtype=object)
    tree = shapely.STRtree(mapped)
    current = list(mapped)
    jj, ii = np.mgrid[reach:-reach - 1:-1, -reach:reach + 1]          # [row, col] -> cells north, cells east
    dist = np.hypot(ii, jj) * CELL
    inside = dist <= cfg["max_shift_m"] + 1e-9
    order = sorted(range(len(records)), key=lambda k: (mapped[k].centroid.x // 2000, mapped[k].centroid.y // 2000))
    state = {}                 # k -> (row, col, result, blocked) of the shift in force; mapped position = (reach, reach)
    first = {}                 # k -> (carriageway, sidewalk) overlap at the mapped position
    grids = {}
    for rnd in range(ROUNDS):
        changed = 0
        for k in order:
            if rnd and k not in first:
                continue
            if k not in grids:
                car, walk = occupancy.shifts(mapped[k], reach)
                if car[reach, reach] <= trig_car and walk[reach, reach] <= trig_walk:
                    continue
                grids[k] = (car, walk)
                first[k] = (float(car[reach, reach]), float(walk[reach, reach]))
            car, walk = grids[k]
            r0, c0 = state.get(k, (reach, reach, "", False))[:2]
            if car[r0, c0] < 1e-6 and walk[r0, c0] < 1e-6:
                continue                                              # already fully clear
            near = [int(n) for n in tree.query(mapped[k].buffer(2 * cfg["max_shift_m"] + 0.5), predicate="intersects") if int(n) != k]
            allowed = {n: max(0.3, mapped[k].intersection(mapped[n]).area + 0.05) for n in near}

            def fits(r, c):
                moved = shapely.affinity.translate(mapped[k], float(ii[r, c]) * CELL, float(jj[r, c]) * CELL)
                return all(moved.intersection(current[n]).area <= allowed[n] for n in near), moved

            clear = inside & (car < 1e-6)
            key = dist + np.where(walk > trig_walk, 10.0, 0.0) + np.where(walk > 1e-6, 1.0, 0.0) + 0.02 * walk
            here = key[r0, c0] if car[r0, c0] < 1e-6 else np.inf
            chosen, blocked = None, False
            for r, c in sorted(zip(*np.nonzero(clear)), key=lambda rc: key[rc]):
                if key[r, c] >= here - 1e-9:
                    break                                             # nothing better than the shift in force
                ok, moved = fits(r, c)
                if ok:
                    chosen = (r, c, moved, "clear")
                    break
                blocked = True
            if chosen is None and not np.isfinite(here) and first[k][0] > trig_car:
                partial = inside & (car < 0.5 * first[k][0]) & (car < car[r0, c0] - 1e-6)
                for r, c in sorted(zip(*np.nonzero(partial)), key=lambda rc: (car[rc], dist[rc]))[:80]:
                    ok, moved = fits(r, c)
                    if ok:
                        chosen = (r, c, moved, "partial")
                        break
            if chosen is None:
                state.setdefault(k, (reach, reach, "not_moved", blocked))
                continue
            r, c, moved, kind = chosen
            current[k] = moved
            state[k] = (r, c, kind, blocked)
            changed += 1
        if not changed:
            break
    stats = {"checked": len(records), "flagged": len(first), "moved_clear": 0, "moved_partial": 0,
             "blocked_by_buildings": 0, "no_clear_position": 0, "rounds": rnd + 1}
    shifts = []
    for k, (r, c, kind, blocked) in state.items():
        car, walk = grids[k]
        if kind == "not_moved":
            stats["blocked_by_buildings" if blocked else "no_clear_position"] += 1
            records[k]["_ref"]["displacement"] = {
                "east_m": 0.0, "north_m": 0.0, "distance_m": 0.0, "result": "not_moved",
                "reason": ("a clear position within reach would overlap another building" if blocked else
                           f"no position within {cfg['max_shift_m']} m is clear of the modelled road"),
                "carriageway_m2": round(first[k][0], 2), "sidewalk_m2": round(first[k][1], 2)}
            continue
        records[k]["footprint"] = shapely.geometry.polygon.orient(current[k])
        records[k]["_ref"]["displacement"] = {
            "east_m": float(ii[r, c] * CELL), "north_m": float(jj[r, c] * CELL), "distance_m": round(float(dist[r, c]), 2),
            "result": kind, "reason": "moved off the modelled road",
            "carriageway_m2_before": round(first[k][0], 2), "sidewalk_m2_before": round(first[k][1], 2),
            "carriageway_m2_after": round(float(car[r, c]), 2), "sidewalk_m2_after": round(float(walk[r, c]), 2)}
        stats["moved_clear" if kind == "clear" else "moved_partial"] += 1
        shifts.append(float(dist[r, c]))
    s = np.array(shifts) if shifts else np.zeros(1)
    stats.update(moved=len(shifts), shift_median_m=round(float(np.median(s)), 2),
                 shift_p90_m=round(float(np.percentile(s, 90)), 2), shift_max_m=round(float(s.max()), 2),
                 shift_histogram_m={f"<= {m}": int((s <= m).sum()) for m in (0.5, 1.0, 1.5, 2.0, 3.0)})
    return stats
