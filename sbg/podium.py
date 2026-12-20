"""Footprints drawn inside a larger footprint: towers on a podium, and outlines that are not buildings.

Optional: only a district whose configuration has osm.inner_volumes uses this module (용산구).

The database build drops a footprint that lies inside a larger one as a duplicate drawing (drop_duplicates).
Three cases in 용산구 are not duplicates:

  tower on a podium     the inner footprint has its own height or floor count and the container has a floor
                        count of its own that is lower (래미안 용산 더 센트럴: two 40-floor towers drawn inside a
                        4-floor podium outline; 한진중공업빌딩, 크라운해태 본사). The inner footprints become
                        volumes (parts) of the container, and the container outline itself becomes a volume
                        with its own floor count, so the podium keeps its height and the towers theirs.
  volume of a complex   the inner footprint carries min_height (it starts above the ground: 신라면세점 over the
                        concourse of 용산역). It becomes a part of the container as mapped.
  container is no       the container is tagged building=no (a site outline: 온누리교회). It is removed and the
  building              footprints inside it stay buildings.

Everything else stays dropped, as before.
"""


def _levels(tags):
    try:
        return float(str(tags.get("building:levels", "")).split(";")[0])
    except ValueError:
        return 0.0


def _height(tags):
    try:
        return float(str(tags.get("height", "")).replace("m", "").strip())
    except ValueError:
        return 0.0


def resolve(footprints, duplicates, dropped):
    """(footprints, extra parts, stats). 'duplicates' are (inner id, container id) pairs, 'dropped' the inner
    footprint dicts in the same order (scripts/build_building_db.drop_duplicates)."""
    by_id = {f["osm"]: f for f in footprints}
    parts, restored, removed, podiums = [], [], set(), set()
    stats = {"towers_on_podium": 0, "volumes_above_ground": 0, "inside_building_no": 0}
    for (inner_id, outer_id), inner in zip(duplicates, dropped):
        outer = by_id.get(outer_id)
        if outer is None:
            continue
        it, ot = inner["tags"], outer["tags"]
        if ot.get("building") == "no":
            removed.add(outer_id)
            restored.append(inner)
            stats["inside_building_no"] += 1
            continue
        own = _height(it) or 3.0 * _levels(it)
        if "building:part" in it:
            continue                                   # osm.duplicate_parts takes these
        if it.get("min_height"):
            parts.append({"osm": inner["osm"], "tags": it, "poly": inner["poly"], "part": True})
            stats["volumes_above_ground"] += 1
        elif own and _levels(ot) and own > 1.5 * 3.0 * _levels(ot):
            parts.append({"osm": inner["osm"], "tags": it, "poly": inner["poly"], "part": True})
            podiums.add(outer_id)
            stats["towers_on_podium"] += 1
    for outer_id in podiums:                           # the podium itself, at its own floor count
        outer = by_id[outer_id]
        parts.append({"osm": outer_id + "#podium", "tags": {"building:levels": outer["tags"]["building:levels"]},
                      "poly": outer["poly"], "part": True})
    footprints = [f for f in footprints if f["osm"] not in removed] + restored
    return footprints, parts, stats
