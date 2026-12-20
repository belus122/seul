"""Cross-checks between the sources of one building, applied after the database build has joined them.

Optional: only a district whose configuration has a 'consistency' key uses this module (종로구). Both rules fix
joins that the general pipeline gets wrong where many buildings share one lot or one survey point:

  weak_match_vs_osm_levels
      A register row tied to a footprint only by the lot (match 'address_group': several register buildings on
      one lot) or by interpolation can belong to another building on the same lot. Where the mapper's OSM
      building:levels disagrees with that row by more than max(min_floors, share x levels), the row is not used for
      this footprint: floors, height and use come from the OSM tags instead (floors_source 'osm_tag'), and the
      rejected row is kept in source_reference.register_rejected. Example: 정부서울청사 (OSM 19 floors) had been
      given the 3-floor exhibition hall row of its lot (세종로 1-57).
  roof_structures_keep_one_storey
      A free-standing roof (OSM building=roof, category 'canopy') never takes a floor count from the 2018 survey:
      a survey point of the tower next to it can fall inside the canopy outline (a 100 m canopy at 정부서울청사).
  register_far_larger_than_outline
      An ESTIMATED outline (2018 survey rectangle, CLSM polygon) whose register row records a building area more
      than 'register_area_ratio' times its own carries that big building's floor count onto a small piece (a 64 m2
      rectangle 104 m tall in 인사동). The floors then come from the 2018 survey point (if any), else 2.
  no_data_in_forest
      A building with no floor count from any source and no comparable neighbours got its type's default (4 floors
      for a villa or shop). Standing in forest (ESA WorldCover 'tree cover' at its centre: the slopes of 북악산, 인왕산,
      북한산) it is a shelter, a pavilion, a guard post or a small temple building: 1 floor (estimate).
"""
from . import classify


def apply(records, cfg):
    """Fix the records in place. Returns counts per rule."""
    min_floors = int(cfg.get("min_floor_difference", 3))
    share = float(cfg.get("floor_difference_share", 0.3))
    weak = set(cfg.get("weak_matches", ["address_group", "interpolated"]))
    ratio = float(cfg.get("register_area_ratio", 8.0))
    out = {"weak_match_vs_osm_levels": 0, "roof_structures_keep_one_storey": 0, "register_far_larger_than_outline": 0,
           "no_data_in_forest": 0}
    for rec in records:
        ref, tags = rec["_ref"], rec.get("_tags") or {}
        levels = classify.osm_levels(tags)
        if (ref.get("match") in weak and levels and rec["floors_source"] == "register"
                and abs(rec["above_ground_floors"] - levels) > max(min_floors, share * levels)):
            cat, usrc = classify.from_osm(tags, rec["footprint_area"])
            ref["register_rejected"] = {
                "reason": f"lot-level register match ({ref.get('match')}) disagrees with OSM building:levels "
                          f"({rec['above_ground_floors']} vs {levels}); the row likely belongs to another building on the lot",
                "register_primary": ref.get("register_primary"), "register_floors": rec["above_ground_floors"],
                "register_height_m": rec["building_height"], "register_usage": rec.get("building_usage")}
            h = classify.osm_height(tags)
            height, hsrc = (h, "osm_tag") if h and classify.plausible(h, levels) else (classify.height_from(cat, levels), "from_floors")
            rec.update(building_category=cat, building_usage=tags.get("building", "yes"), usage_source=usrc,
                       above_ground_floors=levels, floors_source="osm_tag", building_height=height, height_source=hsrc,
                       roof_type="flat", roof_source="default", data_confidence="B")
            out["weak_match_vs_osm_levels"] += 1
        if rec["building_category"] == "canopy" and rec["floors_source"] == "survey_2018":
            ref["survey_floors_rejected"] = rec["above_ground_floors"]
            rec.update(above_ground_floors=1, floors_source="default",
                       building_height=classify.height_from("canopy", 1), height_source="from_floors")
            out["roof_structures_keep_one_storey"] += 1
        reg_area = ref.get("register_footprint_m2") or 0.0
        if (rec["source_type"] in ("survey_point", "clsm_footprint") and rec["floors_source"] == "register"
                and reg_area > ratio * rec["footprint_area"] and rec["above_ground_floors"] >= 5):
            survey = (ref.get("survey2018") or {}).get("floors") or 0
            floors = int(survey) if 0 < survey < rec["above_ground_floors"] else 2
            ref["register_rejected"] = {
                "reason": f"register building area {reg_area:.0f} m2 is {reg_area / rec['footprint_area']:.0f} x this estimated outline",
                "register_primary": ref.get("register_primary"), "register_floors": rec["above_ground_floors"],
                "register_height_m": rec["building_height"]}
            rec.update(above_ground_floors=floors, floors_source="survey_2018" if survey and floors == int(survey) else "default",
                       building_height=classify.height_from(rec["building_category"], floors), height_source="from_floors",
                       data_confidence="D")
            out["register_far_larger_than_outline"] += 1
        # optional (용산구): an ESTIMATED outline too small for its height is a piece of a tower's real plan (a 41 m2
        # sliver 71 m tall). Its floors are cut to what the piece can carry; the tower stays listed as a known gap.
        slender = float(cfg.get("max_slenderness", 0.0))
        if (slender and rec["source_type"] in ("survey_point", "clsm_footprint", "register_point")
                and rec["building_height"] > slender * rec["footprint_area"] ** 0.5 and rec["above_ground_floors"] >= 5):
            limit = slender * rec["footprint_area"] ** 0.5
            floors = max(2, int(limit / max(rec["building_height"] / rec["above_ground_floors"], 2.6)))
            ref["slender_estimate"] = {
                "reason": f"estimated outline of {rec['footprint_area']:.0f} m2 cannot carry {rec['above_ground_floors']} floors "
                          f"({rec['building_height']} m): the outline is a piece of the building's plan",
                "floors": rec["above_ground_floors"], "height_m": rec["building_height"], "floors_source": rec["floors_source"]}
            rec.update(above_ground_floors=floors, floors_source="default",
                       building_height=classify.height_from(rec["building_category"], floors), height_source="from_floors",
                       data_confidence="D")
            out["slender_estimate"] = out.get("slender_estimate", 0) + 1
    return out


def forest_defaults(records, cfg):
    """Rule no_data_in_forest. Runs after the neighbour / default floor fill of the database build."""
    from shg import terrain
    from stg.config import E0, N0
    n = 0
    for rec in records:
        if rec["floors_source"] != "default" or rec["above_ground_floors"] <= 1:
            continue
        c = rec["footprint"].centroid
        if int(terrain.landcover(c.x - E0, c.y - N0)) != terrain.LANDCOVER_TREES:
            continue
        rec["_ref"]["forest_default"] = f"type default of {rec['above_ground_floors']} floors replaced: no data, stands in forest"
        rec.update(above_ground_floors=1, building_height=classify.height_from(rec["building_category"], 1),
                   height_source="from_floors")
        n += 1
    return n
