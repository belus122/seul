"""Style zones: districts whose ordinary buildings have a look of their own (optional, config: style_zones).

A zone is an area (administrative dongs, legal dongs from the register, and a bounding box for buildings without
a register row) with rules. A building in the zone takes the facade style of the first rule it meets: building
categories, a greatest floor count and footprint area, an approval-year range and, for a rule that stands for
buildings the data cannot single out (workshops turned into studios), a 'share' of the buildings chosen by a
hash of the building id. Only model_type changes; position, outline, floors and height stay as they are.
The choice is recorded in source_reference.style_zone, so a rule-made look is never mistaken for data.

Run from scripts/build_building_db.py after the ordinary style choice and before the landmarks.
"""
from collections import Counter

from . import style as S


def _in_zone(rec, zone):
    if zone.get("admin_dongs") and rec.get("district_id") not in zone["admin_dongs"]:
        return False
    if rec.get("legal_dong") and zone.get("legal_dongs"):
        return rec["legal_dong"] in zone["legal_dongs"]
    box = zone.get("bounds")
    return not box or (box[0] <= rec["x"] < box[2] and box[1] <= rec["y"] < box[3])


def _meets(rec, rule):
    if rule.get("categories") and rec["building_category"] not in rule["categories"]:
        return False
    floors = int(rec["above_ground_floors"] or 1)
    if floors > rule.get("max_floors", 999) or floors < rule.get("min_floors", 0):
        return False
    if rec["footprint_area"] > rule.get("max_area_m2", 1e12):
        return False
    year = rec.get("approved_year")
    if year and (year > rule.get("max_year", 9999) or year < rule.get("min_year", 0)):
        return False
    if "share" in rule and (S.seed(rec["building_id"] + rule["style"]) % 1000) / 1000.0 >= float(rule["share"]):
        return False
    return True


def apply(records, zones):
    """Set model_type of the buildings the zones' rules cover. Returns {zone name: {style: count}}."""
    stats = {}
    for zone in zones:
        count = Counter()
        for rec in records:
            if not _in_zone(rec, zone):
                continue
            rule = next((r for r in zone["rules"] if _meets(rec, r)), None)
            if rule is None or rule["style"] not in S.STYLES:
                continue
            rec["model_type"] = rule["style"]
            rec["_ref"]["style_zone"] = {"zone": zone["name"], "style": rule["style"],
                                         "basis": "rule" if "share" not in rule else "rule, share by id hash (not a mapped building)"}
            count[rule["style"]] += 1
        stats[zone["name"]] = dict(count)
    return stats
