"""Facade style and colour of a building: a deterministic choice from its category, era and id.

Styles are generic looks of a building TYPE (a 1990s corridor apartment, a red-brick multi-household house, a
glass office tower). They are not reproductions of the real facade: 'model_type' in the database names the style
so a reader can tell which look was applied, and landmarks get their own entry in config/buildings.json.
"""
import hashlib

import numpy as np

# style -> wall texture (sbg.facade), ground-floor texture, bay width (m), wall tint palette (sRGB 0-1)
STYLES = {
    "tower_glass_blue":   dict(wall="curtain", ground="lobby", bay=1.5, tints=[(0.62, 0.78, 0.92), (0.55, 0.72, 0.86), (0.70, 0.84, 0.90), (0.58, 0.80, 0.84)]),
    "tower_glass_dark":   dict(wall="curtain", ground="lobby", bay=1.5, tints=[(0.38, 0.44, 0.50), (0.44, 0.42, 0.38), (0.32, 0.40, 0.44), (0.50, 0.52, 0.56)]),
    "tower_band":         dict(wall="ribbon", ground="lobby", bay=3.0, tints=[(0.86, 0.85, 0.82), (0.74, 0.72, 0.68), (0.80, 0.76, 0.70), (0.66, 0.67, 0.69)]),
    "office_grid_stone":  dict(wall="punched", ground="lobby", bay=3.2, tints=[(0.84, 0.80, 0.73), (0.72, 0.70, 0.67), (0.78, 0.74, 0.70), (0.62, 0.60, 0.58), (0.86, 0.84, 0.80)]),
    "office_ribbon":      dict(wall="ribbon", ground="storefront", bay=3.0, tints=[(0.82, 0.80, 0.76), (0.70, 0.71, 0.72), (0.76, 0.70, 0.64), (0.88, 0.87, 0.84)]),
    "office_glass":       dict(wall="curtain", ground="storefront", bay=1.6, tints=[(0.60, 0.74, 0.84), (0.46, 0.52, 0.56), (0.66, 0.80, 0.82)]),
    "officetel":          dict(wall="punched", ground="storefront", bay=3.0, tints=[(0.80, 0.78, 0.74), (0.66, 0.66, 0.67), (0.74, 0.70, 0.66), (0.56, 0.58, 0.62)]),
    "apt_corridor_1980s": dict(wall="apt_old", ground="apt_base", bay=3.6, side="gable", tints=[(0.90, 0.88, 0.80), (0.86, 0.84, 0.78), (0.88, 0.86, 0.84), (0.84, 0.86, 0.82)]),
    "apt_slab_1990s":     dict(wall="apt_mid", ground="apt_base", bay=3.8, side="gable", tints=[(0.92, 0.90, 0.84), (0.88, 0.89, 0.86), (0.90, 0.86, 0.80), (0.86, 0.88, 0.90)]),
    "apt_tower_2005plus": dict(wall="apt_new", ground="apt_base_stone", bay=3.9, side="gable_new", tints=[(0.84, 0.83, 0.80), (0.78, 0.78, 0.78), (0.86, 0.82, 0.76), (0.72, 0.74, 0.77)]),
    "villa_red_brick":    dict(wall="brick", ground="villa_base", bay=3.4, tints=[(0.72, 0.36, 0.28), (0.66, 0.34, 0.27), (0.76, 0.42, 0.32), (0.62, 0.32, 0.26)]),
    "villa_stone":        dict(wall="villa", ground="pilotis", bay=3.4, tints=[(0.80, 0.77, 0.72), (0.70, 0.69, 0.67), (0.84, 0.80, 0.72), (0.62, 0.62, 0.62), (0.76, 0.72, 0.66)]),
    "villa_stucco":       dict(wall="villa", ground="villa_base", bay=3.4, tints=[(0.90, 0.88, 0.82), (0.86, 0.84, 0.80), (0.82, 0.80, 0.74), (0.90, 0.86, 0.78)]),
    "house_stucco":       dict(wall="house", ground=None, bay=4.0, tints=[(0.90, 0.88, 0.83), (0.84, 0.80, 0.74), (0.88, 0.84, 0.76), (0.78, 0.76, 0.72)]),
    "house_brick":        dict(wall="brick", ground=None, bay=4.0, tints=[(0.70, 0.38, 0.30), (0.74, 0.44, 0.34), (0.64, 0.34, 0.28)]),
    "shop_tile":          dict(wall="shop", ground="storefront", bay=3.4, tints=[(0.84, 0.82, 0.78), (0.72, 0.70, 0.68), (0.78, 0.72, 0.64), (0.64, 0.64, 0.66), (0.88, 0.86, 0.80), (0.58, 0.52, 0.48)]),
    "shop_glass":         dict(wall="curtain", ground="storefront", bay=1.7, tints=[(0.58, 0.70, 0.78), (0.44, 0.50, 0.54), (0.64, 0.76, 0.78), (0.50, 0.46, 0.42)]),
    "shop_panel":         dict(wall="ribbon", ground="storefront", bay=3.2, tints=[(0.80, 0.80, 0.80), (0.60, 0.61, 0.63), (0.86, 0.82, 0.74), (0.42, 0.43, 0.45)]),
    "retail_box":         dict(wall="panel", ground="storefront", bay=6.0, tints=[(0.82, 0.80, 0.76), (0.70, 0.68, 0.66), (0.86, 0.84, 0.82)]),
    "hotel":              dict(wall="punched", ground="lobby", bay=3.4, tints=[(0.82, 0.76, 0.66), (0.70, 0.66, 0.62), (0.86, 0.84, 0.80), (0.60, 0.56, 0.54)]),
    "school":             dict(wall="school", ground=None, bay=4.2, tints=[(0.86, 0.80, 0.70), (0.82, 0.74, 0.66), (0.88, 0.86, 0.80), (0.78, 0.56, 0.44)]),
    "hospital":           dict(wall="ribbon", ground="lobby", bay=3.2, tints=[(0.90, 0.90, 0.88), (0.84, 0.86, 0.86), (0.86, 0.82, 0.76)]),
    "religious":          dict(wall="house", ground=None, bay=4.5, tints=[(0.74, 0.44, 0.34), (0.86, 0.84, 0.80), (0.70, 0.68, 0.64)]),
    "public":             dict(wall="punched", ground="lobby", bay=3.4, tints=[(0.84, 0.82, 0.78), (0.74, 0.72, 0.70), (0.80, 0.74, 0.68)]),
    "cultural":           dict(wall="panel", ground="lobby", bay=6.0, tints=[(0.80, 0.80, 0.80), (0.70, 0.68, 0.64), (0.88, 0.86, 0.84)]),
    "industrial":         dict(wall="panel", ground=None, bay=6.0, tints=[(0.72, 0.74, 0.76), (0.80, 0.78, 0.74), (0.60, 0.64, 0.68)]),
    "parking":            dict(wall="parking", ground=None, bay=5.0, tints=[(0.74, 0.73, 0.71), (0.66, 0.66, 0.66), (0.80, 0.78, 0.74)]),
    "gas_station":        dict(wall="panel", ground=None, bay=6.0, tints=[(0.90, 0.90, 0.90), (0.86, 0.86, 0.84)]),
    "greenhouse":         dict(wall="greenhouse", ground=None, bay=3.0, tints=[(0.90, 0.92, 0.92)]),
    "canopy":             dict(wall="panel", ground=None, bay=6.0, tints=[(0.86, 0.86, 0.86), (0.78, 0.80, 0.82)]),
    "shed":               dict(wall="panel", ground=None, bay=4.0, tints=[(0.74, 0.74, 0.72), (0.66, 0.68, 0.70), (0.80, 0.76, 0.70)]),
    # styles only style zones hand out (sbg/zones.py, config style_zones); no category picks them
    "ironworks":          dict(wall="panel", ground=None, bay=4.0, tints=[(0.50, 0.36, 0.30), (0.58, 0.58, 0.56), (0.34, 0.44, 0.56), (0.40, 0.48, 0.42), (0.68, 0.65, 0.60), (0.46, 0.44, 0.42)]),
    "ironworks_brick":    dict(wall="brick", ground="villa_base", bay=3.4, tints=[(0.62, 0.34, 0.27), (0.56, 0.32, 0.26), (0.66, 0.40, 0.32), (0.52, 0.36, 0.30)]),
    "art_shed":           dict(wall="brick", ground="storefront", bay=3.4, tints=[(0.86, 0.36, 0.24), (0.22, 0.50, 0.62), (0.92, 0.76, 0.24), (0.92, 0.92, 0.90), (0.30, 0.30, 0.32), (0.40, 0.62, 0.50)]),
}

_BY_CATEGORY = {
    "office": ["office_grid_stone", "office_ribbon", "office_glass", "office_ribbon", "office_grid_stone"],
    "officetel": ["officetel", "officetel", "office_glass"],
    "commercial": ["shop_tile", "shop_tile", "shop_panel", "shop_glass", "shop_tile"],
    "retail": ["retail_box", "shop_glass"],
    "house": ["house_stucco", "house_brick", "house_stucco"],
    "hotel": ["hotel"], "school": ["school"], "hospital": ["hospital"], "religious": ["religious"],
    "cultural": ["cultural"], "public": ["public"], "industrial": ["industrial"], "parking": ["parking"],
    "gas_station": ["gas_station"], "greenhouse": ["greenhouse"], "canopy": ["canopy"], "shed": ["shed"],
}


def seed(building_id):
    return int.from_bytes(hashlib.sha1(building_id.encode()).digest()[:8], "little")


def rng(building_id, salt=0):
    return np.random.default_rng(seed(building_id) + salt)


def pick(building_id, category, year, floors):
    """Style key for a building. Era decides the apartment and villa looks; the id decides among equals."""
    r = seed(building_id)
    if category == "apartment":
        if year and year < 1990:
            return "apt_corridor_1980s"
        if year and year >= 2005:
            return "apt_tower_2005plus"
        if not year:
            return "apt_tower_2005plus" if floors >= 25 else "apt_slab_1990s"
        return "apt_slab_1990s"
    if category == "villa":
        if year and year < 1998:
            return "villa_red_brick" if r % 10 < 7 else "villa_stucco"
        if year and year >= 2003:
            return "villa_stone" if r % 10 < 8 else "villa_stucco"
        return ["villa_red_brick", "villa_stone", "villa_stucco"][r % 3]
    if category == "office_tower":
        if year and year < 1995:
            return ["tower_band", "tower_band", "tower_glass_dark"][r % 3]
        return ["tower_glass_blue", "tower_glass_dark", "tower_glass_blue", "tower_band"][r % 4]
    if category == "commercial" and floors >= 8:
        return ["shop_glass", "shop_panel", "office_grid_stone"][r % 3]
    opts = _BY_CATEGORY.get(category, ["shop_tile"])
    return opts[r % len(opts)]


def tint(building_id, style):
    """Wall colour (sRGB) of a building: one of the style's palette entries with a small brightness shift."""
    g = rng(building_id, 7)
    tints = STYLES[style]["tints"]
    c = np.array(tints[int(g.integers(len(tints)))])
    return np.clip(c * (0.94 + 0.12 * g.random()), 0.0, 1.0)
