"""Heritage material library. One shared glTF material per name; textures are shared files (../textures/).

    texture   base name in shg.textures (albedo + normal), or None for a plain colour
    factor    baseColorFactor multiplier (linear RGB) on top of the texture
    rough     roughness factor;  metal: metallic factor
    panel     True: UVs are 0..1 per panel (doors, wall panels, bracket band v). False: UVs in metres,
              divided by the texture's size_m on export.
    alpha     'OPAQUE' or 'BLEND'
"""
MATERIALS = {
    "roof_tile":    dict(texture="roof_tile", factor=(1, 1, 1), rough=0.78),
    "ridge":        dict(texture="plaster", factor=(0.97, 0.97, 0.96), rough=0.9),
    "ridge_cap":    dict(texture="roof_tile", factor=(0.8, 0.8, 0.82), rough=0.8),
    "plaster":      dict(texture="plaster", factor=(1, 1, 1), rough=0.92),
    "wood":         dict(texture="wood", factor=(1, 1, 1), rough=0.7),
    "wood_dark":    dict(texture="wood", factor=(0.62, 0.6, 0.6), rough=0.75),
    "dancheong":    dict(texture="dancheong", factor=(1, 1, 1), rough=0.75, panel=True),
    "rafters":      dict(texture="rafters", factor=(1, 1, 1), rough=0.8),
    "door":         dict(texture="door_lattice", factor=(1, 1, 1), rough=0.75, panel=True),
    "wall_panel":   dict(texture="wall_panel", factor=(1, 1, 1), rough=0.9, panel=True),
    "gate_door":    dict(texture="gate_door", factor=(1, 1, 1), rough=0.65, panel=True),
    "granite":      dict(texture="granite", factor=(1, 1, 1), rough=0.82),
    "tomb_stone":   dict(texture="tomb_stone", factor=(1, 1, 1), rough=0.86),
    "ashlar":       dict(texture="ashlar", factor=(1, 1, 1), rough=0.88),
    "flagstone":    dict(texture="flagstone", factor=(1, 1, 1), rough=0.85),
    "brick_grey":   dict(texture="brick_grey", factor=(1, 1, 1), rough=0.88),
    "brick_red":    dict(texture="brick_red", factor=(1, 1, 1), rough=0.88),
    "soil":         dict(texture="soil", factor=(1, 1, 1), rough=0.95),
    "grass":        dict(texture="grass", factor=(1, 1, 1), rough=0.97),
    "earthwork":    dict(texture="grass", factor=(0.92, 0.95, 0.88), rough=0.97),
    "thatch":       dict(texture="thatch", factor=(1, 1, 1), rough=0.97),
    "slate":        dict(texture="slate", factor=(1, 1, 1), rough=0.6),
    "copper":       dict(texture="copper", factor=(1, 1, 1), rough=0.55, metal=0.3),
    "facade_brick": dict(texture="facade_brick", factor=(1, 1, 1), rough=0.8),
    "facade_stone": dict(texture="facade_stone", factor=(1, 1, 1), rough=0.8),
    "facade_plaster": dict(texture="facade_plaster", factor=(1, 1, 1), rough=0.8),
    "stone_beige":  dict(texture="granite", factor=(1.08, 1.03, 0.9), rough=0.8),
    "concrete":     dict(texture="granite", factor=(0.85, 0.85, 0.85), rough=0.9),
    "bark":         dict(texture="bark", factor=(1, 1, 1), rough=0.95),
    "foliage_pine": dict(texture="foliage_pine", factor=(1, 1, 1), rough=0.9),
    "foliage_broad": dict(texture="foliage_broad", factor=(1, 1, 1), rough=0.9),
    "red_paint":    dict(texture="red_paint", factor=(1, 1, 1), rough=0.6),
    "iron":         dict(texture=None, color=(0.16, 0.16, 0.17), rough=0.5, metal=0.7),
    "glass":        dict(texture=None, color=(0.32, 0.42, 0.48), rough=0.08, alpha="BLEND", opacity=0.45),
    "marker":       dict(texture=None, color=(0.85, 0.32, 0.12), rough=0.5),
}
NAMES = list(MATERIALS)


def gltf_material(name, tex_index, tex_info):
    """glTF material dict. tex_index: {texture base name: (albedo texture index, normal texture index)}."""
    m = MATERIALS[name]
    mat = {"name": "HER_" + name, "pbrMetallicRoughness": {"metallicFactor": m.get("metal", 0.0),
                                                           "roughnessFactor": m["rough"]}}
    if m["texture"]:
        a, n = tex_index[m["texture"]]
        mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": a}
        mat["pbrMetallicRoughness"]["baseColorFactor"] = [*m["factor"], 1.0]
        mat["normalTexture"] = {"index": n, "scale": 1.0}
    else:
        mat["pbrMetallicRoughness"]["baseColorFactor"] = [*m["color"], m.get("opacity", 1.0)]
    if m.get("alpha") == "BLEND":
        mat["alphaMode"] = "BLEND"
        mat["doubleSided"] = True
    if name.startswith("foliage"):
        mat["doubleSided"] = True
    return mat


def uv_scale(name, tex_info):
    """Divisor that turns metre UVs into texture UVs (1, 1 for panel materials and plain colours)."""
    m = MATERIALS[name]
    if not m["texture"] or m.get("panel"):
        return (1.0, 1.0)
    return tuple(tex_info[m["texture"]]["size_m"])
