"""Collections and materials of the road model. Pure Python + NumPy: imported by the GIS-side builder,
by Blender and by the GLB writer alike."""
import numpy as np

COLLECTIONS = ["ROAD_MAIN", "ROAD_RAMP", "ROAD_INTERCHANGE", "ROAD_TUNNEL", "ROAD_UNDERPASS", "ROAD_ELEVATED",
               "ROAD_BRIDGE", "ROAD_PIER", "ROAD_BARRIER", "ROAD_MARKINGS", "ROAD_LIGHTING", "ROAD_ACCESSORIES"]
C = {name: i for i, name in enumerate(COLLECTIONS)}

# material name -> (sRGB colour, roughness, metallic, emissive strength, alpha)
MATERIALS = {
    "asphalt":         ((0.155, 0.160, 0.170), 0.92, 0.0, 0.0, 1.0),
    "asphalt_tunnel":  ((0.135, 0.138, 0.145), 0.90, 0.0, 0.0, 1.0),
    "concrete":        ((0.640, 0.630, 0.600), 0.85, 0.0, 0.0, 1.0),
    "concrete_dark":   ((0.470, 0.465, 0.450), 0.88, 0.0, 0.0, 1.0),
    "retaining_wall":  ((0.560, 0.545, 0.510), 0.90, 0.0, 0.0, 1.0),
    "kerb":            ((0.700, 0.695, 0.670), 0.85, 0.0, 0.0, 1.0),
    "sidewalk":        ((0.560, 0.540, 0.510), 0.90, 0.0, 0.0, 1.0),
    "verge":           ((0.330, 0.370, 0.250), 0.95, 0.0, 0.0, 1.0),
    "marking_white":   ((0.900, 0.900, 0.880), 0.60, 0.0, 0.0, 1.0),
    "marking_yellow":  ((0.900, 0.700, 0.120), 0.60, 0.0, 0.0, 1.0),
    "steel":           ((0.620, 0.640, 0.650), 0.45, 0.8, 0.0, 1.0),
    "tunnel_panel":    ((0.860, 0.860, 0.820), 0.35, 0.0, 0.0, 1.0),
    "tunnel_lining":   ((0.330, 0.330, 0.330), 0.90, 0.0, 0.0, 1.0),
    "light":           ((1.000, 0.930, 0.780), 0.40, 0.0, 6.0, 1.0),
    "noise_panel":     ((0.480, 0.560, 0.520), 0.60, 0.3, 0.0, 1.0),
    "glass":           ((0.700, 0.820, 0.860), 0.08, 0.0, 0.0, 0.32),
    "portal":          ((0.590, 0.580, 0.550), 0.88, 0.0, 0.0, 1.0),
    "sign_green":      ((0.050, 0.330, 0.200), 0.55, 0.0, 0.0, 1.0),
    "equipment_red":   ((0.720, 0.090, 0.070), 0.50, 0.0, 0.0, 1.0),
    "exit_sign":       ((0.150, 0.850, 0.400), 0.40, 0.0, 3.0, 1.0),
}
MATERIAL_NAMES = list(MATERIALS)
M = {name: i for i, name in enumerate(MATERIAL_NAMES)}

# how a material is drawn on the web: one vertex-coloured primitive per class
RENDER_CLASS = {name: "opaque" for name in MATERIALS}
RENDER_CLASS.update(marking_white="markings", marking_yellow="markings", light="emissive", exit_sign="emissive", glass="glass")


def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def vertex_normals(verts, tris):
    n = np.zeros(verts.shape, np.float64)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def primitives(data, tile_size):
    """Tile arrays (v, uv, t, mat) -> web primitives in the glTF frame (x east, y up, z south, tile-local).

    Returns [(class name, positions, normals, colours or None, uv, triangles)]. Colours are linear RGBA;
    asphalt gets a slight seeded tone variation so large surfaces are not perfectly uniform.
    """
    v, t, mat = data["v"].astype(np.float64), data["t"], data["mat"]
    normals = vertex_normals(v, t)
    pos = np.column_stack([v[:, 0], v[:, 2], tile_size - v[:, 1]]).astype(np.float32)
    nrm = np.column_stack([normals[:, 0], normals[:, 2], -normals[:, 1]])
    vmat = np.zeros(len(v), np.int64)
    vmat[t.ravel()] = np.repeat(mat, 3)
    base = np.array([srgb_to_linear(MATERIALS[n][0]) for n in MATERIAL_NAMES])
    colour = base[vmat]
    tone = 1.0 + 0.07 * np.sin(v[:, 0] * 0.11 + 1.3) * np.sin(v[:, 1] * 0.13 + 0.4)      # ~50 m patches
    is_road = np.isin(vmat, [M["asphalt"], M["asphalt_tunnel"], M["sidewalk"], M["verge"]])
    colour = colour * np.where(is_road, tone, 1.0)[:, None]
    colour = np.column_stack([colour, np.ones(len(v))]).astype(np.float32)
    cls_of_mat = np.array([RENDER_CLASS[n] for n in MATERIAL_NAMES])
    out = []
    for cls in ("opaque", "markings", "emissive", "glass"):
        tri = t[cls_of_mat[mat] == cls]
        if not len(tri):
            continue
        used, inverse = np.unique(tri, return_inverse=True)
        out.append((cls, pos[used], nrm[used], colour[used] if cls != "glass" else None,
                    data["uv"][used], inverse.reshape(-1, 3)))
    return out
