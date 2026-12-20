"""Terrain surface colour from land cover, slope, elevation and water.

Land cover is ESA WorldCover 10 m (satellite classification, 2021), so "forest",
"built-up", "grass" here are observed classes, not guesses from the terrain shape.
Two rule-based additions: bare rock on very steep ground and the bed under water.
Class edges are blended over about one grid cell so no hard colour seams appear.
"""
import numpy as np

# WorldCover class -> (name, sRGB colour)
CLASSES = {
    10: ("forest", (0.19, 0.31, 0.16)),
    20: ("shrub", (0.36, 0.42, 0.22)),
    30: ("grass", (0.42, 0.51, 0.27)),
    40: ("cropland", (0.57, 0.55, 0.33)),
    50: ("built_up", (0.66, 0.63, 0.59)),
    60: ("bare", (0.66, 0.60, 0.50)),
    80: ("water", (0.40, 0.40, 0.33)),
    90: ("wetland", (0.38, 0.44, 0.30)),
}
FALLBACK = (0.50, 0.50, 0.42)          # class 0 / anything unlisted
ROCK = (0.50, 0.48, 0.45)              # weathered granite
RIVER_BED = (0.33, 0.33, 0.27)
ROCK_SLOPE_DEG = (33.0, 46.0)          # rock fades in between these slopes
HIGH_FOREST_M = (150.0, 650.0)         # forest darkens slightly with elevation


def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def colors(height, slope_deg, landcover, water_kind, blend_cells=1.0, seed=7):
    """(rows, cols, 3) uint8 sRGB colour for every sample of the master grid."""
    from scipy.ndimage import gaussian_filter  # SciPy only needed here, not inside Blender

    rgb = np.zeros(height.shape + (3,), np.float32)
    total = np.zeros(height.shape, np.float32)
    for code, (_, colour) in CLASSES.items():
        w = gaussian_filter((landcover == code).astype(np.float32), blend_cells)
        rgb += w[..., None] * srgb_to_linear(colour)
        total += w
    rgb += (1.0 - np.clip(total, 0.0, 1.0))[..., None] * srgb_to_linear(FALLBACK)

    forest = gaussian_filter((landcover == 10).astype(np.float32), blend_cells)
    rgb *= (1.0 - 0.22 * forest * smoothstep(*HIGH_FOREST_M, height))[..., None]
    rock = smoothstep(*ROCK_SLOPE_DEG, slope_deg)[..., None]
    rgb = rgb * (1.0 - rock) + srgb_to_linear(ROCK) * rock
    wet = gaussian_filter((water_kind > 0).astype(np.float32), blend_cells)[..., None]
    rgb = rgb * (1.0 - wet) + srgb_to_linear(RIVER_BED) * wet

    # Mild natural variation: broad patches (+-6 %) and per-sample grain (+-3 %). Seeded, so reproducible.
    rng = np.random.default_rng(seed)
    patches = gaussian_filter(rng.standard_normal(height.shape).astype(np.float32), 12.0)
    patches /= max(float(patches.std()), 1e-6)
    grain = rng.random(height.shape, dtype=np.float32) - 0.5
    rgb *= (1.0 + 0.03 * np.clip(patches, -2.0, 2.0) + 0.06 * grain)[..., None]
    return np.round(linear_to_srgb(rgb) * 255.0).astype(np.uint8)


def to_linear_rgba(srgb_u8):
    """uint8 sRGB (..., 3) -> float32 linear RGBA (..., 4) for mesh colour attributes."""
    lin = srgb_to_linear(srgb_u8.astype(np.float32) / 255.0)
    return np.concatenate([lin, np.ones_like(lin[..., :1])], axis=-1).astype(np.float32)
