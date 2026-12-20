"""Procedural PBR textures (albedo + tangent-space normal map), drawn with NumPy, no photographs.

Every texture tiles seamlessly (all noise is periodic, all patterns have an integer number of repeats per image).
Textures that cover a known real size ('size_m') are mapped with world-scale UVs; panel textures (doors, walls,
bracket band) are mapped 0..1 per panel. Written as JPEG to output/heritage/textures/.

These are generic material patterns of the building type (grey clay roof tiles, red-brown timber, the colour
families of 단청), not reproductions of a particular building's painting.
"""
import warnings

import numpy as np

N = 512
RNG_SEED = 20261217


def _rng(name):
    return np.random.default_rng(RNG_SEED + sum(map(ord, name)))


def noise(rng, n=N, beta=2.0, lo=1.0):
    """Periodic fractal noise in [0, 1] (FFT of a power-law spectrum)."""
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2) * n
    with np.errstate(divide="ignore"):
        amp = np.where(f >= lo, f ** (-beta / 2.0), 0.0)
    spec = amp * np.exp(2j * np.pi * rng.random((n, n)))
    a = np.real(np.fft.ifft2(spec))
    return (a - a.min()) / (np.ptp(a) + 1e-9)


def grid(n=N):
    v, u = np.mgrid[0:n, 0:n] / n
    return u, v


def srgb(hex_colour):
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float64) / 255.0


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t


def normal_map(h, strength):
    """Height (rows = +v down the image) -> tangent-space normal (+X right, +Y up the image, glTF convention)."""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * N
    gr = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * N
    n = np.stack([-gx * strength, gr * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def voronoi(rng, cells, n=N):
    """Periodic Voronoi: (cell id, distance to edge in pixels) for 'cells' random seeds."""
    from scipy.spatial import cKDTree
    pts = rng.random((cells, 2)) * n
    tiled = np.vstack([pts + [dx, dy] for dx in (-n, 0, n) for dy in (-n, 0, n)])
    ids = np.tile(np.arange(cells), 9)
    yy, xx = np.mgrid[0:n, 0:n]
    q = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])
    d, k = cKDTree(tiled).query(q, 2)
    edge = (d[:, 1] - d[:, 0]).reshape(n, n) * 0.5
    return ids[k[:, 0]].reshape(n, n), edge


def bricks(u, v, cols, rows, mortar, rng, stagger=0.5):
    """Running-bond pattern: (brick id, height 0 at mortar .. 1 in the brick)."""
    r = np.floor(v * rows)
    shift = (r % 2) * stagger
    c = np.floor(u * cols + shift)
    fu = (u * cols + shift) % 1.0
    fv = (v * rows) % 1.0
    du = np.minimum(fu, 1 - fu) / max(mortar * rows / cols, 1e-6)
    dv = np.minimum(fv, 1 - fv) / mortar
    h = np.clip(np.minimum(du, dv), 0, 1)
    bid = (r * 131 + (c % cols)) % 997
    return bid, h


def tone(bid, rng, spread):
    table = 1.0 + (rng.random(1000) - 0.5) * 2 * spread
    return table[bid.astype(int)]


# --------------------------------------------------------------------------------- the textures

def t_roof_tile():
    """Grey clay roof (기와): convex cover tiles (수키와) over concave pan tiles (암키와), 4 x 4 courses.
    u across the slope, v down the slope."""
    rng = _rng("roof")
    u, v = grid()
    cu = (u * 4) % 1.0                       # one cover-tile column per quarter
    cv = (v * 4) % 1.0                       # one course per quarter
    w = 0.34                                 # half width of the cover tile, in column units
    x = (cu - 0.5) / w
    cover = np.sqrt(np.clip(1 - x ** 2, 0, 1))
    pan = 0.25 * (1 - np.cos(2 * np.pi * cu))
    step = 0.18 * cv                         # each course overlaps the one below
    h = np.where(np.abs(x) < 1, 0.55 + 0.45 * cover + 0.6 * step, pan * 0.6 + step * 0.5)
    h += 0.02 * noise(rng, beta=1.4)
    col = np.floor(u * 4) + 7 * np.floor(v * 4 + (np.abs(x) < 1) * 0.5)
    t = tone(col % 997, rng, 0.07)
    base = srgb("#55585d")
    alb = base[None, None] * (0.72 + 0.32 * h[..., None]) * t[..., None]
    alb = mix(alb, srgb("#3d3f43"), 0.3 * (1 - cover) * (np.abs(x) < 1.15) * (cv < 0.12))
    alb *= (0.94 + 0.08 * noise(rng, beta=1.0))[..., None]
    return alb, normal_map(h, 1.6), {"size_m": [1.32, 1.44], "roughness": 0.78}


def t_plaster():
    rng = _rng("plaster")
    n1 = noise(rng, beta=2.2)
    alb = mix(srgb("#e9e5dc")[None, None] * np.ones((N, N, 1)), srgb("#d7d1c4"), n1 * 0.8)
    return alb, normal_map(n1 * 0.02 + noise(rng, beta=1.0) * 0.01, 2.0), {"size_m": [2.0, 2.0], "roughness": 0.92}


def t_wood():
    """Red-brown painted timber (석간주), vertical grain."""
    rng = _rng("wood")
    u, v = grid()
    g = noise(rng, beta=1.0)
    stretch = np.roll(g, 0, 0)
    stretch = (stretch + np.roll(stretch, 3, 0) + np.roll(stretch, 6, 0) + np.roll(stretch, 9, 0)) / 4
    grain = 0.5 + 0.5 * np.sin(u * 2 * np.pi * 24 + stretch * 9)
    alb = mix(srgb("#7b3a28")[None, None] * np.ones((N, N, 1)), srgb("#5d2a1d"), grain * 0.45 + 0.2 * noise(rng, beta=2.0))
    return alb, normal_map(grain * 0.01, 2.0), {"size_m": [1.0, 2.0], "roughness": 0.7}


def t_dancheong():
    """Painted bracket band (단청): green ground (뇌록), red and blue bands, repeated motifs. u along the band
    (2.4 m per image), v from top (0) to bottom (1) of the band."""
    rng = _rng("dancheong")
    u, v = grid()
    green, red, blue, white, ochre, black = (srgb(c) for c in ("#2f8466", "#a8402a", "#2b4f8f", "#ece6d6", "#c99a3d", "#22201f"))
    alb = np.ones((N, N, 3)) * green
    vv = v[..., None]
    alb[:] = np.select([vv < 0.10, vv < 0.13, vv > 0.90, vv > 0.87], [red, white, red, white], green)
    # brackets: 6 blocks per image, each a stack of arms (공포 부재) painted in alternating colours
    cu = (u * 6) % 1.0
    block = (np.abs(cu - 0.5) < 0.30) & (v > 0.16) & (v < 0.84)
    arm = np.floor((v - 0.16) / 0.68 * 4)
    alb = np.where(block[..., None], np.where((arm % 2 == 0)[..., None], green, blue), alb)
    edge = block & ((np.abs(np.abs(cu - 0.5) - 0.30) < 0.02) | (np.abs(((v - 0.16) / 0.68 * 4) % 1 - 0.5) > 0.46))
    alb = np.where(edge[..., None], white, alb)
    # rosette (머리초) between blocks
    dc = np.minimum(cu, 1 - cu)
    rr = np.hypot(dc * 6 / 1.0, (v - 0.5) * 1.2)
    ros = rr < 0.32
    alb = np.where(ros[..., None], np.where((rr < 0.12)[..., None], ochre, np.where((rr < 0.22)[..., None], red, white)), alb)
    alb = np.where(((v > 0.10) & (v < 0.104) | (v > 0.896) & (v < 0.9))[..., None], black, alb)
    alb *= (0.9 + 0.12 * noise(rng, beta=1.2))[..., None]
    h = block * 0.6 + ros * 0.2
    return alb, normal_map(h.astype(float) * 0.05, 1.0), {"panel": True, "u_size_m": 2.4, "roughness": 0.75}


def t_rafters():
    """Eave underside: round rafters (서까래) painted green with red-ended tips, boards (개판) between.
    u along the eave (4 rafters per 1.2 m), v along the rafters (2 m)."""
    rng = _rng("rafters")
    u, v = grid()
    cu = (u * 4) % 1.0
    x = (cu - 0.5) / 0.32
    raf = np.sqrt(np.clip(1 - x ** 2, 0, 1))
    is_raf = np.abs(x) < 1
    board = mix(np.ones((N, N, 3)) * srgb("#b55a37"), srgb("#93432a"), noise(rng, beta=1.5) * 0.6)
    raf_col = mix(np.ones((N, N, 3)) * srgb("#2d7d60"), srgb("#245f4a"), (1 - raf) * 0.8)
    alb = np.where(is_raf[..., None], raf_col, board)
    alb = np.where((is_raf & (np.abs(x) > 0.82))[..., None], srgb("#e6dfcf"), alb)
    return alb, normal_map(raf * 0.06, 1.2), {"size_m": [1.2, 2.0], "roughness": 0.8}


def t_door_lattice():
    """Lattice door panel (띠살 창호): paper behind thin vertical bars with three groups of horizontal bars,
    red-brown frame. One panel per image."""
    rng = _rng("door")
    u, v = grid()
    paper = mix(np.ones((N, N, 3)) * srgb("#ece3cd"), srgb("#d8ccb0"), noise(rng, beta=2.0) * 0.7)
    frame = (u < 0.06) | (u > 0.94) | (v < 0.04) | (v > 0.96) | (np.abs(v - 0.62) < 0.02)
    bars_v = ((u * 14) % 1.0 < 0.18)
    groups = (np.abs(v - 0.10) < 0.05) | (np.abs(v - 0.34) < 0.05) | (np.abs(v - 0.55) < 0.04)
    bars_h = groups & ((v * 90) % 1.0 < 0.35)
    low = v > 0.64                            # lower panel: solid boards
    wood = mix(np.ones((N, N, 3)) * srgb("#7b3a28"), srgb("#5b2a1c"), noise(rng, beta=1.0) * 0.5)
    alb = np.where((frame | bars_v | bars_h | low)[..., None], wood, paper)
    h = (frame * 1.0 + (bars_v | bars_h) * 0.6 + low * 0.3).astype(float)
    return alb, normal_map(h * 0.02, 1.0), {"panel": True, "roughness": 0.75}


def t_wall_panel():
    """Plaster wall panel with red-brown timber framing (중방, 인방): one bay per image."""
    rng = _rng("wallpanel")
    u, v = grid()
    plaster, _, _ = t_plaster()
    wood = mix(np.ones((N, N, 3)) * srgb("#7b3a28"), srgb("#5b2a1c"), noise(rng, beta=1.0) * 0.5)
    frame = (u < 0.05) | (u > 0.95) | (v < 0.06) | (v > 0.94) | (np.abs(v - 0.55) < 0.035)
    alb = np.where(frame[..., None], wood, plaster)
    return alb, normal_map(frame.astype(float) * 0.02, 1.0), {"panel": True, "roughness": 0.9}


def t_gate_door():
    """Plank gate leaves painted red, with rows of iron studs."""
    rng = _rng("gatedoor")
    u, v = grid()
    planks = (u * 8) % 1.0
    red = mix(np.ones((N, N, 3)) * srgb("#8f2f22"), srgb("#6f2219"), noise(rng, beta=1.0) * 0.5 + 0.3 * (planks < 0.03))
    stud = (np.hypot(((u * 8) % 1 - 0.5) * 1.0, ((v * 12) % 1 - 0.5) * 0.66) < 0.09)
    alb = np.where(stud[..., None], srgb("#2a2826"), red)
    h = (planks < 0.03) * -0.3 + stud * 1.0
    return alb, normal_map(h.astype(float) * 0.03, 1.0), {"panel": True, "roughness": 0.65}


def t_granite(name="granite", base="#b9b6ae", dark="#8f8b84"):
    rng = _rng(name)
    n1, n2 = noise(rng, beta=2.4), noise(rng, beta=0.6)
    speck = (n2 > 0.78).astype(float) * 0.35 + (n2 < 0.18).astype(float) * 0.2
    alb = mix(np.ones((N, N, 3)) * srgb(base), srgb(dark), np.clip(n1 * 0.7 + speck, 0, 1))
    return alb, normal_map(n1 * 0.02 + n2 * 0.004, 2.0), {"size_m": [2.0, 2.0], "roughness": 0.82}


def t_ashlar():
    """Fortress wall masonry (성돌): courses of large, slightly irregular dressed stones, 4 m per image."""
    rng = _rng("ashlar")
    u, v = grid()
    rows = 9
    r = np.floor(v * rows)
    jitter = rng.random(rows)
    lens = rng.integers(4, 8, rows)
    c = np.floor(u * lens[r.astype(int)] + jitter[r.astype(int)])
    fu = (u * lens[r.astype(int)] + jitter[r.astype(int)]) % 1.0
    fv = (v * rows) % 1.0
    warp = noise(rng, beta=2.6) * 0.18
    d = np.minimum(np.minimum(fu, 1 - fu) * 3.0, np.minimum(fv + warp * 0.3, 1 - fv) * 1.6)
    h = np.clip(d / 0.12, 0, 1) ** 0.6 * (0.85 + 0.15 * noise(rng, beta=1.8))
    t = tone((r * 17 + c) % 997, rng, 0.10)
    stone = mix(np.ones((N, N, 3)) * srgb("#b4ad9f"), srgb("#8a8476"), noise(rng, beta=2.0) * 0.8)
    alb = stone * t[..., None] * (0.55 + 0.45 * h[..., None])
    return alb, normal_map(h * 0.05, 1.4), {"size_m": [4.0, 4.0], "roughness": 0.88}


def t_flagstone():
    """Irregular granite paving (박석)."""
    rng = _rng("flag")
    cid, edge = voronoi(rng, 60)
    h = np.clip(edge / 5.0, 0, 1) ** 0.5
    t = tone(cid % 997, rng, 0.09)
    stone = mix(np.ones((N, N, 3)) * srgb("#b3ada2"), srgb("#8e887c"), noise(rng, beta=2.2) * 0.7)
    alb = stone * t[..., None] * (0.6 + 0.4 * h[..., None])
    return alb, normal_map(h * 0.04, 1.2), {"size_m": [6.0, 6.0], "roughness": 0.85}


def t_brick(name, base, dark, cols, rows, size):
    rng = _rng(name)
    u, v = grid()
    bid, h = bricks(u, v, cols, rows, 0.12, rng)
    t = tone(bid, rng, 0.08)
    b = mix(np.ones((N, N, 3)) * srgb(base), srgb(dark), noise(rng, beta=1.6) * 0.6) * t[..., None]
    mortar = srgb("#c9c3b6")
    alb = mix(mortar[None, None] * np.ones((N, N, 1)), b, np.clip(h * 3, 0, 1))
    return alb, normal_map(h * 0.02, 1.5), {"size_m": [size, size], "roughness": 0.88}


def t_soil():
    rng = _rng("soil")
    n1, n2 = noise(rng, beta=2.0), noise(rng, beta=0.8)
    alb = mix(np.ones((N, N, 3)) * srgb("#c9b896"), srgb("#a8956f"), n1 * 0.7 + (n2 > 0.75) * 0.2)
    return alb, normal_map(n2 * 0.01, 1.5), {"size_m": [4.0, 4.0], "roughness": 0.95}


def t_grass():
    rng = _rng("grass")
    n1, n2 = noise(rng, beta=2.2), noise(rng, beta=0.7)
    alb = mix(np.ones((N, N, 3)) * srgb("#5e7a3a"), srgb("#3f5a28"), n1 * 0.8 + n2 * 0.25)
    alb = mix(alb, srgb("#8a8a52"), (noise(rng, beta=2.8) > 0.72) * 0.35)
    return alb, normal_map(n2 * 0.01, 2.0), {"size_m": [4.0, 4.0], "roughness": 0.97}


def t_thatch():
    rng = _rng("thatch")
    u, v = grid()
    s = noise(rng, beta=0.8)
    streak = np.zeros_like(s)
    for k in range(12):
        streak += np.roll(s, k * 3, 0)
    streak /= 12
    alb = mix(np.ones((N, N, 3)) * srgb("#a48a5a"), srgb("#6f5a37"), np.clip(streak * 1.4 - 0.2, 0, 1))
    return alb, normal_map(streak * 0.03, 1.5), {"size_m": [2.0, 2.0], "roughness": 0.97}


def t_slate():
    rng = _rng("slate")
    u, v = grid()
    bid, h = bricks(u, v, 4, 6, 0.05, rng)
    alb = mix(np.ones((N, N, 3)) * srgb("#4b4f55"), srgb("#3a3d42"), noise(rng, beta=1.5) * 0.7) * tone(bid, rng, 0.06)[..., None]
    return alb, normal_map(h * 0.015, 1.0), {"size_m": [1.2, 1.2], "roughness": 0.6}


def t_copper():
    rng = _rng("copper")
    n1 = noise(rng, beta=2.0)
    alb = mix(np.ones((N, N, 3)) * srgb("#6fa38c"), srgb("#4b7a66"), n1)
    return alb, normal_map(n1 * 0.01, 1.0), {"size_m": [3.0, 3.0], "roughness": 0.55}


def t_facade(name, wall_fn, lintel="#ddd6c6", glass="#2a3641", frame="#e8e4da"):
    """One window bay per image: 3.6 m wide x 3.8 m (one storey) high."""
    rng = _rng(name)
    u, v = grid()
    alb, nrm, _ = wall_fn()
    win = (np.abs(u - 0.5) < 0.2) & (v > 0.28) & (v < 0.82)
    fr = win & ((np.abs(np.abs(u - 0.5) - 0.2) < 0.018) | (v < 0.30) | (v > 0.80) | (np.abs(u - 0.5) < 0.008) | (np.abs(v - 0.45) < 0.008))
    lin = (np.abs(u - 0.5) < 0.24) & (v > 0.22) & (v < 0.28)
    sill = (np.abs(u - 0.5) < 0.23) & (v > 0.82) & (v < 0.86)
    g = mix(np.ones((N, N, 3)) * srgb(glass), srgb("#5b6f80"), noise(rng, beta=2.0) * 0.4 + (1 - v) * 0.2)
    alb = np.where(win[..., None], g, alb)
    alb = np.where(fr[..., None], srgb(frame), alb)
    alb = np.where((lin | sill)[..., None], srgb(lintel), alb)
    h = -0.6 * win + 0.4 * (lin | sill)
    return alb, normal_map(h.astype(float) * 0.03, 1.0), {"size_m": [3.6, 3.8], "roughness": 0.8}


def t_bark():
    rng = _rng("bark")
    u, v = grid()
    s = noise(rng, beta=1.0)
    for k in range(6):
        s = s + np.roll(s, 4, 0)
    s = (s - s.min()) / np.ptp(s)
    alb = mix(np.ones((N, N, 3)) * srgb("#6b4e3a"), srgb("#3e2c20"), s)
    return alb, normal_map(s * 0.05, 1.5), {"size_m": [1.0, 2.0], "roughness": 0.95}


def t_foliage(name, base, dark):
    rng = _rng(name)
    n1, n2 = noise(rng, beta=1.2), noise(rng, beta=2.5)
    alb = mix(np.ones((N, N, 3)) * srgb(base), srgb(dark), np.clip(n1 * 0.9 + n2 * 0.4 - 0.15, 0, 1))
    return alb, normal_map(n1 * 0.06, 1.5), {"size_m": [3.0, 3.0], "roughness": 0.9}


def t_red_paint():
    rng = _rng("red")
    alb = mix(np.ones((N, N, 3)) * srgb("#a52f22"), srgb("#842419"), noise(rng, beta=1.5) * 0.6)
    return alb, normal_map(noise(rng) * 0.003, 1.0), {"size_m": [2.0, 2.0], "roughness": 0.6}


TEXTURES = {
    "roof_tile": t_roof_tile, "plaster": t_plaster, "wood": t_wood, "dancheong": t_dancheong, "rafters": t_rafters,
    "door_lattice": t_door_lattice, "wall_panel": t_wall_panel, "gate_door": t_gate_door,
    "granite": t_granite, "tomb_stone": lambda: t_granite("tomb_stone", "#a9a59b", "#7d796f"),
    "ashlar": t_ashlar, "flagstone": t_flagstone,
    "brick_grey": lambda: t_brick("brick_grey", "#7d7f80", "#5f6162", 4, 16, 1.2),
    "brick_red": lambda: t_brick("brick_red", "#94513a", "#6e3626", 5, 20, 1.2),
    "soil": t_soil, "grass": t_grass, "thatch": t_thatch, "slate": t_slate, "copper": t_copper,
    "facade_brick": lambda: t_facade("facade_brick", lambda: t_brick("fb", "#94513a", "#6e3626", 12, 48, 3.6)),
    "facade_stone": lambda: t_facade("facade_stone", lambda: t_brick("fs", "#c8bfa9", "#a89f89", 6, 10, 3.6)),
    "facade_plaster": lambda: t_facade("facade_plaster", lambda: t_granite("fp", "#ddd5c3", "#c4bca9"), lintel="#bdb5a3"),
    "bark": t_bark, "foliage_pine": lambda: t_foliage("pine", "#3d5a32", "#22351d"),
    "foliage_broad": lambda: t_foliage("broad", "#5a7a3a", "#364d22"), "red_paint": t_red_paint,
}


def write_all(out_dir, quality=86):
    """Write <name>_albedo.jpg and <name>_normal.jpg for every texture. Returns {name: info}."""
    import rasterio
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn in TEXTURES.items():
            alb, nrm, meta = fn()
            for kind, img in (("albedo", alb), ("normal", nrm)):
                data = np.clip(np.round(np.transpose(img, (2, 0, 1)) * 255), 0, 255).astype(np.uint8)
                with rasterio.open(out_dir / f"{name}_{kind}.jpg", "w", driver="JPEG", width=N, height=N, count=3,
                                   dtype="uint8", QUALITY=quality) as dst:
                    dst.write(data)
            info[name] = meta
    return info
