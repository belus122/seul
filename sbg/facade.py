"""Procedural facade textures, drawn with NumPy. No photographs.

Every wall texture tiles in both directions and covers BAYS x FLOORS repeats of one bay and one storey, so a wall
is mapped with u = bays / BAYS and v = storeys / FLOORS. Walls are drawn near white: the building's own colour is
multiplied in through vertex colours, glass stays dark. A wall pier sits at the left edge of every bay, so a wall
facet too short for a window can sample u ~ 0 and come out as plain wall.

These are generic looks of a building type, not the real facade of any building.
"""
import warnings

import numpy as np

from shg.textures import noise

N = 512
SEED = 20261219


def _rng(name):
    return np.random.default_rng(SEED + sum(map(ord, name)))


class Canvas:
    """RGB image addressed in fractions: x 0..1 left to right, y 0..1 bottom to top."""

    def __init__(self, colour=(0.93, 0.93, 0.93)):
        self.a = np.ones((N, N, 3)) * np.asarray(colour, float)

    def _box(self, x0, x1, y0, y1):
        c0, c1 = int(round(x0 * N)), int(round(x1 * N))
        r0, r1 = int(round((1 - y1) * N)), int(round((1 - y0) * N))
        return slice(max(r0, 0), min(max(r1, r0 + 1), N)), slice(max(c0, 0), min(max(c1, c0 + 1), N))

    def rect(self, x0, x1, y0, y1, colour, alpha=1.0):
        s = self._box(x0, x1, y0, y1)
        self.a[s] = self.a[s] * (1 - alpha) + np.asarray(colour, float) * alpha

    def vgrad(self, x0, x1, y0, y1, bottom, top):
        s = self._box(x0, x1, y0, y1)
        rows = s[0].stop - s[0].start
        t = np.linspace(1, 0, rows)[:, None, None]
        self.a[s] = np.asarray(bottom, float) * (1 - t) + np.asarray(top, float) * t

    def shade(self, x0, x1, y0, y1, factor):
        s = self._box(x0, x1, y0, y1)
        self.a[s] *= factor

    def grain(self, rng, amount=0.05, beta=2.2):
        self.a *= (1 - amount / 2 + amount * noise(rng, N, beta))[..., None]

    def done(self):
        return np.clip(self.a, 0, 1)


GLASS = [(0.10, 0.14, 0.19), (0.13, 0.17, 0.21), (0.09, 0.12, 0.16), (0.16, 0.20, 0.24), (0.12, 0.15, 0.17)]
FRAME = (0.80, 0.80, 0.80)


def window(c, rng, x0, x1, y0, y1, splits=2, frame=0.010, frame_colour=FRAME, sill=True, lit=0.025, blind=0.35):
    """A framed window with 'splits' panes side by side. Glass is a dark vertical gradient (brighter towards the
    top, like a reflected sky); some panes show a pale blind or curtain, a few a warm interior."""
    c.rect(x0, x1, y0, y1, frame_colour)
    if sill:
        c.shade(x0 - 0.004, x1 + 0.004, y0 - 0.014, y0, 0.80)
    w = (x1 - x0 - frame * (splits + 1)) / splits
    for k in range(splits):
        a = x0 + frame + k * (w + frame)
        g = np.array(GLASS[int(rng.integers(len(GLASS)))])
        if rng.random() < lit:
            g = np.array([0.34, 0.30, 0.24])
        c.vgrad(a, a + w, y0 + frame, y1 - frame, g * 0.85, g * 1.35 + 0.05)
        if rng.random() < blind:
            depth = rng.uniform(0.25, 0.9)
            tone = rng.uniform(0.55, 0.78)
            c.rect(a, a + w, y1 - frame - depth * (y1 - y0 - 2 * frame), y1 - frame, (tone, tone, tone * 0.97), 0.85)


def _cells(bays, floors):
    for j in range(floors):
        for i in range(bays):
            yield i / bays, (i + 1) / bays, j / floors, (j + 1) / floors


def t_curtain():
    """Glass curtain wall: four mullion bays by two storeys, a spandrel strip at each floor line."""
    rng = _rng("curtain")
    c = Canvas((0.74, 0.76, 0.78))
    for x0, x1, y0, y1 in _cells(4, 2):
        tone = rng.uniform(0.62, 0.86)
        c.vgrad(x0, x1, y0, y1, np.array([0.66, 0.70, 0.74]) * tone, np.array([0.86, 0.90, 0.94]) * tone)
        c.rect(x0, x1, y0, y0 + 0.11, (0.46, 0.49, 0.52), 0.75)              # spandrel glass over the slab edge
        if rng.random() < 0.25:
            c.rect(x0, x1, y1 - rng.uniform(0.08, 0.2), y1, (0.80, 0.80, 0.78), 0.55)   # a blind
        c.rect(x0, x0 + 0.008, y0, y1, (0.30, 0.31, 0.33))
        c.rect(x0, x1, y0, y0 + 0.006, (0.30, 0.31, 0.33))
    c.grain(rng, 0.04)
    return c.done(), dict(bays=4, floors=2, rough=0.22, metal=0.12, mean_glass=0.9)


def t_ribbon():
    """Ribbon windows between solid spandrel bands (1980s-90s offices)."""
    rng = _rng("ribbon")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        h = y1 - y0
        window(c, rng, x0 + 0.004, x1 - 0.004, y0 + 0.36 * h, y0 + 0.86 * h, splits=3, sill=False, blind=0.3)
        c.shade(x0, x1, y0 + 0.33 * h, y0 + 0.36 * h, 0.86)
        c.shade(x0, x0 + 0.004, y0, y1, 0.90)
    c.grain(rng, 0.05)
    return c.done(), dict(bays=2, floors=2, rough=0.6, mean_glass=0.45)


def t_punched():
    """Windows punched into a stone or panel grid, one per bay."""
    rng = _rng("punched")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.22 * w, x0 + 0.86 * w, y0 + 0.28 * h, y0 + 0.82 * h, splits=2)
        c.shade(x0, x0 + 0.004, y0, y1, 0.84)                                 # panel joints
        c.shade(x0, x1, y0, y0 + 0.004, 0.84)
        c.shade(x0, x1, y0 + 0.5 * h, y0 + 0.5 * h + 0.003, 0.92)
    c.grain(rng, 0.06)
    return c.done(), dict(bays=2, floors=2, rough=0.8, mean_glass=0.3)


def t_apt_old():
    """1980s corridor-type apartment: a continuous balcony parapet and a band of sliding windows per storey."""
    rng = _rng("apt_old")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.06 * w, x0 + 0.97 * w, y0 + 0.40 * h, y0 + 0.90 * h, splits=4, sill=False, blind=0.5)
        c.shade(x0, x1, y0 + 0.02 * h, y0 + 0.38 * h, 0.93)                   # balcony parapet
        c.shade(x0, x1, y0 + 0.36 * h, y0 + 0.40 * h, 0.72)                   # handrail shadow
        c.shade(x0, x1, y0, y0 + 0.02 * h, 0.70)                              # slab edge
        c.shade(x0, x0 + 0.05 * w, y0, y1, 0.90)                              # party wall pier
    c.grain(rng, 0.07)
    return c.done(), dict(bays=2, floors=2, rough=0.85, mean_glass=0.42)


def t_apt_mid():
    """1990s slab apartment: a wide living-room window with a balcony rail and a smaller room window per bay."""
    rng = _rng("apt_mid")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.10 * w, x0 + 0.62 * w, y0 + 0.30 * h, y0 + 0.90 * h, splits=3, blind=0.45)
        window(c, rng, x0 + 0.70 * w, x0 + 0.93 * w, y0 + 0.42 * h, y0 + 0.86 * h, splits=1, blind=0.4)
        c.shade(x0 + 0.08 * w, x0 + 0.64 * w, y0 + 0.06 * h, y0 + 0.30 * h, 0.90)
        c.shade(x0, x1, y0, y0 + 0.025 * h, 0.78)
        c.shade(x0, x0 + 0.03 * w, y0, y1, 0.92)
    c.grain(rng, 0.06)
    return c.done(), dict(bays=2, floors=2, rough=0.85, mean_glass=0.38)


def t_apt_new():
    """2005+ apartment: enclosed balconies, floor-to-ceiling dark glazing in thin frames between slab edges."""
    rng = _rng("apt_new")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.07 * w, x0 + 0.66 * w, y0 + 0.14 * h, y0 + 0.93 * h, splits=3, sill=False, blind=0.3,
               frame=0.006, frame_colour=(0.30, 0.31, 0.33))
        window(c, rng, x0 + 0.72 * w, x0 + 0.95 * w, y0 + 0.30 * h, y0 + 0.90 * h, splits=1, sill=False, blind=0.3,
               frame=0.006, frame_colour=(0.30, 0.31, 0.33))
        c.shade(x0, x1, y0, y0 + 0.03 * h, 0.80)
        c.shade(x0, x0 + 0.05 * w, y0, y1, 0.86)                              # dark vertical accent pier
    c.grain(rng, 0.04)
    return c.done(), dict(bays=2, floors=2, rough=0.7, mean_glass=0.5)


def _bricks(c, rng, rows=40, cols=16):
    tone = 0.84 + 0.16 * rng.random((rows, cols + 1))
    yy, xx = np.mgrid[0:N, 0:N]
    r = yy * rows // N
    off = (r % 2) * (N // cols // 2)
    col = ((xx + off) * cols // N) % (cols + 1)
    c.a *= tone[r, col][..., None]
    mortar = ((yy * rows % N) < rows * 0.9) | (((xx + off) * cols % N) < cols * 0.9)
    c.a[mortar] *= 1.18
    c.a = np.clip(c.a, 0, 1.0)


def t_brick():
    """Brick wall with one small window per bay under a concrete lintel (1980s-90s multi-household houses)."""
    rng = _rng("brick")
    c = Canvas((0.80, 0.80, 0.80))
    _bricks(c, rng)
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        a, b = (0.24, 0.74) if rng.random() < 0.6 else (0.34, 0.66)
        c.rect(x0 + (a - 0.03) * w, x0 + (b + 0.03) * w, y0 + 0.80 * h, y0 + 0.85 * h, (1.0, 1.0, 1.0))   # lintel
        window(c, rng, x0 + a * w, x0 + b * w, y0 + 0.36 * h, y0 + 0.80 * h, splits=2, blind=0.5)
        c.rect(x0, x1, y0, y0 + 0.03 * h, (1.0, 1.0, 1.0), 0.6)               # concrete floor band
    c.grain(rng, 0.05)
    return c.done(), dict(bays=2, floors=2, rough=0.9, mean_glass=0.2)


def t_villa():
    """Stone or stucco multi-household house (2000s): a living-room window and a small bathroom window per bay."""
    rng = _rng("villa")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.14 * w, x0 + 0.60 * w, y0 + 0.32 * h, y0 + 0.84 * h, splits=2, blind=0.5)
        window(c, rng, x0 + 0.72 * w, x0 + 0.88 * w, y0 + 0.56 * h, y0 + 0.82 * h, splits=1, blind=0.2)
        for k in range(1, 4):
            c.shade(x0, x1, y0 + k * h / 4, y0 + k * h / 4 + 0.003, 0.90)     # stone courses
        c.shade(x0, x0 + 0.004, y0, y1, 0.90)
        c.shade(x0, x1, y0, y0 + 0.012, 0.82)
    c.grain(rng, 0.07)
    return c.done(), dict(bays=2, floors=2, rough=0.85, mean_glass=0.22)


def t_house():
    """Stucco house wall with one window per bay."""
    rng = _rng("house")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        if rng.random() < 0.8:
            window(c, rng, x0 + 0.26 * w, x0 + 0.70 * w, y0 + 0.36 * h, y0 + 0.80 * h, splits=2, blind=0.5)
    c.grain(rng, 0.10, 2.6)
    return c.done(), dict(bays=2, floors=2, rough=0.9, mean_glass=0.14)


def t_shop():
    """Upper storeys of a neighbourhood commercial building: large windows in a tiled wall, some covered by
    window films or posters (flat colour blocks, no text)."""
    rng = _rng("shop")
    c = Canvas()
    films = [(0.82, 0.30, 0.24), (0.20, 0.38, 0.66), (0.92, 0.80, 0.30), (0.25, 0.55, 0.40), (0.92, 0.92, 0.90), (0.15, 0.15, 0.17)]
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.10 * w, x0 + 0.94 * w, y0 + 0.24 * h, y0 + 0.88 * h, splits=3, blind=0.25, lit=0.05)
        if rng.random() < 0.5:
            k = int(rng.integers(3))
            a = x0 + (0.10 + k * 0.28) * w
            c.rect(a + 0.012, a + 0.27 * w, y0 + 0.30 * h, y0 + rng.uniform(0.5, 0.86) * h, films[int(rng.integers(len(films)))], 0.8)
        c.shade(x0, x0 + 0.004, y0, y1, 0.86)
        c.shade(x0, x1, y0, y0 + 0.02 * h, 0.80)
    c.grain(rng, 0.06)
    return c.done(), dict(bays=2, floors=2, rough=0.8, mean_glass=0.5)


def t_panel():
    """Windowless metal or concrete panels (big-box retail, sheds, halls)."""
    rng = _rng("panel")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(4, 4):
        c.shade(x0, x1, y0, y1, rng.uniform(0.94, 1.0))
        c.shade(x0, x0 + 0.004, y0, y1, 0.82)
        c.shade(x0, x1, y0, y0 + 0.004, 0.82)
    c.grain(rng, 0.05)
    return c.done(), dict(bays=2, floors=2, rough=0.7, mean_glass=0.0)


def t_school():
    """Classroom block: three windows per bay between slender piers."""
    rng = _rng("school")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.08 * w, x0 + 0.96 * w, y0 + 0.34 * h, y0 + 0.88 * h, splits=4, blind=0.25)
        c.shade(x0, x0 + 0.06 * w, y0, y1, 0.88)
        c.shade(x0, x1, y0, y0 + 0.02 * h, 0.82)
    c.grain(rng, 0.06)
    return c.done(), dict(bays=2, floors=2, rough=0.85, mean_glass=0.42)


def t_parking():
    """Open parking deck: dark openings between solid spandrel walls."""
    rng = _rng("parking")
    c = Canvas()
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        c.vgrad(x0 + 0.06 * w, x1, y0 + 0.42 * h, y0 + 0.92 * h, (0.07, 0.07, 0.08), (0.16, 0.16, 0.17))
        c.shade(x0, x0 + 0.06 * w, y0, y1, 0.86)
    c.grain(rng, 0.06)
    return c.done(), dict(bays=2, floors=2, rough=0.9, mean_glass=0.4)


def t_greenhouse():
    rng = _rng("greenhouse")
    c = Canvas((0.90, 0.92, 0.92))
    for k in range(8):
        c.shade(k / 8, k / 8 + 0.006, 0, 1, 0.72)
    c.grain(rng, 0.08)
    return c.done(), dict(bays=2, floors=1, rough=0.4, mean_glass=0.0)


def t_blank():
    """Plain painted wall with faint pour joints (apartment gable ends, party walls)."""
    rng = _rng("blank")
    c = Canvas()
    for k in range(4):
        c.shade(0, 1, k / 4, k / 4 + 0.004, 0.90)
    c.grain(rng, 0.07, 2.6)
    return c.done(), dict(bays=2, floors=2, rough=0.9, mean_glass=0.0)


# ---------------------------------------------------------------------------------------------- ground floors
def t_storefront():
    """Shop fronts: two bays by one storey. Dark plinth, full-height glazing with a door, a blank fascia at the
    top where the sign band (separate geometry, flat colours) sits."""
    rng = _rng("storefront")
    c = Canvas((0.82, 0.82, 0.82))
    for i in range(2):
        x0, x1 = i / 2, (i + 1) / 2
        w = x1 - x0
        c.rect(x0, x1, 0.0, 0.06, (0.30, 0.30, 0.31))
        window(c, rng, x0 + 0.05 * w, x0 + 0.62 * w, 0.06, 0.74, splits=2, sill=False, lit=0.22, blind=0.0,
               frame=0.008, frame_colour=(0.20, 0.20, 0.22))
        window(c, rng, x0 + 0.66 * w, x0 + 0.95 * w, 0.02, 0.74, splits=1, sill=False, lit=0.15, blind=0.0,
               frame=0.012, frame_colour=(0.20, 0.20, 0.22))
        c.rect(x0 + 0.92 * w, x0 + 0.935 * w, 0.30, 0.42, (0.75, 0.75, 0.75))   # door handle
        c.shade(x0, x0 + 0.05 * w, 0, 1, 0.9)
    c.shade(0, 1, 0.76, 0.78, 0.7)
    c.grain(rng, 0.04)
    return c.done(), dict(bays=2, floors=1, rough=0.5, mean_glass=0.6)


def t_lobby():
    """Office or hotel lobby: tall glazing between stone columns, a door bay."""
    rng = _rng("lobby")
    c = Canvas((0.86, 0.85, 0.83))
    for i in range(2):
        x0, x1 = i / 2, (i + 1) / 2
        w = x1 - x0
        window(c, rng, x0 + 0.12 * w, x1, 0.04, 0.90, splits=3, sill=False, lit=0.18, blind=0.0,
               frame=0.007, frame_colour=(0.22, 0.22, 0.24))
        c.shade(x0 + 0.12 * w, x1, 0.60, 0.61, 0.6)
    c.rect(0.0, 1.0, 0.0, 0.04, (0.35, 0.35, 0.36))
    c.grain(rng, 0.05)
    return c.done(), dict(bays=2, floors=1, rough=0.45, mean_glass=0.7)


def t_pilotis():
    """Open ground floor on columns (pilotis parking under multi-household houses)."""
    rng = _rng("pilotis")
    c = Canvas((0.10, 0.10, 0.11))
    c.vgrad(0, 1, 0, 0.84, (0.16, 0.16, 0.17), (0.05, 0.05, 0.06))
    for i in range(2):
        x0 = i / 2
        c.rect(x0, x0 + 0.07, 0.0, 0.84, (0.84, 0.84, 0.84))
        c.shade(x0 + 0.05, x0 + 0.07, 0.0, 0.84, 0.8)
    c.rect(0, 1, 0.84, 1.0, (0.92, 0.92, 0.92))
    c.rect(0.60, 0.93, 0.0, 0.70, (0.36, 0.33, 0.30))                           # entrance door at the back
    c.rect(0.60, 0.93, 0.0, 0.70, (0.25, 0.30, 0.35), 0.5)
    c.grain(rng, 0.05)
    return c.done(), dict(bays=2, floors=1, rough=0.85, mean_glass=0.5)


def _base(name, stone):
    rng = _rng(name)
    c = Canvas((0.78, 0.76, 0.73) if stone else (0.90, 0.90, 0.90))
    if stone:
        for k in range(1, 5):
            c.shade(0, 1, k / 5, k / 5 + 0.006, 0.80)
        for k in range(4):
            c.shade(k / 4, k / 4 + 0.004, 0, 1, 0.84)
    for i in range(2):
        x0 = i / 2
        window(c, rng, x0 + 0.12, x0 + 0.34, 0.38, 0.86, splits=2, blind=0.6)
    c.rect(0, 1, 0.0, 0.08, (0.55, 0.55, 0.55), 0.6)
    c.grain(rng, 0.06)
    return c.done(), dict(bays=2, floors=1, rough=0.85, mean_glass=0.2)


def t_apt_base():
    return _base("apt_base", False)


def t_apt_base_stone():
    return _base("apt_base_stone", True)


def t_villa_base():
    """Ground floor of a walk-up: entrance door, a garage shutter, a small window."""
    rng = _rng("villa_base")
    c = Canvas((0.86, 0.86, 0.86))
    c.rect(0.08, 0.22, 0.0, 0.72, (0.30, 0.26, 0.22))
    c.rect(0.10, 0.20, 0.36, 0.66, (0.22, 0.28, 0.33))
    for k in range(9):
        c.rect(0.30, 0.48, 0.02 + k * 0.075, 0.02 + k * 0.075 + 0.06, (0.62, 0.63, 0.64))
    window(c, rng, 0.62, 0.86, 0.44, 0.82, splits=2, blind=0.6)
    c.rect(0, 1, 0, 0.05, (0.5, 0.5, 0.5), 0.6)
    c.grain(rng, 0.07)
    return c.done(), dict(bays=2, floors=1, rough=0.9, mean_glass=0.15)


# ---------------------------------------------------------------------------------------------------- roofs
def t_roof():
    """Flat roof membrane: 4 m of roof per repeat, mottled, with a faint grid of joints."""
    rng = _rng("roof")
    c = Canvas((0.92, 0.92, 0.92))
    for k in range(2):
        c.shade(k / 2, k / 2 + 0.006, 0, 1, 0.88)
        c.shade(0, 1, k / 2, k / 2 + 0.006, 0.88)
    c.grain(rng, 0.16, 2.4)
    return c.done(), dict(size_m=4.0, rough=0.95)


def t_roof_tile():
    """Pitched roof tiles: 2 m per repeat, courses running across v."""
    rng = _rng("roof_tile")
    c = Canvas((0.90, 0.90, 0.90))
    rows = 8
    for k in range(rows):
        c.vgrad(0, 1, k / rows, (k + 1) / rows, (0.70, 0.70, 0.70), (1.0, 1.0, 1.0))
    for k in range(12):
        c.shade(k / 12, k / 12 + 0.006, 0, 1, 0.84)
    c.grain(rng, 0.10)
    return c.done(), dict(size_m=2.0, rough=0.8)


TEXTURES = {
    "curtain": t_curtain, "ribbon": t_ribbon, "punched": t_punched, "apt_old": t_apt_old, "apt_mid": t_apt_mid,
    "apt_new": t_apt_new, "brick": t_brick, "villa": t_villa, "house": t_house, "shop": t_shop, "panel": t_panel,
    "school": t_school, "parking": t_parking, "greenhouse": t_greenhouse, "blank": t_blank,
    "storefront": t_storefront, "lobby": t_lobby, "pilotis": t_pilotis, "apt_base": t_apt_base,
    "apt_base_stone": t_apt_base_stone, "villa_base": t_villa_base, "roof": t_roof, "roof_tile": t_roof_tile,
}


def write_all(out_dir, quality=88):
    """Write <name>.jpg for every texture. Returns {name: info} (bays, floors or size_m, roughness, metalness,
    mean: the average colour, used to shade the untextured far LOD)."""
    import rasterio
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn in TEXTURES.items():
            img, meta = fn()
            data = np.clip(np.round(np.transpose(img, (2, 0, 1)) * 255), 0, 255).astype(np.uint8)
            with rasterio.open(out_dir / f"{name}.jpg", "w", driver="JPEG", width=N, height=N, count=3,
                               dtype="uint8", QUALITY=quality) as dst:
                dst.write(data)
            meta["mean"] = [round(float(v), 4) for v in (img ** 2.2).mean(axis=(0, 1))]   # linear
            info[name] = meta
    return info
