"""Instanced prototypes: tomb stone sculptures and lanterns, trees.

Each prototype is modelled once (Blender frame, origin on the ground at its centre, FACING +y) and placed many
times by instance records [kind, x, y, z, heading, scale]. heading = facing direction, radians from east towards
north; the rotation applied is heading - pi/2 about the vertical axis.

The stone figures are generic forms of each sculpture type (문인석, 무인석, 석마, 석양, 석호, 망주석, 장명등, 혼유석,
묘표석) with typical proportions; they are not portraits of a particular tomb's carvings.
"""
import numpy as np

from .mesh import Builder

KINDS = ["munin", "muin", "seokma", "seokyang", "seokho", "mangju", "jangmyeong", "honyu", "myopyo", "pine", "broad"]


def taper(B, mat, z0, z1, w0, d0, w1, d1, y=0.0, lods=(0,)):
    """Box tapering from w0 x d0 at z0 to w1 x d1 at z1, centred on (0, y)."""
    bot = np.array([[-w0 / 2, y - d0 / 2], [w0 / 2, y - d0 / 2], [w0 / 2, y + d0 / 2], [-w0 / 2, y + d0 / 2]])
    top = np.array([[-w1 / 2, y - d1 / 2], [w1 / 2, y - d1 / 2], [w1 / 2, y + d1 / 2], [-w1 / 2, y + d1 / 2]])
    v = np.vstack([np.column_stack([bot, np.full(4, z0)]), np.column_stack([top, np.full(4, z1)])])
    t = []
    for i in range(4):
        j = (i + 1) % 4
        t += [[i, j, j + 4], [i, j + 4, i + 4]]
    t += [[4, 5, 6], [4, 6, 7]]
    B.add(mat, v, t, lods=lods)


def ellipsoid(B, mat, c, r, segs=8, rings=5, lods=(0,), flat=False):
    v, uv, t = [], [], []
    for i in range(rings + 1):
        a = -np.pi / 2 + np.pi * i / rings
        for k in range(segs + 1):
            b = 2 * np.pi * k / segs
            v.append([c[0] + r[0] * np.cos(a) * np.cos(b), c[1] + r[1] * np.cos(a) * np.sin(b), c[2] + r[2] * np.sin(a)])
            uv.append([k / segs * 2 * np.pi * r[0], -i / rings * np.pi * r[2]])
    n = segs + 1
    for i in range(rings):
        for k in range(segs):
            a0 = i * n + k
            t += [[a0, a0 + 1, a0 + 1 + n], [a0, a0 + 1 + n, a0 + n]]
    B.add(mat, v, t, uv, flat=flat, lods=lods)


def octagon_shaft(B, mat, z0, z1, r, lods=(0,)):
    a = np.arange(8) * np.pi / 4 + np.pi / 8
    B.prism(mat, np.column_stack([np.cos(a) * r, np.sin(a) * r]), z0, z1, lods=lods)


def build(kind, lod):
    B = Builder(feature=kind, lods=(lod,))
    L = (lod,)
    S = "tomb_stone"
    if lod == 1 and kind not in ("pine", "broad"):
        size = {"munin": (0.7, 0.55, 2.6), "muin": (0.8, 0.6, 2.7), "seokma": (0.6, 1.5, 1.3), "seokyang": (0.5, 1.1, 1.0),
                "seokho": (0.6, 1.0, 1.1), "mangju": (0.5, 0.5, 2.9), "jangmyeong": (0.9, 0.9, 2.6), "honyu": (1.8, 2.7, 0.9),
                "myopyo": (0.8, 0.5, 2.0)}[kind]
        taper(B, S, 0, size[2], size[0], size[1], size[0] * 0.75, size[1] * 0.75, lods=L)
        return B
    if kind in ("munin", "muin"):
        wide = 1.15 if kind == "muin" else 1.0
        B.box(S, (0, 0, -0.3), (0.95, 0.75, 0.55), lods=L)                       # plinth
        taper(B, S, 0.25, 1.55, 0.78 * wide, 0.58, 0.62 * wide, 0.46, lods=L)      # lower robe / armour
        taper(B, S, 1.55, 2.05, 0.66 * wide, 0.48, 0.74 * wide, 0.44, lods=L)      # chest, shoulders
        B.cylinder(S, 0, 0.0, 2.05, 2.38, 0.19, 0.18, segs=8, lods=L)               # head
        if kind == "munin":
            B.box(S, (0, 0, 2.36), (0.42, 0.38, 0.26), lods=L)                      # 복두 hat
            B.box(S, (0, -0.02, 2.47), (0.62, 0.14, 0.08), lods=L)                  # hat wings
            B.box(S, (0, 0.27, 1.45), (0.12, 0.07, 0.55), lods=L)                   # 홀 tablet held at the chest
        else:
            B.cylinder(S, 0, 0, 2.34, 2.62, 0.24, 0.05, segs=8, lods=L)            # helmet
            B.box(S, (0, 0.3, 0.6), (0.12, 0.08, 1.2), lods=L)                      # sword held upright
        B.box(S, (-0.4 * wide, 0.1, 1.35), (0.16, 0.36, 0.55), lods=L)             # sleeves
        B.box(S, (0.4 * wide, 0.1, 1.35), (0.16, 0.36, 0.55), lods=L)
    elif kind == "seokma":
        B.box(S, (0, 0, -0.3), (0.7, 1.75, 0.45), lods=L)
        taper(B, S, 0.15, 0.75, 0.42, 1.35, 0.46, 1.45, lods=L)                    # legs (carved as one block)
        taper(B, S, 0.75, 1.2, 0.55, 1.5, 0.5, 1.4, lods=L)                        # body
        taper(B, S, 1.0, 1.55, 0.32, 0.4, 0.26, 0.32, y=0.68, lods=L)              # neck
        B.box(S, (0, 0.86, 1.36), (0.26, 0.55, 0.28), lods=L)                      # head
    elif kind == "seokyang":
        B.box(S, (0, 0, -0.3), (0.62, 1.25, 0.42), lods=L)
        taper(B, S, 0.12, 0.5, 0.42, 1.0, 0.46, 1.05, lods=L)
        taper(B, S, 0.5, 0.88, 0.52, 1.1, 0.46, 1.0, lods=L)
        B.box(S, (0, 0.55, 0.72), (0.32, 0.36, 0.36), lods=L)
        B.box(S, (0, 0.62, 1.02), (0.4, 0.12, 0.1), lods=L)                        # horns
    elif kind == "seokho":
        B.box(S, (0, 0, -0.3), (0.7, 1.15, 0.42), lods=L)
        taper(B, S, 0.12, 0.95, 0.58, 1.0, 0.5, 0.55, y=0.05, lods=L)              # seated body, chest high in front
        B.box(S, (0, 0.38, 0.9), (0.46, 0.42, 0.4), lods=L)                        # head
        B.box(S, (0, -0.5, 0.15), (0.16, 0.25, 0.12), lods=L)                      # tail
    elif kind == "mangju":
        B.box(S, (0, 0, -0.3), (0.75, 0.75, 0.8), lods=L)
        octagon_shaft(B, S, 0.5, 2.55, 0.21, lods=L)
        ellipsoid(B, S, (0, 0, 2.78), (0.26, 0.26, 0.3), segs=8, rings=4, lods=L)
    elif kind == "jangmyeong":
        B.box(S, (0, 0, -0.3), (1.0, 1.0, 0.65), lods=L)
        octagon_shaft(B, S, 0.35, 1.05, 0.27, lods=L)
        B.box(S, (0, 0, 1.05), (0.82, 0.82, 0.12), lods=L)
        B.box(S, (0, 0, 1.17), (0.66, 0.66, 0.62), lods=L)                         # light chamber
        B.box("iron", (0, 0.335, 1.32), (0.26, 0.02, 0.32), lods=L)                # window (화창)
        B.box("iron", (0, -0.335, 1.32), (0.26, 0.02, 0.32), lods=L)
        taper(B, S, 1.79, 2.22, 1.15, 1.15, 0.2, 0.2, lods=L)                       # roof stone
        B.cylinder(S, 0, 0, 2.22, 2.58, 0.13, 0.08, segs=8, lods=L)                # finial
    elif kind == "honyu":
        for sx in (-0.85, 0.85):
            for sy in (-0.55, 0.55):
                B.cylinder(S, sx, sy, -0.2, 0.45, 0.24, 0.24, segs=10, lods=L)    # drum supports (고석)
        B.box(S, (0, 0, 0.45), (2.7, 1.8, 0.45), lods=L)
    elif kind == "myopyo":
        B.box(S, (0, 0, -0.3), (1.05, 0.65, 0.7), lods=L)
        B.box(S, (0, 0, 0.4), (0.72, 0.26, 1.35), lods=L)
        taper(B, S, 1.75, 2.05, 0.95, 0.42, 0.55, 0.3, lods=L)
    elif kind in ("pine", "broad"):
        H = 12.0
        segs = 6 if lod == 0 else 4
        if kind == "pine":
            B.cylinder("bark", 0, 0, -0.5, 0.72 * H, 0.2, 0.12, segs=segs, lods=L, cap=False)
            clumps = [((0.4, 0.2, 0.62 * H), (2.6, 2.3, 0.9)), ((-0.5, -0.3, 0.75 * H), (2.3, 2.1, 0.85)),
                      ((0.1, 0.1, 0.88 * H), (1.9, 1.8, 0.8))] if lod == 0 else [((0, 0, 0.75 * H), (2.6, 2.4, 1.8))]
            for c, r in clumps:
                ellipsoid(B, "foliage_pine", c, r, segs=7 if lod == 0 else 5, rings=4 if lod == 0 else 3, lods=L)
        else:
            B.cylinder("bark", 0, 0, -0.5, 0.5 * H, 0.22, 0.15, segs=segs, lods=L, cap=False)
            clumps = [((0, 0, 0.66 * H), (3.3, 3.1, 2.8)), ((0.8, 0.4, 0.84 * H), (2.2, 2.1, 1.8))] if lod == 0 \
                else [((0, 0, 0.7 * H), (3.3, 3.2, 3.2))]
            for c, r in clumps:
                ellipsoid(B, "foliage_broad", c, r, segs=8 if lod == 0 else 5, rings=5 if lod == 0 else 3, lods=L)
    return B
