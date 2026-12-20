"""Prehistoric and ancient sites: stepped stone tombs (기단식 돌무지무덤), earth mounds, pit houses (움집).

Only forms the official description states are built (석촌동 3호분: 기단식 돌무지무덤; 암사동: round or rounded-square
pits 5-6 m long, 70-100 cm deep). Tier count and height of the stepped tombs and the roof shape of the
reconstructed pit houses are estimates, recorded as such.
"""
import numpy as np

from . import terrain
from .tombs import mound


def stepped_tomb(B, poly, tiers=3, lods_all=(0, 1, 2)):
    rect = poly.minimum_rotated_rectangle
    c = np.asarray(rect.exterior.coords)[:4]
    side = float(np.mean(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)))
    height = float(np.clip(0.09 * side, 1.5, 4.5))
    g = terrain.ground_stats(poly)
    cen = c.mean(axis=0)
    for lod in lods_all:
        z = g[0] - 0.6
        for k in range(tiers):
            s = 1.0 - 0.22 * k
            ring = cen + (c - cen) * s
            zt = g[2] + height * (k + 1) / tiers
            B.prism("ashlar", ring, z, zt, lods=(lod,), top=True, top_material="flagstone")
            z = zt - 0.05
    return dict(form="stepped stone tomb", side_m=round(side, 1), tiers=tiers, height_m=round(height, 2), estimated=True,
                note="단수(3)와 높이(한 변의 9%)는 추정값")


def earth_mound(B, c, r, lods_all=(0, 1, 2)):
    z0 = float(terrain.ground(c[0], c[1]))
    mound(B, np.asarray(c, float), r, 0.45 * r, z0, False, lods_all)
    return dict(form="earth mound", radius_m=round(r, 2), height_m=round(0.45 * r, 2), estimated=True)


def pit_house(B, poly, lods_all=(0, 1, 2)):
    """Reconstructed pit house: conical thatched roof springing from a low earth ring around a round pit."""
    c = np.array(poly.centroid.coords[0])
    r = float(np.sqrt(poly.area / np.pi))
    z0 = float(terrain.ground(c[0], c[1]))
    apex = 0.75 * 2 * r + 0.8
    for lod in lods_all:
        segs = (20, 10, 6)[lod]
        a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
        ring = c + np.column_stack([np.cos(a), np.sin(a)]) * (r + 0.4)
        v = np.vstack([np.column_stack([ring, np.full(segs, z0 - 0.2)]), [[c[0], c[1], z0 + apex]]])
        t = [[k, (k + 1) % segs, segs] for k in range(segs)]
        uv = np.vstack([np.column_stack([a * (r + 0.4), np.zeros(segs)]), [[0, -apex]]])
        B.add("thatch", v, t, uv, flat=False, lods=(lod,))
        if lod == 0:
            # entrance porch on the south side
            p = c + np.array([0, -(r + 0.6)])
            B.box("thatch", (p[0], p[1], z0 - 0.2), (1.3, 1.2, 1.5), 0.0, lods=(0,))
    return dict(form="pit house (reconstruction)", radius_m=round(r, 2), height_m=round(apex, 2), pit_depth_m="0.7-1.0 (공식 설명)",
                estimated=True, note="복원 움집의 지붕 모양·높이는 추정")
