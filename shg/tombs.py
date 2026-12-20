"""Royal tombs (왕릉·원·묘): mound, screen stones, railing, back wall, stone sculptures, approach and red gate.

Inputs per mound come from config/heritage.json 'tombs' (which elements the official description names, and
which follow the standard set of 국조오례의 that the description refers to). The mound position and size come from
the OSM tomb polygon: for royal tombs with a railing (난간석) the polygon is the railing circle (9-13 m), otherwise
the mound itself (5-7 m), as measured on all Seoul tomb polygons.

Layout (positions of the sculptures around and in front of the mound, the approach length) follows the usual
Joseon arrangement and is approximate; every placed element records whether the official text confirms it.
"""
import numpy as np
import shapely

from .config import H
from . import terrain
from .walls import garden_wall, resample

SETS = H["tomb_sets"]
GOKJANG = {"height_m": 1.8, "thickness_m": 0.6, "stone_ratio": 0.3, "coping_h": 0.4, "note": "곡장 대표값(추정)"}


def heading_to(a, b):
    return float(np.arctan2(b[1] - a[1], b[0] - a[0]))


def unit(h):
    return np.array([np.cos(h), np.sin(h)])


def mound(B, c, r_m, h_m, z0, screen, lods_all=(0, 1, 2)):
    """Grass mound (봉분) on an optional 12-sided screen-stone base (병풍석)."""
    for lod in lods_all:
        L = (lod,)
        segs = (24, 12, 8)[lod]
        rings = (6, 3, 2)[lod]
        base = z0
        if screen:
            a = np.arange(12) * np.pi / 6
            ring = c + np.column_stack([np.cos(a), np.sin(a)]) * (r_m + 0.08)
            B.prism("tomb_stone", ring, z0 - 0.6, z0 + 0.95, lods=L)
            base = z0 + 0.95
        v, uv, t = [], [], []
        for i in range(rings + 1):
            ang = np.pi / 2 * i / rings
            rr = r_m * np.cos(ang)
            zz = base + h_m * np.sin(ang) - (0.3 if i == 0 and not screen else 0.0)
            for k in range(segs + 1):
                b = 2 * np.pi * k / segs
                v.append([c[0] + rr * np.cos(b), c[1] + rr * np.sin(b), zz])
                uv.append([k / segs * 2 * np.pi * r_m, -i / rings * r_m * 1.6])
        n = segs + 1
        for i in range(rings):
            for k in range(segs):
                a0 = i * n + k
                t += [[a0, a0 + 1, a0 + 1 + n], [a0, a0 + 1 + n, a0 + n]]
        B.add("grass", v, t, uv, flat=False, lods=L)


def railing(B, c, R, z0, lods_all=(0, 1)):
    """12-bay stone railing (12칸 난간석): posts and two rails on a circle."""
    for lod in lods_all:
        L = (lod,)
        a = np.arange(12) * np.pi / 6
        posts = c + np.column_stack([np.cos(a), np.sin(a)]) * R
        g = terrain.ground(posts[:, 0], posts[:, 1])
        g = np.where(np.isnan(g), z0, g)
        if lod == 0:
            for p, z, ang in zip(posts, g, a):
                B.box("tomb_stone", (p[0], p[1], z - 0.3), (0.26, 0.26, 1.25), ang, lods=L)
        circ = np.vstack([c + np.column_stack([np.cos(b), np.sin(b)]) * R for b in np.linspace(0, 2 * np.pi, 49)])
        zz = terrain.ground(circ[:, 0], circ[:, 1])
        zz = np.where(np.isnan(zz), z0, zz)
        for hh in ((0.78,) if lod else (0.45, 0.82)):
            B.sweep("tomb_stone", np.column_stack([circ, zz + hh]), [(-0.07, 0), (-0.07, 0.11), (0.07, 0.11), (0.07, 0)], lods=L)


def hongsalmun(B, c, heading, lods_all=(0, 1, 2)):
    """Red arrow gate (홍살문) across the approach: two posts, two beams, vertical arrows. Size estimated."""
    ax = unit(heading + np.pi / 2)
    z = float(terrain.ground(c[0], c[1]))
    w, hgt = 6.4, 7.6
    for lod in lods_all:
        L = (lod,)
        for s in (-1, 1):
            p = c + ax * s * w / 2
            B.cylinder("red_paint", p[0], p[1], z - 0.5, z + hgt, 0.2, 0.18, segs=(10, 6, 4)[lod], lods=L)
        if lod == 2:
            continue
        for zz in (z + 5.6, z + 6.6):
            B.box("red_paint", (c[0], c[1], zz), (w + 0.6, 0.22, 0.24), heading + np.pi / 2, lods=L)
        if lod == 0:
            for k in range(13):
                p = c + ax * (-w / 2 + 0.25 + (w - 0.5) * k / 12)
                B.box("red_paint", (p[0], p[1], z + 5.6), (0.07, 0.07, 2.6), heading, lods=L)


def approach(B, a, b, lods_all=(0, 1)):
    """Stone approach (참도) from a to b: raised centre path (신도) with the lower side path (어도), draped on the ground."""
    line = shapely.LineString([a, b])
    for lod in lods_all:
        pts = resample(line, 2.0 if lod == 0 else 6.0)
        d = unit(heading_to(a, b) + np.pi / 2)
        secs = []
        for p in pts:
            prof = [(-1.7, 0.0), (-1.7, 0.18), (-0.15, 0.18), (-0.15, 0.32), (0.85, 0.32), (0.85, 0.18), (1.7, 0.18), (1.7, 0.0)]
            g = float(terrain.ground(p[0], p[1]))
            secs.append([[p[0] - d[0] * s, p[1] - d[1] * s, g + h - 0.05] for s, h in prof])
        from .walls import loft
        loft(B, np.array(secs), ["granite"] * 7, (lod,))


def build_site(B, site_id, mounds, shrines, facts):
    """All mounds of one tomb site. mounds: [dict(name, xy, radius, cfg)]. shrines: 정자각 centres (each mound group
    faces its nearest one within 400 m).
    Returns (instances, metadata)."""
    inst, meta = [], []
    # groups of mounds that share one front: mounds closer than 22 m (쌍릉)
    groups = []
    for m in mounds:
        for g in groups:
            if min(np.linalg.norm(m["xy"] - o["xy"]) for o in g) < 22:
                g.append(m)
                break
        else:
            groups.append([m])
    confirmed = {k for k, v in facts.items() if v.get("present")}
    for g in groups:
        gc = np.mean([m["xy"] for m in g], axis=0)
        shrine_xy = min(shrines, key=lambda q: np.linalg.norm(q - gc)) if len(shrines) else None
        if shrine_xy is not None and np.linalg.norm(shrine_xy - gc) < 400:
            front = heading_to(gc, shrine_xy)
        else:                                     # no shrine found: face downhill
            gx = terrain.ground(gc[0] + 10, gc[1]) - terrain.ground(gc[0] - 10, gc[1])
            gy = terrain.ground(gc[0], gc[1] + 10) - terrain.ground(gc[0], gc[1] - 10)
            front = float(np.arctan2(-gy, -gx))
        fu, su = unit(front), unit(front + np.pi / 2)
        group_set = set()
        for m in g:
            cfg = m["cfg"]
            elems = set(SETS[cfg.get("set", "royal")])
            group_set |= elems
            c, R = m["xy"], m["radius"]
            nangan = cfg.get("nangan", False)
            screen = cfg.get("byeongpung", False)
            r_m = R - 2.0 if nangan and R > 4.2 else R
            h_m = 0.72 * r_m
            z0 = float(terrain.ground(c[0], c[1]))
            mound(B, c, r_m, h_m, z0, screen)
            if nangan:
                railing(B, c, R - 0.35, z0)
            placed = []
            if "gokjang" in elems:
                arc = [c + unit(front + np.pi + a) * (R + 3.2) for a in np.radians(np.linspace(-118, 118, 25))]
                H["walls"]["_gokjang"] = GOKJANG
                garden_wall(B, shapely.LineString(arc), "_gokjang")
                placed.append("gokjang")
            ring_r = R + 1.5
            ring = []
            if "seokho" in elems or "seokyang" in elems:
                angs = [70, 100, 130, 160] + ([85, 145] if "extra_pairs" in elems else [])
                kinds = ["seokho", "seokyang", "seokho", "seokyang"] + (["seokho", "seokyang"] if "extra_pairs" in elems else [])
                for a, k in zip(angs, kinds):
                    if k not in elems:
                        continue
                    for s in (-1, 1):
                        h = front + np.radians(a) * s
                        p = c + unit(h) * ring_r
                        ring.append((k, p, h))
                placed += sorted({r[0] for r in ring})
            if "honyu" in elems:
                p = c + fu * (r_m + 1.7)
                ring.append(("honyu", p, front))
                placed.append("honyu")
            if "myopyo" in elems:
                ring.append(("myopyo", c + fu * (r_m + 1.3), front))
                placed.append("myopyo")
            if "mangju" in elems:
                for s in (-1, 1):
                    h = front + np.radians(72) * s
                    ring.append(("mangju", c + unit(h) * (R + 0.6), front))
                placed.append("mangju")
            for k, p, h in ring:
                inst.append([k, float(p[0]), float(p[1]), float(terrain.ground(p[0], p[1])), float(h), 1.0])
            meta.append(dict(name=m["name"], radius_m=round(R, 2), mound_radius_m=round(r_m, 2), mound_height_m=round(h_m, 2),
                             byeongpung=screen, nangan=nangan, elements=placed,
                             confirmed_by_text=sorted(set(placed) & confirmed), verified=cfg.get("verified", False)))
        # shared front terraces (중계, 하계)
        front_r = max(m["radius"] for m in g) + 3.2 + max(np.dot(m["xy"] - gc, fu) for m in g)
        lat = max(3.6, 0.5 * max(np.linalg.norm(m["xy"] - gc) for m in g) + 3.0)
        rows = []
        if "jangmyeong" in group_set:
            rows.append(("jangmyeong", gc + fu * (front_r + 1.5), front))
        if "munin" in group_set:
            for s in (-1, 1):
                rows.append(("munin", gc + fu * (front_r + 2.5) + su * s * lat, front))
                if "seokma" in group_set:
                    rows.append(("seokma", gc + fu * (front_r + 2.5) + su * s * (lat + 1.6), front))
        if "muin" in group_set:
            for s in (-1, 1):
                rows.append(("muin", gc + fu * (front_r + 6.5) + su * s * lat, front))
                if "seokma" in group_set:
                    rows.append(("seokma", gc + fu * (front_r + 6.5) + su * s * (lat + 1.6), front))
        for k, p, h in rows:
            inst.append([k, float(p[0]), float(p[1]), float(terrain.ground(p[0], p[1])), float(h), 1.0])
        # approach and red gate, from the shrine outward along the axis (length estimated)
        if shrine_xy is not None and np.linalg.norm(shrine_xy - gc) < 400:
            start = shrine_xy + fu * 7.0
            end = shrine_xy + fu * 45.0
            approach(B, start, end)
            hongsalmun(B, end, front)
            meta.append(dict(approach=dict(length_m=38.0, estimated=True,
                                           note="정자각에서 홍살문까지 거리는 자료가 없어 38 m로 둔 추정값")))
    return inst, meta
