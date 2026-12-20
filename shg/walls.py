"""Walls on their OSM lines: fortress / city walls (성벽 with 여장), palace and garden walls (담장), earthworks (토성).

Every wall follows the master terrain: the cross-section is lofted along the line, its foot reaches below the
ground on both sides, its top is a fixed height above the ground at the centre line. Heights and widths come from
config/heritage.json 'walls' and are representative values (estimates), stated in each feature's metadata.
"""
import numpy as np
import shapely

from .config import H
from .mesh import path_laterals
from . import terrain

W = H["walls"]
STEP = {0: 3.0, 1: 8.0, 2: 20.0}


def resample(line, step):
    """Points every ~step metres along a LineString (keeps both ends)."""
    n = max(2, int(np.ceil(line.length / step)) + 1)
    return np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, n)])


def loft(B, sections, materials, lods, u_scale=1.0):
    """sections: (n, m, 3) cross-sections along a path, profile ordered right-bottom -> over the top -> left-bottom
    (outward normals). materials: one name per profile segment (m-1)."""
    n, m, _ = sections.shape
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(sections[:, 0, :2], axis=0), axis=1))]) * u_scale
    for k in range(m - 1):
        v = np.vstack([sections[:, k], sections[:, k + 1]])
        seg = np.linalg.norm(sections[:, k + 1] - sections[:, k], axis=1)
        uv = np.vstack([np.column_stack([dist, np.zeros(n)]), np.column_stack([dist, -seg])])
        i = np.arange(n - 1)
        t = np.vstack([np.column_stack([i, i + 1, i + 1 + n]), np.column_stack([i, i + 1 + n, i + n])])
        B.add(materials[k], v, t, uv, flat=True, lods=lods)


def _sections(pts, lat, profile_fn):
    rows = []
    for p, l in zip(pts, lat):
        rows.append([[p[0] + l[0] * a, p[1] + l[1] * a, z] for a, z in profile_fn(p, l)])
    return np.array(rows)


def outward_side(pts, lat, centre=None):
    """+1 if the outside of the wall is to the left of travel, -1 if to the right. With a centre (closed city wall)
    the outside is away from it; otherwise it is the downhill side."""
    if centre is not None:
        mid = pts[len(pts) // 2]
        l = lat[len(pts) // 2]
        return 1.0 if np.dot(mid[:2] - centre, l[:2]) > 0 else -1.0
    gl = terrain.ground(pts[:, 0] + lat[:, 0] * 8, pts[:, 1] + lat[:, 1] * 8)
    gr = terrain.ground(pts[:, 0] - lat[:, 0] * 8, pts[:, 1] - lat[:, 1] * 8)
    return 1.0 if np.nanmean(gl - gr) < 0 else -1.0


def fortress_wall(B, line, kind="city_wall", centre=None, lods_all=(0, 1, 2)):
    """Stone fortress wall with battered faces, walkway and a crenellated parapet (여장) on the outer edge."""
    c = W[kind]
    meta = dict(length_m=round(line.length, 1), height_m=c["height_m"], estimated=True, note=c["note"])
    for lod in lods_all:
        pts = resample(line, STEP[lod])
        if len(pts) < 2:
            continue
        lat = path_laterals(pts, False)[:, :2]
        side = outward_side(pts, lat, centre)
        g = terrain.ground(pts[:, 0], pts[:, 1])
        gl = terrain.ground(pts[:, 0] + lat[:, 0] * 4, pts[:, 1] + lat[:, 1] * 4)
        gr = terrain.ground(pts[:, 0] - lat[:, 0] * 4, pts[:, 1] - lat[:, 1] * 4)
        if np.all(np.isnan(g)):
            continue
        g = np.where(np.isnan(g), np.nanmedian(g), g)
        foot = np.fmin(np.fmin(gl, gr), g) - 1.2
        foot = np.where(np.isnan(foot), g - 1.2, foot)
        top = g + c["height_m"]
        wt = c["top_width_m"]
        wb = wt + 2 * c["batter"] * c["height_m"]
        secs = []
        for i, p in enumerate(pts):
            l = lat[i]
            prof = [(-wb / 2, foot[i]), (-wt / 2, top[i]), (wt / 2, top[i]), (wb / 2, foot[i])]
            secs.append([[p[0] + l[0] * a, p[1] + l[1] * a, z] for a, z in prof])
        loft(B, np.array(secs), ["ashlar", "granite", "ashlar"], (lod,))
        if lod == 2:
            continue
        # parapet on the outer edge
        off = side * (wt / 2 - c["parapet_t"] / 2)
        ph, pt = c["parapet_h"], c["parapet_t"]
        if lod == 1:
            secs = []
            for i, p in enumerate(pts):
                l = lat[i]
                base = p[:2] + l * off
                prof = [(-pt / 2, top[i] - 0.05), (-pt / 2, top[i] + ph), (pt / 2, top[i] + ph), (pt / 2, top[i] - 0.05)]
                secs.append([[base[0] + l[0] * a, base[1] + l[1] * a, z] for a, z in prof])
            loft(B, np.array(secs), ["ashlar"] * 3, (1,))
        else:
            # one block per crenel (타), a gap between blocks
            run = shapely.LineString(np.column_stack([pts[:, 0] + lat[:, 0] * off, pts[:, 1] + lat[:, 1] * off]))
            n = max(1, int(run.length // c["crenel_m"]))
            for k in range(n):
                d0 = k * run.length / n + c["gap_m"] / 2
                d1 = (k + 1) * run.length / n - c["gap_m"] / 2
                a, b = np.array(run.interpolate(d0).coords[0]), np.array(run.interpolate(d1).coords[0])
                mid = (a + b) / 2
                zg = terrain.ground(mid[0] - side * 0, mid[1])
                zc = float(np.interp(run.project(shapely.Point(mid)), np.linspace(0, run.length, len(pts)), top))
                yaw = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
                B.box("ashlar", (mid[0], mid[1], zc - 0.05), (float(np.linalg.norm(b - a)), pt, ph + 0.05), yaw, lods=(0,))
    return meta


def thin_polygon_wall(B, poly, kind="city_wall", lods_all=(0, 1, 2)):
    """A wall drawn as an area (an 옹성 split off a gate footprint): extruded to the wall height, parapet on top."""
    c = W[kind]
    ring = np.asarray(poly.exterior.coords)[:-1]
    g = terrain.ground(ring[:, 0], ring[:, 1])
    g = np.where(np.isnan(g), np.nanmedian(g), g)
    top = float(np.nanmedian(g)) + c["height_m"]
    for lod in lods_all:
        B.prism("ashlar", ring, g - 1.2, np.full(len(ring), top), lods=(lod,), top=True, top_material="granite")
        if lod < 2:
            ext = shapely.LineString(np.vstack([ring, ring[:1]]))
            pts = resample(ext, 2.0)
            lat = path_laterals(pts, False)
            prof = [(-c["parapet_t"] / 2, -0.05), (-c["parapet_t"] / 2, c["parapet_h"]), (c["parapet_t"] / 2, c["parapet_h"]),
                    (c["parapet_t"] / 2, -0.05)]
            B.sweep("ashlar", np.column_stack([pts, np.full(len(pts), top)]), prof, lods=(lod,))
    return dict(area_m2=round(poly.area, 1), height_m=c["height_m"], estimated=True, note="옹성 등 성문 도형에서 분리한 성벽 부분")


def garden_wall(B, line, kind="palace_wall", lods_all=(0, 1, 2)):
    """Palace / garden wall (담장): stone lower part, grey brick upper part, small tiled coping."""
    c = W[kind]
    meta = dict(length_m=round(line.length, 1), height_m=c["height_m"], estimated=True, note=c["note"])
    t2 = c["thickness_m"] / 2
    for lod in lods_all:
        pts = resample(line, STEP[lod] * 0.8)
        if len(pts) < 2:
            continue
        lat = path_laterals(pts, False)[:, :2]
        g = terrain.ground(pts[:, 0], pts[:, 1])
        if np.all(np.isnan(g)):
            continue
        g = np.where(np.isnan(g), np.nanmedian(g), g)
        hs = c["height_m"] * c["stone_ratio"]
        hb = c["height_m"] - c["coping_h"]
        secs, cop = [], []
        for i, p in enumerate(pts):
            l = lat[i]
            z = g[i]
            prof = [(-t2, z - 0.8), (-t2, z + hs), (-t2, z + hb), (t2, z + hb), (t2, z + hs), (t2, z - 0.8)]
            secs.append([[p[0] + l[0] * a, p[1] + l[1] * a, zz] for a, zz in prof])
            ov = t2 + 0.22
            cp = [(-ov, z + hb - 0.05), (0.0, z + c["height_m"]), (ov, z + hb - 0.05)]
            cop.append([[p[0] + l[0] * a, p[1] + l[1] * a, zz] for a, zz in cp])
        if lod == 2:
            s = np.array(secs)[:, [0, 2, 3, 5]]
            loft(B, s, ["brick_grey", "roof_tile", "brick_grey"], (2,))
            continue
        loft(B, np.array(secs), ["granite", "brick_grey", "roof_tile", "brick_grey", "granite"], (lod,))
        cop = np.array(cop)
        loft(B, cop, ["roof_tile", "roof_tile"], (lod,))
        # underside of the coping overhang
        under = np.array(cop)[:, [2, 0]]
        loft(B, under, ["ridge_cap"], (lod,))
    return meta


def earthwork(B, line, base_w, lods_all=(0, 1)):
    """Earthen rampart (토성). The master terrain is surveyed current ground, so where it already shows the rampart
    the model only drapes a grass band on it (nothing is piled on top). Returns the relief found in the terrain."""
    pts = resample(line, 10.0)
    lat = path_laterals(pts, False)[:, :2]
    g0 = terrain.ground(pts[:, 0], pts[:, 1])
    far = base_w / 2 + 15
    gl = terrain.ground(pts[:, 0] + lat[:, 0] * far, pts[:, 1] + lat[:, 1] * far)
    gr = terrain.ground(pts[:, 0] - lat[:, 0] * far, pts[:, 1] - lat[:, 1] * far)
    relief = g0 - np.fmax(gl, gr)
    meta = dict(length_m=round(line.length, 1), terrain_relief_m=dict(median=round(float(np.nanmedian(relief)), 2),
                p90=round(float(np.nanpercentile(relief, 90)), 2)), method="draped on surveyed terrain")
    for lod in lods_all:
        step = 4.0 if lod == 0 else 12.0
        pts = resample(line, step)
        lat = path_laterals(pts, False)[:, :2]
        across = np.linspace(-base_w / 2, base_w / 2, 9 if lod == 0 else 5)
        secs = []
        for i, p in enumerate(pts):
            xy = p[None, :2] + lat[i][None, :] * across[:, None]
            z = terrain.ground(xy[:, 0], xy[:, 1]) + 0.25
            secs.append(np.column_stack([xy, z])[::-1])           # right -> left: faces up
        secs = np.array(secs)
        if np.any(np.isnan(secs)):
            secs[..., 2] = np.where(np.isnan(secs[..., 2]), np.nanmedian(secs[..., 2]), secs[..., 2])
        loft(B, secs, ["earthwork"] * (secs.shape[1] - 1), (lod,), u_scale=1.0)
    return meta
