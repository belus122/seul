"""구로구 철도 레이어: surface tracks, viaducts and bridges, platforms and catenary masts, written in the building
layer's tile format (output/rail_guro: tiles/lod0, lod1, far, info, collision, manifest.json) so that
web/seoul-buildings.js streams and picks it like one more layer. Terrain, roads and buildings are not touched.

What is built (OSM ways of config rail.file, in the district plus rail.margin_m, cut at the city boundary):
    ground    railway=rail/subway at grade (경인선·경부선 = 수도권 전철 1호선, 구로기지선·구로삼각선, 구로차량사업소·
              천왕차량사업소 yards): one ballast bed per tile (the union of all tracks, so parallel yard tracks do not
              fight), shoulders down to the terrain, two rails and a sleeper band per track
    viaduct   railway=subway on a bridge or above layer 0 (2호선 along 도림천, 신도림역 2호선 tracks): deck, girders,
              parapets, piers
    bridge    railway=rail on a bridge (안양천철교, 도림천 bridges at 신도림, the grade-separated flyovers south of 구로역)
    platform  OSM platform outlines with a canopy, at the height of the track beside them
    mast      catenary masts on the main lines
Underground lines (7호선, 신정지선, 2호선 tunnel sections, layer < 0) are not built.

What is data and what is not: track lines, platform outlines, the ground / viaduct / bridge / tunnel class and the
names are OSM. Every height is a model value (no survey of rail levels is open): at-grade rails follow the terrain
smoothed over rail.smooth_sigma_m; 2호선 viaducts stand rail.viaduct_rail_top_m above that surface and ramp down
where they meet at-grade track; a river bridge is straight between the heights of its two ends; a bridge that
crosses other tracks clears them by rail.flyover_clearance_m and ramps at rail.flyover_grade. Platform height
(1.1 m above rail), canopy height, deck depth, pier spacing and mast spacing are standard or assumed values.

Frame while building: x = E - tile corner, y = N - tile corner, z above the datum (as sbg.mesh / sbg.glb).
"""
import json
import math
from collections import defaultdict

import numpy as np
import shapely
import shapely.affinity
from scipy.ndimage import gaussian_filter

from stg.config import E0, N0, ROOT
from stg.coords import lonlat_to_tm

from . import glb, sources
from .config import B
from .landmarks import _strip, _tris
from .mesh import Soup, lin, triangulate
from .terrain import Ground

CFG = B.get("rail", {})
OUT = ROOT / CFG.get("out", "output/rail_guro")
TILE = float(B["tile_size_m"])
FAR = float(B["lod"]["far_tile_m"])

BALLAST, BED, SLEEPER, RAIL = (0.46, 0.44, 0.41), (0.53, 0.51, 0.48), (0.38, 0.34, 0.30), (0.30, 0.29, 0.28)
CONCRETE, CONCRETE_DARK, PARAPET = (0.66, 0.66, 0.64), (0.52, 0.52, 0.51), (0.72, 0.72, 0.70)
PLATFORM, PLATFORM_EDGE, CANOPY, MAST = (0.70, 0.69, 0.67), (0.86, 0.74, 0.22), (0.58, 0.62, 0.66), (0.46, 0.48, 0.50)
HALF_GAUGE = 0.7175          # half of 1,435 mm
BED_HALF = 2.0               # ballast bed top, half width
DECK_HALF = 2.5              # deck half width per track (viaduct, bridge)
DECK_DEPTH = {"viaduct": 1.9, "bridge": 1.6}
SERVICE = {"yard": "차량기지·유치선", "siding": "측선", "crossover": "건넘선", "spur": "인입선"}
KIND_KO = {"ground": "지상", "viaduct": "고가", "bridge": "교량"}


def _tm(geometry):
    a = np.array([(q["lon"], q["lat"]) for q in geometry])
    e, n = lonlat_to_tm(a[:, 0], a[:, 1])
    return np.column_stack([e, n])


def _key(p):
    return (round(float(p[0]), 1), round(float(p[1]), 1))


def _layer(t):
    try:
        return int(t.get("layer", "0"))
    except ValueError:
        return 0


def _seoul():
    from stg import vector
    return shapely.unary_union([poly for poly, _, _ in vector.districts()])


class RawGround(Ground):
    """The survey terrain (master grid) WITHOUT the road model's fit: the road model fills its approach ramps and
    cuts its underpasses into the terrain, and neither belongs under a railway. Rail levels follow this one."""

    def __init__(self):
        import rasterio
        meta = json.loads((ROOT / "data" / "processed" / "master_meta.json").read_text(encoding="utf-8"))
        self.e0, self.n1, self.d = meta["extent"]["e_min"], meta["extent"]["n_max"], meta["spacing_m"]
        with rasterio.open(ROOT / "data" / "processed" / "master_dem.tif") as src:
            self.h = src.read(1).astype(np.float32)
        self.fitted = False


class RoadDecks:
    """Road surface height of the road model's elevated roads and bridges (0.5 m rasters of sbg.roads), NaN elsewhere."""

    def __init__(self):
        from . import roads
        self.occ, self.roads = roads.Occupancy(), roads

    def at(self, xy):
        out = np.full(len(xy), np.nan)
        T, cell = self.roads.TILE_SIZE, self.roads.CELL
        for k, (x, y) in enumerate(np.asarray(xy, float)):
            te, tn = x // T * T, y // T * T
            m = self.occ._tile(self.roads.road_tile_id(te, tn))
            if m is None:
                continue
            c, r = int((x - te) / cell), int((tn + T - y) / cell)
            if 0 <= r < m["deck_z"].shape[0] and 0 <= c < m["deck_z"].shape[1]:
                out[k] = m["deck_z"][r, c]
        return out


class Smooth:
    """The terrain smoothed with a Gaussian of rail.smooth_sigma_m over a window round the layer: the grade of
    at-grade track. One surface, so tracks that meet at a switch get the same height there."""

    def __init__(self, ground, bounds, sigma_m):
        x0, y0, x1, y1 = bounds
        c0, c1 = max(int((x0 - ground.e0) // ground.d) - 2, 0), int((x1 - ground.e0) // ground.d) + 3
        r0, r1 = max(int((ground.n1 - y1) // ground.d) - 2, 0), int((ground.n1 - y0) // ground.d) + 3
        self.h = gaussian_filter(ground.h[r0:r1, c0:c1].astype(np.float64), sigma_m / ground.d, mode="nearest")
        self.e0, self.n1, self.d = ground.e0 + c0 * ground.d, ground.n1 - r0 * ground.d, ground.d

    def at(self, e, n):
        c = (np.asarray(e, float) - self.e0) / self.d
        r = (self.n1 - np.asarray(n, float)) / self.d
        c0 = np.clip(np.floor(c).astype(int), 0, self.h.shape[1] - 2)
        r0 = np.clip(np.floor(r).astype(int), 0, self.h.shape[0] - 2)
        fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
        h = self.h
        return (h[r0, c0] * (1 - fc) * (1 - fr) + h[r0, c0 + 1] * fc * (1 - fr)
                + h[r0 + 1, c0] * (1 - fc) * fr + h[r0 + 1, c0 + 1] * fc * fr)


# ---------------------------------------------------------------------------------------------- the network
class Network:
    """Tracks with a rail-top height profile along each OSM way, platforms, stations."""

    def __init__(self):
        self.ground = Ground()                         # the terrain as drawn (shoulders, piers, platform feet)
        self.raw = RawGround()                         # the survey terrain (rail levels)
        self.decks = RoadDecks()
        self.district = sources.district_polygon()
        seoul = _seoul().buffer(2.0)
        self.near = self.district.buffer(float(CFG.get("margin_m", 150.0))).intersection(seoul)
        self.yard_area = self.district.buffer(float(CFG.get("yard_margin_m", 20.0))).intersection(seoul)
        shapely.prepare(self.near)
        shapely.prepare(self.yard_area)
        els = json.loads((ROOT / CFG["file"]).read_text(encoding="utf-8"))["elements"]
        self.smooth = Smooth(self.raw, self.near.buffer(1500).bounds, float(CFG.get("smooth_sigma_m", 60.0)))
        self.tracks, self.platforms, self.stations, self.tunnel_ends = [], [], {}, set()
        self.notes = defaultdict(int)
        for el in els:
            t = el.get("tags", {})
            if el["type"] == "node" and t.get("railway") in ("station", "halt") and t.get("name"):
                self.stations[t["name"]] = _tm([el])[0]
                continue
            if el["type"] != "way" or len(el.get("geometry", [])) < 2:
                continue
            xy = _tm(el["geometry"])
            if t.get("railway") == "platform" or t.get("public_transport") == "platform":
                if len(xy) >= 4 and np.allclose(xy[0], xy[-1]):
                    poly = shapely.Polygon(xy).buffer(0)
                    if poly.geom_type == "Polygon" and poly.area > 60 and self.near.intersects(poly) and _layer(t) >= 0 \
                            and t.get("tunnel") in (None, "no"):
                        self.platforms.append({"osm": f"way/{el['id']}", "tags": t, "poly": poly})
                continue
            if t.get("railway") not in ("rail", "subway", "light_rail"):
                continue
            line = shapely.LineString(xy)
            if t.get("tunnel") not in (None, "no") or _layer(t) < 0:
                if self.near.buffer(400).intersects(line):
                    self.tunnel_ends.update((_key(xy[0]), _key(xy[-1])))
                continue
            area = self.yard_area if t.get("service") in SERVICE else self.near
            if not area.intersects(line):
                continue
            bridge = t.get("bridge") not in (None, "no")
            if t.get("railway") in ("subway", "light_rail") and (bridge or _layer(t) >= 1):
                kind = "viaduct"
            elif bridge:
                kind = "bridge"
            else:
                kind = "ground"
            self.tracks.append({"osm": f"way/{el['id']}", "tags": t, "kind": kind, "full": line, "area": area,
                                "service": t.get("service")})
        self._profiles()
        self.lines = [tr["full"] for tr in self.tracks]
        self.tree = shapely.STRtree(self.lines)

    # ---- heights
    def _sample(self, tr, step=5.0):
        line = tr["full"]
        n = max(2, int(math.ceil(line.length / step)) + 1)
        s = np.linspace(0.0, line.length, n)
        xy = np.array([line.interpolate(float(d)).coords[0] for d in s])
        tr["s"], tr["xy"] = s, xy
        return s, xy

    def _grade(self, xy):
        return self.smooth.at(xy[:, 0], xy[:, 1])

    def _profiles(self):
        G = self.raw
        ends = defaultdict(list)                       # node key -> [(track index, 0 or 1)]
        for i, tr in enumerate(self.tracks):
            c = np.asarray(tr["full"].coords)
            ends[_key(c[0])].append((i, 0))
            ends[_key(c[-1])].append((i, 1))
        node_z = {}
        # at-grade track: the smoothed terrain, never buried
        for tr in self.tracks:
            s, xy = self._sample(tr)
            if tr["kind"] != "ground":
                continue
            zg = G.at(xy[:, 0], xy[:, 1])
            zr = np.maximum(self._grade(xy), zg + 0.30) + 0.17
            pad = np.pad(zr, 3, mode="edge")
            zr = np.maximum(np.convolve(pad, np.ones(7) / 7.0, mode="valid"), zg + 0.42)
            tr["zr"] = self._under_road_decks(tr, zr)
        for tr in self.tracks:
            if tr["kind"] == "ground":
                node_z.setdefault(_key(tr["xy"][0]), tr["zr"][0])
                node_z.setdefault(_key(tr["xy"][-1]), tr["zr"][-1])
        # viaducts: a constant rise over the grade, ramped down where they meet at-grade track or a portal
        rise, ramp = float(CFG.get("viaduct_rail_top_m", 10.5)), float(CFG.get("viaduct_ramp_m", 330.0))
        for i, tr in enumerate(self.tracks):
            if tr["kind"] != "viaduct":
                continue
            s, xy = tr["s"], tr["xy"]
            zr = self._grade(xy) + rise
            for end, d in ((0, s), (1, s[-1] - s)):
                k = _key(xy[0] if end == 0 else xy[-1])
                others = [self.tracks[j]["kind"] for j, _ in ends[k] if j != i]
                if "viaduct" in others:
                    continue
                if "ground" in others or k in self.tunnel_ends:
                    z_end = node_z.get(k, float(self._grade(xy[[0 if end == 0 else -1]])[0]) + 0.47)
                    w = np.clip(d / ramp, 0.0, 1.0)
                    w = w * w * (3 - 2 * w)
                    zr = z_end * (1 - w) + zr * w
                    self.notes["viaduct_ramps"] += 1
            zr = self._clear_road_decks(tr, zr)
            tr["zr"] = zr
            node_z.setdefault(_key(xy[0]), zr[0])
            node_z.setdefault(_key(xy[-1]), zr[-1])
        # bridges: straight between the ends; over other tracks, clearance cones at a limited grade
        clear, grade = float(CFG.get("flyover_clearance_m", 7.2)), float(CFG.get("flyover_grade", 0.03))
        ground_tr = [tr for tr in self.tracks if tr["kind"] == "ground"]
        gtree = shapely.STRtree([tr["full"] for tr in ground_tr])
        pending = [tr for tr in self.tracks if tr["kind"] == "bridge"]
        for _ in range(6):
            left = []
            for tr in pending:
                xy, s = tr["xy"], tr["s"]
                a, b = node_z.get(_key(xy[0])), node_z.get(_key(xy[-1]))
                if (a is None or b is None) and _ < 5:
                    left.append(tr)
                    continue
                zg = self._grade(xy) + 0.47
                a = zg[0] if a is None else a
                b = zg[-1] if b is None else b
                zr = a + (b - a) * s / max(s[-1], 1e-6)
                crossings = []
                for j in gtree.query(tr["full"]):
                    other = ground_tr[int(j)]
                    if other["full"].crosses(tr["full"]):
                        for p in shapely.get_parts(other["full"].intersection(tr["full"])):
                            if p.geom_type != "Point":
                                continue
                            zc = float(np.interp(other["full"].project(p), other["s"], other["zr"])) + clear
                            crossings.append((tr["full"].project(p), zc))
                for sc, zc in crossings:
                    zr = np.maximum(zr, np.minimum(zc, zc - grade * (np.abs(s - sc) - 15.0)))
                tr["zr"] = self._clear_road_decks(tr, np.maximum(zr, G.at(xy[:, 0], xy[:, 1]) + 0.6))
                tr["crossings"] = len(crossings)
                node_z.setdefault(_key(xy[0]), tr["zr"][0])
                node_z.setdefault(_key(xy[-1]), tr["zr"][-1])
            pending = left
            if not pending:
                break
        # track (at grade or another bridge) that meets a higher bridge end climbs to it at the same grade
        for _ in range(3):
            for i, tr in enumerate(self.tracks):
                if tr["kind"] == "viaduct":
                    continue
                for end in (0, 1):
                    k = _key(tr["xy"][0] if end == 0 else tr["xy"][-1])
                    hi = [self.tracks[j]["zr"][0 if e == 0 else -1] for j, e in ends[k] if j != i and self.tracks[j]["kind"] == "bridge"]
                    if not hi:
                        continue
                    dz = max(hi) - tr["zr"][0 if end == 0 else -1]
                    if dz > 0.3:
                        d = tr["s"] if end == 0 else tr["s"][-1] - tr["s"]
                        tr["zr"] = tr["zr"] + dz * np.clip(1.0 - d / (dz / grade), 0.0, 1.0)
                        self.notes["approach_ramps"] += 1
        # continuity at shared nodes (reported, not forced)
        worst = []
        for k, lst in ends.items():
            if len(lst) < 2:
                continue
            zs = [self.tracks[j]["zr"][0 if e == 0 else -1] for j, e in lst]
            if max(zs) - min(zs) > 0.5:
                worst.append({"node": k, "dz_m": round(float(max(zs) - min(zs)), 2),
                              "ways": [self.tracks[j]["osm"] for j, _ in lst]})
        self.discontinuities = sorted(worst, key=lambda w: -w["dz_m"])

    def _under_road_decks(self, tr, zr):
        """Where an elevated road crosses over at-grade track, the contour terrain carries the road bridge as a hump
        (and the rail with it). A railway is graded smoothly: within 40 m of the crossing the rail runs straight
        between the heights on either side."""
        deck = self.decks.at(tr["xy"])
        over = np.isfinite(deck) & (deck > zr - 1.0)
        if not over.any():
            return zr
        s = tr["s"]
        zone = np.zeros(len(s), bool)
        for k in np.flatnonzero(over):
            zone |= np.abs(s - s[k]) <= 40.0
        out = zr.copy()
        idx = np.flatnonzero(zone)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        for run in runs:
            a, b = run[0] - 1, run[-1] + 1
            if a < 0 and b >= len(s):
                continue
            za = zr[a] if a >= 0 else zr[b]
            zb = zr[b] if b < len(s) else za
            sa = s[a] if a >= 0 else s[run[0]]
            sb = s[b] if b < len(s) else s[run[-1]]
            line = za + (zb - za) * (s[run] - sa) / max(sb - sa, 1e-6)
            out[run] = np.minimum(out[run], line)
        if (out < zr - 0.05).any():
            self.notes["road_crossing_levelled"] += 1
        return out

    def _clear_road_decks(self, tr, zr):
        """A rail deck that passes over an elevated road keeps the road's headroom (4.7 m under the soffit),
        reached at the flyover grade along the track."""
        deck = self.decks.at(tr["xy"])
        below = np.isfinite(deck) & (deck < zr)
        if not below.any():
            return zr
        need = deck + 4.8 + DECK_DEPTH[tr["kind"]] + 0.25                    # 4.7 m headroom and a margin
        grade = float(CFG.get("flyover_grade", 0.03))
        s = tr["s"]
        out = zr.copy()
        for k in np.flatnonzero(below & (need > zr)):
            out = np.maximum(out, need[k] - grade * np.maximum(np.abs(s - s[k]) - 10.0, 0.0))
        if (out > zr + 0.05).any():
            self.notes["road_deck_clearance_raises"] += 1
        return out

    def z_on(self, tr, pts):
        d = np.array([tr["full"].project(shapely.Point(p)) for p in pts])
        return np.interp(d, tr["s"], tr["zr"])

    def info(self, tr):
        t = tr["tags"]
        name = t.get("name") or SERVICE.get(tr["service"], "선로")
        what = {"ground": "지상 선로", "viaduct": "고가 선로", "bridge": "철도 교량"}[tr["kind"]]
        h = {"ground": "레일 높이는 지형을 평활한 면에 맞춘 모형값(실측 종단 아님).",
             "viaduct": f"레일 높이는 평활 지형 위 {CFG.get('viaduct_rail_top_m', 10.5)} m(추정), 지상 선로와 만나는 곳에서 "
                        f"{CFG.get('viaduct_ramp_m', 330.0)} m에 걸쳐 내려간다(추정). 상판 폭·두께·교각 간격은 일반형.",
             "bridge": "레일 높이는 양끝 높이를 잇는 직선, 다른 선로를 건너는 곳은 그 위 "
                       f"{CFG.get('flyover_clearance_m', 7.2)} m를 {int(float(CFG.get('flyover_grade', 0.03)) * 100)} % 기울기로 "
                       "잇는 모형값(추정). 교량 형식·교각 위치는 일반형."}[tr["kind"]]
        bname = t.get("bridge:name")
        return {"name": f"{name} {what}" + (f" ({bname})" if bname else ""), "category": f"철도 {what}",
                "district": "구로구", "scene": True, "position": f"OSM {tr['osm']} (railway={t.get('railway')}"
                + (f", service={tr['service']}" if tr["service"] else "") + (", bridge" if tr["kind"] != "ground" else "") + ")",
                "note": "선로 위치·지상/고가/교량 구분은 OSM. " + h + " 궤간 1,435 mm는 표준 치수."
                        + (" 비전철 산업선(OSM usage=industrial, electrified=no): 전철주를 세우지 않았다." if t.get("electrified") == "no" else ""),
                "osm": tr["osm"], "height_source": "model",
                "rail_top_m": [round(float(tr["zr"].min()), 1), round(float(tr["zr"].max()), 1)]}

    def platform_info(self, p, name, z_top, elevated):
        t = p["tags"]
        return {"name": f"{name}역 승강장" + (f" {t['ref']}번" if t.get("ref") else "") if name else "승강장",
                "category": "철도 승강장" + (" (고가)" if elevated else ""), "district": "구로구", "scene": True,
                "position": f"OSM {p['osm']} (railway=platform)", "osm": p["osm"], "area_m2": round(p["poly"].area, 1),
                "note": "승강장 외곽은 OSM 도형. 높이(옆 선로 레일 위 1.1 m, 전동차 고상홈 표준), 지붕 높이·기둥 간격은 추정.",
                "platform_top_m": round(z_top, 1), "height_source": "model"}


# ---------------------------------------------------------------------------------------------- helpers
def _ring_normals(ring):
    """Outward unit normals at the vertices of a closed ring (m, 2) whose solid lies on its left."""
    e = np.roll(ring, -1, axis=0) - ring
    n = np.column_stack([e[:, 1], -e[:, 0]])
    n /= np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-9)[:, None]
    v = n + np.roll(n, 1, axis=0)
    v /= np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)[:, None]
    return v


def _edge_on_box(ring, box_xy, tol=0.02):
    """True for ring edges (i -> i+1) that lie on the tile boundary (cut edges, not real outlines)."""
    x0, y0, x1, y1 = box_xy
    a, b = ring, np.roll(ring, -1, axis=0)
    out = np.zeros(len(ring), bool)
    for c, v in ((0, x0), (0, x1), (1, y0), (1, y1)):
        out |= (np.abs(a[:, c] - v) < tol) & (np.abs(b[:, c] - v) < tol)
    return out


def _rings(poly):
    poly = shapely.geometry.polygon.orient(poly)
    return [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in poly.interiors]


def _ribbon(soup, left, right, colour, fid):
    """Quads between a left and a right row of 3D points, facing up."""
    if len(left) < 2:
        return
    pos = np.stack([right[:-1], right[1:], left[1:], left[:-1]], axis=1)
    _tris(soup, "plain", np.concatenate([pos[:, [0, 1, 2]], pos[:, [0, 2, 3]]]), None, colour, fid)


def _samples(line, step):
    xy = np.asarray(line.segmentize(step).coords)
    if len(xy) < 2:
        return None, None
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    return xy, np.column_stack([-d[:, 1], d[:, 0]])


def _pad(soup, material):
    if soup.triangles() == 0:
        soup.tris(material, [[[0.0, 0.0, -60.0], [0.01, 0.0, -60.0], [0.0, 0.01, -60.0]]], None, np.zeros(3), 0)


def _merge(dst, src, dx, dy):
    for mat, g in src.m.items():
        if not g["p"]:
            continue
        d = dst.m[mat]
        p = np.vstack(g["p"]) + np.array([dx, dy, 0.0])
        d["p"].append(p)
        d["uv"].append(np.vstack(g["uv"]))
        d["c"].append(np.vstack(g["c"]))
        d["f"].append(np.zeros(len(p), np.int64))
        d["t"].append(np.vstack(g["t"]) + d["n"])
        d["n"] += len(p)


def _z_range(soups):
    zs = [np.vstack(g["p"])[:, 2] for s in soups for g in s.m.values() if g["p"]]
    zs = [z[z > -50.0] for z in zs]
    zs = [z for z in zs if len(z)]
    return (float(min(z.min() for z in zs)), float(max(z.max() for z in zs))) if zs else (0.0, 0.0)


# ---------------------------------------------------------------------------------------------- per tile
class Tile:
    def __init__(self, net, e, n, piers, masts):
        self.net, self.o = net, np.array([e, n])
        self.box = shapely.box(e, n, e + TILE, n + TILE)
        self.soups = (Soup(), Soup(), Soup())
        self.features, self.info = [], {}
        self.piers, self.masts = piers, masts

    def fid(self, key, info):
        if key not in self.info:
            self.features.append(key)
            self.info[key] = info
        return self.features.index(key)

    def L(self, xy):
        return np.asarray(xy, float) - self.o

    def run(self):
        net = self.net
        hits = [net.tracks[int(i)] for i in net.tree.query(self.box.buffer(DECK_HALF + 1))]
        hits = [tr for tr in hits if tr["area"].intersects(self.box)]
        self.surface([tr for tr in hits if tr["kind"] == "ground"], "ground")
        for kind in ("viaduct", "bridge"):
            group = [tr for tr in hits if tr["kind"] == kind]
            if group:
                self.surface(group, kind)
        for tr in hits:
            self.rails(tr)
        for p in net.platforms:
            if self.box.contains(p["poly"].centroid):
                self.platform(p)
        for kind, c, across, yaw, z0, z1, key, info in self.piers:
            if self.box.contains(shapely.Point(c)):
                self.pier(c, across, yaw, z0, z1, self.fid(key, info))
        for at, yaw, z0, z1, side, key, info in self.masts:
            if self.box.contains(shapely.Point(at)):
                self.mast(at, yaw, z0, z1, side, self.fid(key, info))
        return self

    def _drape(self, pts, group, offset):
        """Heights at plan points: the rail top of the nearest track of the group, plus 'offset'."""
        lines = [tr["full"] for tr in group]
        tree = shapely.STRtree(lines)
        pts = np.asarray(pts, float)
        near = tree.nearest(shapely.points(pts))
        z = np.empty(len(pts))
        for j in np.unique(near):
            sel = near == j
            tr = group[int(j)]
            d = shapely.line_locate_point(tr["full"], shapely.points(pts[sel]))
            z[sel] = np.interp(d, tr["s"], tr["zr"])
        return z + offset

    def surface(self, group, kind):
        """Ballast bed (at grade) or deck (viaduct, bridge) under every track of the group, as one draped surface."""
        if not group:
            return
        net = self.net
        half = BED_HALF if kind == "ground" else DECK_HALF
        clip = self.box.intersection(net.near)
        pieces = []
        for tr in group:                                   # each track's strip, cut to its area once and kept
            k = f"strip_{half}"
            if k not in tr:
                tr[k] = tr["full"].buffer(half, cap_style="flat", join_style="round", quad_segs=4).intersection(tr["area"])
            pieces.append(tr[k].intersection(self.box))
        area = shapely.unary_union(pieces).intersection(clip)
        if area.is_empty:
            return
        area = shapely.make_valid(area)
        lod0, lod1, far = self.soups
        if kind == "ground":
            key, info = "GRR-BED", {"name": "선로 노반·도상 (지상)", "category": "철도 지상 노반", "district": "구로구", "scene": True,
                                    "position": "OSM 선로 위치에서 만든 면",
                                    "note": "도상 폭(선로 중심에서 2 m)과 비탈(1:1.5), 높이는 모형값. 선로 하나하나는 레일을 누르면 나온다.",
                                    "height_source": "model"}
            top_off, colour = -0.17, lin(BED)
        else:
            key = "GRR-DECK-" + kind.upper()
            info = {"name": "철도 고가 상판" if kind == "viaduct" else "철도 교량 상판", "category": f"철도 {KIND_KO[kind]} 구조물",
                    "district": "구로구", "scene": True, "position": "OSM 고가·교량 선로에서 만든 면",
                    "note": f"상판 폭(선로마다 {DECK_HALF * 2:.0f} m), 두께 {DECK_DEPTH[kind]} m, 난간, 교각 형태·간격은 일반형(추정). 높이는 모형값.",
                    "height_source": "model"}
            top_off, colour = -0.25, lin(CONCRETE)
        fid = self.fid(key, info)
        bx = self.box.bounds
        for poly in shapely.get_parts(area):
            if poly.geom_type != "Polygon" or poly.area < 2.0:
                continue
            poly = shapely.geometry.polygon.orient(poly.segmentize(5.0))
            tri = triangulate(poly)
            if not len(tri):
                continue
            zt = self._drape(tri.reshape(-1, 2), group, top_off).reshape(-1, 3)
            pos = np.dstack([tri - self.o, zt])
            for s in (lod0, lod1):
                _tris(s, "plain", pos, None, colour, fid)
            _tris(far, "far", pos, None, colour * 0.92, fid)
            for ring in _rings(poly):
                z = self._drape(ring, group, top_off)
                cut = _edge_on_box(ring, bx)
                nrm = _ring_normals(ring)
                loc = ring - self.o
                if kind == "ground":                       # shoulders down to the terrain
                    zg = net.ground.at(ring[:, 0], ring[:, 1])
                    drop = np.clip(z - zg, 0.0, 8.0)
                    outer = ring + nrm * (0.4 + 1.5 * drop)[:, None]
                    zo = np.minimum(net.ground.at(outer[:, 0], outer[:, 1]), z - 0.2) - 0.15
                    lower = np.column_stack([outer - self.o, zo])
                    upper = np.column_stack([loc, z])
                    for s in (lod0, lod1):
                        _strip(s, "plain", lower, upper, lin(BALLAST), fid, mask=~cut)
                    continue
                depth = DECK_DEPTH[kind]
                top, bottom = np.column_stack([loc, z]), np.column_stack([loc, z - depth])
                inner = ring - nrm * 0.3
                for s, m in ((lod0, "plain"), (lod1, "plain"), (far, "far")):
                    _strip(s, m, bottom, top, lin(CONCRETE_DARK), fid, mask=~cut)            # girder face
                for s in (lod0, lod1):                                                    # parapet, both faces and top
                    p_top = np.column_stack([loc, z + 1.05])
                    i_bot, i_top = np.column_stack([inner - self.o, z]), np.column_stack([inner - self.o, z + 1.05])
                    _strip(s, "plain", top, p_top, lin(PARAPET), fid, mask=~cut)
                    _strip(s, "plain", i_top, i_bot, lin(PARAPET) * 0.9, fid, mask=~cut)
                    _strip(s, "plain", p_top, i_top, lin(PARAPET), fid, mask=~cut)
            soffit = np.dstack([tri[:, ::-1] - self.o, zt[:, ::-1] - (DECK_DEPTH.get(kind, 0.0) - 0.0)])
            if kind != "ground":
                for s in (lod0, lod1):
                    _tris(s, "plain", soffit, None, lin(CONCRETE_DARK) * 0.8, fid)

    def rails(self, tr):
        parts = [p for p in shapely.get_parts(tr["full"].intersection(self.box).intersection(tr["area"]))
                 if p.geom_type == "LineString" and p.length > 0.5]
        if not parts:
            return
        fid = self.fid("GRR-" + tr["osm"].replace("/", "-").upper(), self.net.info(tr))
        lod0, lod1, far = self.soups
        for part in parts:
            xy, nrm = _samples(part.simplify(0.05), 8.0)       # 8 m chords: 3 cm off a 300 m curve
            if xy is None:
                continue
            zr = self.net.z_on(tr, xy)
            top = zr - (0.17 if tr["kind"] == "ground" else 0.25)

            def row(off, z):
                return np.column_stack([self.L(xy + nrm * off), z])

            _ribbon(lod0, row(1.30, top + 0.06), row(-1.30, top + 0.06), lin(SLEEPER), fid)      # sleeper band
            _ribbon(lod1, row(0.95, top + 0.06), row(-0.95, top + 0.06), lin(SLEEPER) * 0.9, fid)
            yard = tr["service"] in SERVICE
            for side in (HALF_GAUGE, -HALF_GAUGE):
                a, b = side + 0.036, side - 0.036
                _ribbon(lod0, row(a, zr), row(b, zr), lin(RAIL) * 1.6, fid)                    # worn rail head
                if not yard:                                                                   # web faces (main lines)
                    _ribbon(lod0, row(a, top + 0.06), row(a, zr), lin(RAIL), fid)
                    _ribbon(lod0, row(b, zr), row(b, top + 0.06), lin(RAIL), fid)

    def platform(self, p):
        net = self.net
        poly = p["poly"]
        c = np.asarray(poly.centroid.coords[0])
        elevated = _layer(p["tags"]) >= 1
        cand = [net.tracks[int(i)] for i in net.tree.query(poly.buffer(8.0))]
        if elevated and any(tr["kind"] != "ground" for tr in cand):
            cand = [tr for tr in cand if tr["kind"] != "ground"]
        if not cand:
            return
        tr = min(cand, key=lambda t: t["full"].distance(shapely.Point(c)))
        z_rail = float(net.z_on(tr, [c])[0])
        elevated = elevated or tr["kind"] != "ground"
        top = z_rail + float(CFG.get("platform_height_m", 1.1))
        zg = net.ground.at(*np.asarray(poly.exterior.coords).T)
        bottom = top - 2.6 if elevated else float(zg.min()) - 0.3
        name = ""
        if net.stations:
            sname, sxy = min(net.stations.items(), key=lambda kv: np.hypot(*(kv[1] - c)))
            name = sname if np.hypot(*(sxy - c)) < 300 else ""
        fid = self.fid("GRR-PLATFORM-" + p["osm"].split("/")[1], net.platform_info(p, name, top, elevated))
        lod0, lod1, far = self.soups
        local = shapely.geometry.polygon.orient(shapely.affinity.translate(poly, -self.o[0], -self.o[1]))
        ring = np.asarray(local.exterior.coords)[:-1]
        for s, m in ((lod0, "plain"), (lod1, "plain"), (far, "far")):
            s.walls(m, ring, bottom, top, lin(PLATFORM) * 0.82, fid)
            s.cap(m, local, top, lin(PLATFORM), fid)
        edge = local.difference(local.buffer(-0.45))                   # yellow safety line along the edge
        if not edge.is_empty:
            lod0.cap("plain", edge, top + 0.02, lin(PLATFORM_EDGE), fid)
        if elevated:
            lod0.cap("plain", local, bottom, lin(CONCRETE_DARK) * 0.8, fid, down=True)
        roof = local.buffer(-0.4)
        if roof.geom_type == "Polygon" and roof.area > 30:
            zc = top + float(CFG.get("canopy_height_m", 3.6))
            rr = np.asarray(shapely.geometry.polygon.orient(roof).exterior.coords)[:-1]
            for s, m in ((lod0, "plain"), (lod1, "plain"), (far, "far")):
                s.walls(m, rr, zc, zc + 0.3, lin(CANOPY), fid)
                s.cap(m, roof, zc + 0.3, lin(CANOPY), fid)
            lod0.cap("plain", roof, zc, lin(CANOPY) * 0.7, fid, down=True)
            rect = np.asarray(roof.minimum_rotated_rectangle.exterior.coords)[:4]
            e0, e1 = rect[1] - rect[0], rect[2] - rect[1]
            long_v = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
            ll = float(np.hypot(*long_v))
            u = long_v / max(ll, 1e-6)
            centre = rect.mean(axis=0)
            for d in np.arange(-ll / 2 + 4.0, ll / 2 - 3.0, 9.0):
                at = centre + u * d
                if roof.contains(shapely.Point(at)):
                    lod0.box("plain", at, (0.35, 0.35, zc - top), top, math.atan2(u[1], u[0]), lin(MAST), fid)
            if elevated:                                               # platform piers
                for d in np.arange(-ll / 2 + 6.0, ll / 2 - 4.0, 18.0):
                    at = centre + u * d
                    zgp = float(net.ground.at(at[0] + self.o[0], at[1] + self.o[1]))
                    if roof.contains(shapely.Point(at)) and bottom - zgp > 2.0:
                        for s in (lod0, lod1):
                            s.box("plain", at, (1.2, 1.2, bottom - zgp + 0.5), zgp - 0.5, math.atan2(u[1], u[0]), lin(CONCRETE_DARK), fid)

    def pier(self, c, across, yaw, z0, z1, fid):
        lc = self.L(c)
        for s in self.soups[:2]:
            s.box("plain", lc, (1.6, min(across, 3.2), z1 - z0 - 1.1), z0, yaw, lin(CONCRETE), fid)
            s.box("plain", lc, (2.0, across + 0.6, 1.1), z1 - 1.1, yaw, lin(CONCRETE_DARK), fid)       # pier cap
        self.soups[2].box("far", lc, (1.6, min(across, 3.2), z1 - z0), z0, yaw, lin(CONCRETE) * 0.9, fid)

    def mast(self, at, yaw, z0, z1, side, fid):
        lc = self.L(at)
        for s in self.soups[:2]:
            s.box("plain", lc, (0.3, 0.3, z1 - z0), z0, yaw, lin(MAST), fid)
        left = np.array([-math.sin(yaw), math.cos(yaw)])
        self.soups[0].box("plain", lc - side * 1.5 * left, (0.12, 3.2, 0.12), z1 - 1.0, yaw, lin(MAST), fid)


# ---------------------------------------------------------------------------------------------- piers, masts
def _piers(net):
    """Pier positions of every viaduct and bridge: along each track every rail.pier_spacing_m, merged with the
    piers of parallel tracks (one pier under a double-track deck), only where the deck stands clear of the ground."""
    spacing = float(CFG.get("pier_spacing_m", 30.0))
    out, placed = [], []
    struct = [tr for tr in net.tracks if tr["kind"] != "ground"]
    lines = [tr["full"] for tr in struct]
    if not lines:
        return out
    tree = shapely.STRtree(lines)
    for tr in struct:
        line = tr["full"]
        for d in np.arange(spacing / 2, line.length, spacing):
            p = np.asarray(line.interpolate(float(d)).coords[0])
            if not tr["area"].contains(shapely.Point(p)):
                continue
            if placed and min(np.hypot(*(q - p)) for q in placed[-400:]) < 10.0:
                continue
            q = np.asarray(line.interpolate(float(min(d + 1.0, line.length))).coords[0]) - np.asarray(line.interpolate(float(max(d - 1.0, 0))).coords[0])
            yaw = math.atan2(q[1], q[0])
            mates = [struct[int(j)] for j in tree.query(shapely.Point(p).buffer(6.5)) if struct[int(j)]["kind"] == tr["kind"]]
            pts = [np.asarray(m["full"].interpolate(m["full"].project(shapely.Point(p))).coords[0]) for m in mates]
            c = np.mean(pts, axis=0) if pts else p
            spread = max((np.hypot(*(a - b)) for a in pts for b in pts), default=0.0)
            zr = min(float(net.z_on(m, [c])[0]) for m in (mates or [tr]))
            z1 = zr - 0.25 - DECK_DEPTH[tr["kind"]]
            z0 = float(net.ground.at(c[0], c[1])) - 0.5
            if z1 - z0 < 2.6:
                continue
            placed.append(c)
            out.append((tr["kind"], c, spread + 2.4, yaw, z0, z1, "GRR-DECK-" + tr["kind"].upper(),
                        {"name": "철도 고가 교각" if tr["kind"] == "viaduct" else "철도 교량 교각", "category": f"철도 {KIND_KO[tr['kind']]} 구조물",
                         "district": "구로구", "scene": True, "position": "OSM 고가·교량 선로를 따라 일정 간격(추정)",
                         "note": f"교각 위치는 {spacing:.0f} m 간격의 추정이며 실제 교각 위치가 아니다. 형태는 일반형.", "height_source": "model"}))
    return out


def _masts(net):
    spacing = float(CFG.get("mast_spacing_m", 50.0))
    out = []
    for i, tr in enumerate(net.tracks):
        if tr["service"] in SERVICE or tr["tags"].get("electrified") == "no":     # yards; 경기화학선 is not electrified
            continue
        line = tr["full"]
        for d in np.arange(spacing / 2, line.length, spacing):
            p = np.asarray(line.interpolate(float(d)).coords[0])
            if not tr["area"].contains(shapely.Point(p)):
                continue
            q = np.asarray(line.interpolate(float(min(d + 1.0, line.length))).coords[0]) - np.asarray(line.interpolate(float(max(d - 1.0, 0))).coords[0])
            if np.hypot(*q) < 1e-6:
                continue
            t = q / np.hypot(*q)
            left = np.array([-t[1], t[0]])
            zr = float(net.z_on(tr, [p])[0])
            for sign in (1.0, -1.0):
                at = p + sign * (2.9 if tr["kind"] == "ground" else DECK_HALF - 0.4) * left
                if any(int(j) != i for j in net.tree.query(shapely.Point(at).buffer(2.2), predicate="intersects")):
                    continue
                z0 = float(net.ground.at(at[0], at[1])) - 0.2 if tr["kind"] == "ground" else zr - 0.25
                out.append((at, math.atan2(t[1], t[0]), z0, zr + 7.2, sign, "GRR-MAST",
                            {"name": "전철주", "category": "철도 전차선 설비", "district": "구로구", "scene": True,
                             "position": f"OSM 선로 {tr['osm']}를 따라 {spacing:.0f} m 간격(추정)",
                             "note": "전철주 위치·간격·높이는 추정이며 실제 위치가 아니다.", "height_source": "model"}))
                break
    return out


# ---------------------------------------------------------------------------------------------- build
def build(only=None, verbose=True):
    """Write the layer. only: (e0, n0, e1, n1) limits the tiles (a test area; the manifest is not rewritten)."""
    net = Network()
    piers, masts = _piers(net), _masts(net)
    x0, y0, x1, y1 = net.near.bounds
    materials = glb.material_table({})
    for sub in ("lod0", "lod1", "far", "info", "collision"):
        (OUT / "tiles" / sub).mkdir(parents=True, exist_ok=True)
    counts = defaultdict(int)
    for tr in net.tracks:
        counts[tr["kind"]] += 1
    version = json.dumps(sorted(counts.items()) + [("platforms", len(net.platforms))])
    tiles, far_soups, far_children, far_top = [], defaultdict(Soup), defaultdict(list), defaultdict(float)
    totals = defaultdict(int)
    reach = shapely.unary_union([tr["full"].buffer(DECK_HALF + 3) for tr in net.tracks] + [p["poly"] for p in net.platforms])
    for e in np.arange(x0 // TILE * TILE, x1, TILE):
        for n in np.arange(y0 // TILE * TILE, y1, TILE):
            box = shapely.box(e, n, e + TILE, n + TILE)
            if not reach.intersects(box) or not net.near.intersects(box):
                continue
            if only and not (only[0] <= e < only[2] and only[1] <= n < only[3]):
                continue
            t = Tile(net, e, n, piers, masts).run()
            if not t.features:
                continue
            tid = f"E{int(round(e / 100.0)):04d}_N{int(round(n / 100.0)):04d}"
            z_lo, z_hi = _z_range(t.soups)
            tris, sizes = [], []
            for lod in (0, 1):
                _pad(t.soups[lod], "plain")
                tri, nb = glb.write(OUT / "tiles" / f"lod{lod}" / f"{tid}.glb", t.soups[lod].arrays(), (e - E0, n - N0), materials,
                                    "../../textures/", f"RAIL_{tid}_lod{lod}", {"tile": tid, "lod": lod, "features": t.features,
                                                                                 "data_version": version})
                tris.append(tri)
                sizes.append(nb)
            (OUT / "tiles" / "info" / f"{tid}.json").write_text(json.dumps(t.info, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
            (OUT / "tiles" / "collision" / f"{tid}.json").write_text("[]", encoding="utf-8")
            fe, fn = e // FAR * FAR, n // FAR * FAR
            fid = f"F{int(fe / 1000):d}_{int(fn / 1000):d}"
            _merge(far_soups[fid], t.soups[2], e - fe, n - fn)
            far_children[fid].append(tid)
            far_top[fid] = max(far_top[fid], z_hi)
            tiles.append({"id": tid, "x": e - E0, "z": -(n + TILE - N0), "far": fid, "count": len(t.features),
                          "h_min": round(z_lo, 1), "h_max": round(z_hi, 1), "lods": [0, 1], "triangles": tris, "bytes": sizes,
                          "districts": ["구로구"]})
            totals["lod0_triangles"] += tris[0]
            totals["lod1_triangles"] += tris[1]
            totals["bytes"] += sum(sizes)
            if verbose:
                print(f"  {tid}: {len(t.features)} features, lod0 {tris[0]} / lod1 {tris[1]} triangles", flush=True)
    far_tiles = []
    for fid, soup in sorted(far_soups.items()):
        fe, fn = (int(v) * 1000.0 for v in fid[1:].split("_"))
        _pad(soup, "far")
        tri, nb = glb.write(OUT / "tiles" / "far" / f"{fid}.glb", soup.arrays(), (fe - E0, fn - N0), materials, "../../textures/",
                            f"RAIL_{fid}", {"tile": fid, "lod": "far", "data_version": version})
        far_tiles.append({"id": fid, "x": fe - E0, "z": -(fn + FAR - N0), "children": far_children[fid], "buildings": 0,
                          "triangles": tri, "bytes": nb, "h_max": round(far_top[fid], 1)})
        totals["far_triangles"] += tri
        totals["bytes"] += nb
    length = defaultdict(float)
    for tr in net.tracks:
        length[tr["kind"] + ("_yard" if tr["service"] in SERVICE else "")] += tr["full"].intersection(tr["area"]).length
    summary = dict(totals, tiles=len(tiles), far_tiles=len(far_tiles), tracks=dict(counts), platforms=len(net.platforms),
                   piers=len(piers), masts=len(masts), track_km={k: round(v / 1000.0, 2) for k, v in sorted(length.items())},
                   ramps=dict(net.notes), discontinuities=len(net.discontinuities))
    if only:
        return dict(summary, note="test area: manifest not rewritten")
    manifest = {
        "name": "SEOUL DIGITAL TWIN - 구로구 철도 레이어", "version": B["version"], "data_version": version, "district": "구로구",
        "world_frame": "x = easting - origin, y = height (m), z = -(northing - origin); origin as in the terrain manifest",
        "tile_size_m": TILE, "far_tile_size_m": FAR, "lod_distances_m": B["lod"]["distances_m"],
        "far_distance_m": B["lod"]["far_distance_m"], "max_distance_m": 12000,
        "tiles_path": "tiles/", "textures_path": "textures/", "materials": materials, "tiles": tiles, "far_tiles": far_tiles,
        "attribution": ["© OpenStreetMap contributors (ODbL) - track lines, platforms, bridge / tunnel / layer tags, stations"],
        "note": CFG.get("note", "Positions are OSM; every height is a model value."),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    report = dict(summary, discontinuities_detail=net.discontinuities[:40],
                  tracks_detail=[{"osm": tr["osm"], "kind": tr["kind"], "name": tr["tags"].get("name"), "service": tr["service"],
                                  "length_m": round(tr["full"].intersection(tr["area"]).length, 1),
                                  "rail_top_m": [round(float(tr["zr"].min()), 1), round(float(tr["zr"].max()), 1)],
                                  "crossings": tr.get("crossings")} for tr in net.tracks])
    (OUT / "reports" / "build.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
