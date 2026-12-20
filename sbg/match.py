"""Join the building register (건축물대장 표제부) to OSM footprints.

The register has no coordinates. Addresses are located with three kinds of evidence, in falling reliability:

    address       the lot or road address of the register row is found in the store list (which carries the
                  building's coordinate) or on an OSM footprint's addr:* tags
    address_group several register rows share one lot (apartment complexes, campuses): the located footprints and
                  the unclaimed footprints around them are paired with the rows by footprint area
    interpolated  the road address number lies between located numbers of the same road and side; the position is
                  interpolated between them and the nearest unclaimed footprint of a similar area is taken

Everything is recorded per footprint ('match' and 'match_detail'); nothing is moved. Rows that find no footprint
are returned separately (register buildings OSM has not drawn).
"""
import re
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment

from . import sources
from .config import B

WIDE_M = 16.0           # second chance for a located point with no footprint under it (needs an area match)
NEAR_M = 6.0            # a located point may miss its footprint by this much (kerb-side entrance points, drawing error)
AREA_LO, AREA_HI = 0.55, 1.8   # accepted footprint / register 건축면적 ratio when area is the evidence
INTERP_MAX_M = 28.0
INTERP_GAP = 12         # max difference between a road number and the located numbers it is interpolated from


def _area_cost(fp_area, reg_area):
    if reg_area <= 0 or fp_area <= 0:
        return 0.6
    return abs(np.log(fp_area / reg_area))


_KO_LETTER = {"에이": "A", "비": "B", "씨": "C", "디": "D", "이": "E", "에프": "F", "지": "G", "에이치": "H"}


def _norm(text):
    return re.sub(r"[\s()\[\]·,.-]", "", text or "").upper()


def _unit(text):
    """The part of a name that tells buildings of one complex apart: '래미안 101동' -> '101', 'G동' -> 'G'."""
    t = (text or "").strip()
    if not t:
        return None
    last = t.split()[-1]
    m = re.fullmatch(r"(에이치|에이|에프|비|씨|디|이|지)동", last)       # letters written out in Korean: 비동 = B동
    if m:
        return _KO_LETTER[m.group(1)]
    m = re.fullmatch(r"(?:제)?([0-9]{1,4}|[A-Za-z]{1,2}|[가-힣])동?", last)
    return m.group(1).upper() if m else None


_FACILITY = re.compile(B.get("match", {}).get("facility_names", "")) if B.get("match", {}).get("facility_names") else None


def _facility_penalty(row, fp_name):
    """Optional (config match.facility_names): a footprint whose mapped name says it is a community facility
    (주민센터, 어린이집, 상가 ...) should not take the register row of an apartment tower on the same lot."""
    if _FACILITY is None or not fp_name or row["usage"] != "공동주택" or row["floors"] < 6:
        return 0.0
    return 1.5 if _FACILITY.search(fp_name) else 0.0


def _name_score(reg_name, fp_name):
    """-2 when the register's building name and the footprint's name agree, +1 when both name a different
    unit of the complex, 0 when there is nothing to compare."""
    a, b = _norm(reg_name), _norm(fp_name)
    if not a or not b:
        return 0.0
    if a == b or (len(a) >= 3 and a in b) or (len(b) >= 3 and b in a):
        return -2.0
    ua, ub = _unit(reg_name), _unit(fp_name)
    if ua and ub:
        return -2.0 if ua == ub else 1.0
    common = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    if common.size >= 4:
        return -2.0                                   # '호텔오크우드프리미어' / '오크우드 프리미어 코엑스센터'
    if common.size >= 2 and common.a == 0 and common.b == 0:
        return -1.2                                   # same beginning: '아셈회관' / '아셈타워'
    return 0.0


class Matcher:
    def __init__(self, footprints, rows, stores):
        self.fp = footprints                      # list of dicts with 'poly', 'tags'
        self.rows = rows
        self.polys = np.array([f["poly"] for f in footprints], dtype=object)
        self.area = np.array([p.area for p in self.polys])
        self.cent = np.array([[p.centroid.x, p.centroid.y] for p in self.polys])
        self.tree = shapely.STRtree(self.polys)
        self.rows_of = defaultdict(list)          # footprint index -> [(row index, kind, detail)]
        self.fp_of = {}                           # row index -> footprint index
        self.kind_of = {}
        self.stores = stores
        self._tables()

    # ------------------------------------------------------------------ evidence tables
    def locate(self, xy):
        """Footprint index containing point xy, else the nearest within NEAR_M, else -1."""
        pt = shapely.Point(xy)
        hit = self.tree.query(pt, predicate="intersects")
        if len(hit):
            return int(hit[np.argmin(self.area[hit])])
        idx = self.tree.query_nearest(pt, max_distance=NEAR_M)
        return int(idx[0]) if len(idx) else -1

    def _tables(self):
        self.lot_fp, self.road_fp = defaultdict(set), defaultdict(set)
        self.lot_xy, self.road_xy = defaultdict(set), defaultdict(set)
        self.store_fp = defaultdict(list)         # footprint index -> stores located on it
        cache = {}
        for s in self.stores:
            if s["xy"] not in cache:
                cache[s["xy"]] = self.locate(s["xy"])
            i = cache[s["xy"]]
            self.lot_xy[(s["dong"], s["lot"])].add(s["xy"])
            self.road_xy[(s["road"], s["road_no"])].add(s["xy"])
            if i >= 0:
                self.lot_fp[(s["dong"], s["lot"])].add(i)
                self.road_fp[(s["road"], s["road_no"])].add(i)
                self.store_fp[i].append(s)
        for i, f in enumerate(self.fp):
            key = sources.osm_road_key(f["tags"])
            if key:
                self.road_fp[key].add(i)

    def anchors(self, row):
        a = set(self.lot_fp.get((row["dong"], row["lot"]), ()))
        if row["road"]:
            a |= self.road_fp.get((row["road"], row["road_no"]), set())
        return a

    def _claim(self, r, i, kind, detail=""):
        self.fp_of[r] = i
        self.kind_of[r] = kind
        self.rows_of[i].append((r, kind, detail))

    # ------------------------------------------------------------------ passes
    def run(self):
        rows = self.rows
        groups = defaultdict(list)
        for r, row in enumerate(rows):
            if row["main"]:
                groups[(row["dong"], row["lot"])].append(r)
        # 1. one register building on the lot, located: take the located footprint whose area fits best
        for key, rs in groups.items():
            if len(rs) != 1:
                continue
            r = rs[0]
            a = self.anchors(rows[r])
            if not a:
                continue
            a = sorted(a, key=lambda i: _area_cost(self.area[i], rows[r]["footprint_m2"]))
            self._claim(r, a[0], "address")
        claimed = set(self.rows_of)
        # 1b. located, but the point misses every footprint by more than NEAR_M: accept the nearest free footprint
        #     within WIDE_M when its area agrees with the register
        for key, rs in groups.items():
            if len(rs) != 1 or rs[0] in self.fp_of:
                continue
            row = rows[rs[0]]
            pts = set(self.lot_xy.get(key, ())) | (set(self.road_xy.get((row["road"], row["road_no"]), ())) if row["road"] else set())
            best, best_d = -1, WIDE_M
            for p in pts:
                for i in self.tree.query(shapely.Point(p).buffer(WIDE_M), predicate="intersects"):
                    i = int(i)
                    if i in claimed or row["footprint_m2"] <= 0:
                        continue
                    if not (0.7 <= self.area[i] / row["footprint_m2"] <= 1.45):
                        continue
                    d = self.polys[i].distance(shapely.Point(p))
                    if d < best_d:
                        best, best_d = i, d
            if best >= 0:
                self._claim(rs[0], best, "address", f"nearest free footprint, {best_d:.0f} m from the address point")
                claimed.add(best)
        # 2. several register buildings on one lot: pair rows and footprints by name, then by area
        for key, rs in groups.items():
            if len(rs) == 1:
                continue
            a = set()
            for r in rs:
                a |= self.anchors(rows[r])
            if not a:
                continue
            a = sorted(a)
            centre = self.cent[a].mean(axis=0)
            site = max((rows[r].get("site_m2", 0.0) for r in rs), default=0.0)
            total = sum(rows[r]["footprint_m2"] for r in rs)
            radius = float(np.clip(0.9 * np.sqrt(max(site, total * 4.0, 900.0)), 40.0, 420.0))
            near = self.tree.query(shapely.Point(centre).buffer(radius), predicate="intersects")
            cand = sorted(set(a) | {int(i) for i in near if int(i) not in claimed})
            cost = np.zeros((len(rs), len(cand)))
            areas = [rows[r]["footprint_m2"] for r in rs]
            biggest = float(self.area[cand].max())
            for u, r in enumerate(rs):
                # some registers repeat the area of the whole complex on every building: that is not evidence
                reg_area = rows[r]["footprint_m2"]
                if reg_area > 2.5 * biggest or (reg_area > 0 and areas.count(reg_area) >= 3):
                    reg_area = 0.0
                for v, i in enumerate(cand):
                    c = _area_cost(self.area[i], reg_area)
                    c += 0.02 * np.hypot(*(self.cent[i] - centre)) / max(radius, 1.0)
                    if i not in a:
                        c += 0.15
                    c += _name_score(rows[r]["name"], self.fp[i]["tags"].get("name", ""))
                    c += _facility_penalty(rows[r], self.fp[i]["tags"].get("name", ""))
                    cost[u, v] = c
            uu, vv = linear_sum_assignment(cost)
            for u, v in zip(uu, vv):
                if cost[u, v] < np.log(AREA_HI) + 0.2:
                    self._claim(rs[u], cand[v], "address_group", f"{len(rs)} register buildings on the lot")
                    claimed.add(cand[v])
            # rows left over on a located lot share the located footprint when it is far larger than they are
            for u, r in enumerate(rs):
                if r in self.fp_of:
                    continue
                best = min(a, key=lambda i: _area_cost(self.area[i], rows[r]["footprint_m2"]))
                # only onto a footprint that already has its own register building: a small annex must not
                # become the description of a tower nobody else claimed
                if best in self.rows_of and self.area[best] > 1.5 * max(rows[r]["footprint_m2"], 1.0):
                    self._claim(r, best, "address_group", "shares a merged footprint")
        # 3. road-number interpolation for rows that are still unlocated
        self._interpolate()
        return self

    def _interpolate(self):
        rows = self.rows
        located = defaultdict(list)               # (road, parity) -> [(number, x, y)]
        for (road, no), fps in self.road_fp.items():
            if not road or not no[0]:
                continue
            xy = self.cent[sorted(fps)].mean(axis=0)
            located[(road, no[0] % 2)].append((no[0], xy[0], xy[1]))
        for r, i in self.fp_of.items():
            row = rows[r]
            if row["road"] and row["road_no"][0]:
                located[(row["road"], row["road_no"][0] % 2)].append((row["road_no"][0], *self.cent[i]))
        located = {k: np.array(sorted(set(v))) for k, v in located.items()}
        claimed = set(self.rows_of)
        todo = [r for r, row in enumerate(rows) if row["main"] and r not in self.fp_of and row["road"] and row["road_no"][0]]
        todo.sort(key=lambda r: -rows[r]["footprint_m2"])
        for r in todo:
            row = rows[r]
            n = row["road_no"][0]
            pts = located.get((row["road"], n % 2))
            if pts is None or len(pts) < 2:
                continue
            lo = pts[pts[:, 0] < n]
            hi = pts[pts[:, 0] > n]
            same = pts[pts[:, 0] == n]
            if len(same):
                p, gap = same[:, 1:].mean(axis=0), 0
            elif len(lo) and len(hi) and hi[0, 0] - lo[-1, 0] <= 2 * INTERP_GAP:
                a, b = lo[-1], hi[0]
                t = (n - a[0]) / (b[0] - a[0])
                p, gap = a[1:] + t * (b[1:] - a[1:]), int(b[0] - a[0])
            else:
                side = lo[-2:] if len(lo) >= 2 else hi[:2] if len(hi) >= 2 else None
                if side is None or side[1, 0] == side[0, 0]:
                    continue
                edge = side[-1] if len(lo) >= 2 else side[0]
                if abs(n - edge[0]) > INTERP_GAP // 2:
                    continue
                step = (side[1, 1:] - side[0, 1:]) / (side[1, 0] - side[0, 0])
                if np.hypot(*step) > 16.0:                      # numbers advance about 10 m each; reject wild fits
                    continue
                p, gap = edge[1:] + step * (n - edge[0]), int(abs(n - edge[0])) * 2
            near = self.tree.query(shapely.Point(p).buffer(INTERP_MAX_M), predicate="intersects")
            best, best_cost = -1, 9.0
            for i in near:
                i = int(i)
                if i in claimed:
                    continue
                ratio = self.area[i] / max(row["footprint_m2"], 1.0)
                if row["footprint_m2"] > 0 and not (AREA_LO <= ratio <= AREA_HI):
                    continue
                c = np.hypot(*(self.cent[i] - p)) / 14.0 + 2.0 * _area_cost(self.area[i], row["footprint_m2"])
                if c < best_cost:
                    best, best_cost = i, c
            if best >= 0 and best_cost < 2.6:
                self._claim(r, best, "interpolated", f"between located numbers, gap {gap}")
                claimed.add(best)
                located[(row["road"], n % 2)] = np.array(sorted(set(map(tuple, pts)) | {(n, *self.cent[best])}))

    # ------------------------------------------------------------------ results
    def primary(self, i):
        """The register row that describes footprint i: the tallest / largest of the rows matched to it."""
        cands = self.rows_of.get(i)
        if not cands:
            return None
        return max(cands, key=lambda c: (self.rows[c[0]]["floors"], self.rows[c[0]]["gfa_m2"]))

    def unmatched_rows(self):
        return [r for r, row in enumerate(self.rows) if row["main"] and r not in self.fp_of]
