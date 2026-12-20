"""금천구 장면 레이어: what the building layer does not hold. Written in the building layer's tile format
(output/scene_geumcheon: tiles/lod0, lod1, far, info, trees, manifest.json), so web/seoul-buildings.js streams and
picks it like one more district. Terrain, roads, buildings and the heritage layer are not touched.

    rail        경부선·수도권 전철 1호선의 지상 선로 (OSM railway=rail, not in a tunnel): ballast bed, rails, catenary
                masts; station platforms with canopies (OSM platform outlines). 7호선·경부고속선·시흥연결선 are
                underground and 신안산선 is not open (2026-12): none of them is built.
    heritage    서울 호암산성: 한우물 (OSM pond outline; 22 x 12 m in the official description), 석구상, a site
                marker. The rampart itself is NOT built: no open source gives the line of the surviving ~300 m.
                호압사 경내 석탑·범종, 시흥동 은행나무(보호수)·시흥행궁터 표지, 순흥안씨 양도공파 묘역 봉분.
    trails      등산로·서울둘레길·호암늘솔길 데크, 안양천·도림천 자전거길과 둑길, 보행 육교 (OSM highway=path /
                steps / cycleway / named or park footways / bridges), draped on the terrain.
    grounds     운동시설 (OSM leisure=pitch) as ground surfaces.
    furniture   버스정류장 쉘터, 지하철 출입구, 송전탑과 송전선, 안내판, 정상석 at their OSM positions.
    forest      호암산·삼성산 산림: tree rows for the instancer (tiles/trees), from the land-cover tree class
                (ESA WorldCover 2021) thinned by slope and height, more conifers in the 잣나무 산림욕장 area.

What is data and what is not, per feature (shown when it is clicked): 'position' says where the place comes from
(OSM node / outline, or an estimate), 'note' says which dimensions are published values and which are the model's.
Heights of rails, platforms and bridge decks are model values (the terrain, smoothed), not survey data.

Frame while building: x = E - tile corner, y = N - tile corner, z above the datum (as sbg.mesh / sbg.glb).
"""
import json
import math
from collections import defaultdict

import numpy as np
import rasterio
import shapely
import shapely.affinity
from scipy.spatial import cKDTree

from stg.config import E0, N0, ROOT
from stg.coords import lonlat_to_tm

from . import glb, sources
from .config import B
from .landmarks import _strip
from .mesh import Soup, lin, rect_ring, triangulate
from .terrain import Ground

OUT = ROOT / "output" / "scene_geumcheon"
TILE = float(B["tile_size_m"])
FAR = float(B["lod"]["far_tile_m"])
RAW = ROOT / "data" / "raw" / "buildings" / "osm"
MARGIN = 250.0                      # how far outside the district paths are followed and rail heights are read (boundary continuity)

BALLAST, BED_TOP, RAIL, MAST = (0.42, 0.40, 0.38), (0.50, 0.48, 0.45), (0.30, 0.28, 0.27), (0.46, 0.48, 0.50)
PLATFORM, CANOPY = (0.72, 0.71, 0.69), (0.60, 0.63, 0.66)
GRANITE, GRANITE_DARK, WATER = (0.72, 0.70, 0.66), (0.56, 0.54, 0.51), (0.16, 0.26, 0.24)
EARTH, DECK, STEP, CYCLE, WALK = (0.52, 0.44, 0.34), (0.56, 0.42, 0.29), (0.60, 0.59, 0.57), (0.36, 0.37, 0.39), (0.62, 0.58, 0.52)
GRASS, GINKGO, BARK, BRONZE = (0.36, 0.48, 0.26), (0.50, 0.60, 0.22), (0.36, 0.28, 0.22), (0.30, 0.34, 0.30)


# ---------------------------------------------------------------------------------------------- inputs
def _tm(geometry):
    a = np.array([(q["lon"], q["lat"]) for q in geometry])
    e, n = lonlat_to_tm(a[:, 0], a[:, 1])
    return np.column_stack([e, n])


def _load(name):
    return json.loads((RAW / name).read_text(encoding="utf-8"))["elements"]


def _seoul():
    """Outline of Seoul: the union of the terrain project's district outlines (data/raw/osm/seoul_districts.json)."""
    from shapely.ops import polygonize, unary_union
    data = json.loads((ROOT / "data" / "raw" / "osm" / "seoul_districts.json").read_text(encoding="utf-8"))
    polys = []
    for el in data["elements"]:
        lines = [shapely.LineString(_tm(m["geometry"])) for m in el.get("members", []) if len(m.get("geometry", [])) > 1]
        if lines:
            polys += list(polygonize(unary_union(lines)))
    return unary_union(polys)


def _key(p):
    return (round(float(p[0]), 1), round(float(p[1]), 1))


class Scene:
    """All features of the layer, each with its geometry in EPSG:5186 and its info record."""

    def __init__(self):
        self.ground = Ground()
        self.district = sources.district_polygon()
        self.near = self.district.buffer(MARGIN).intersection(_seoul().buffer(2.0))    # the terrain ends at the city boundary
        shapely.prepare(self.near)
        shapely.prepare(self.district)
        road = np.load(ROOT / "data" / "roads" / "tiles" / "model.npz")
        self.road_xy, self.road_tan = road["xy"], road["tan"]
        self.road_tree = cKDTree(self.road_xy)
        self.items = []                    # {id, kind, anchor (x, y), geom, info, ...}
        self.counts = defaultdict(int)
        self._rail()
        self._context()

    def z(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        return self.ground.at(xy[:, 0], xy[:, 1])

    def add(self, kind, geom, info, **more):
        self.counts[kind] += 1
        item = dict(id=f"GCS-{kind.upper()}-{self.counts[kind]:04d}", kind=kind, geom=geom, info=info, **more)
        self.items.append(item)
        return item

    @staticmethod
    def info(name, category, position, note, **more):
        return dict(name=name, category=category, district="금천구", scene=True, position=position, note=note, **more)

    # ------------------------------------------------------------------ rail
    def _rail(self):
        tracks, platforms = [], []
        for el in _load("geumcheon_rail.json"):
            t = el.get("tags", {})
            if el["type"] != "way" or len(el.get("geometry", [])) < 2:
                continue
            xy = _tm(el["geometry"])
            if t.get("railway") == "platform" or t.get("public_transport") == "platform":
                if len(xy) >= 4 and np.allclose(xy[0], xy[-1]):
                    poly = shapely.Polygon(xy).buffer(0)
                    if poly.geom_type == "Polygon" and poly.area > 60 and self.district.buffer(30.0).contains(poly.centroid):
                        platforms.append((el["id"], t, poly))
                continue
            if t.get("railway") not in ("rail", "subway", "light_rail"):
                continue
            try:
                layer = int(t.get("layer", "0"))
            except ValueError:
                layer = 0
            if t.get("tunnel") not in (None, "no") or layer < 0 or t.get("bridge") not in (None, "no") or layer > 0:
                continue                                    # underground lines and viaducts (2호선) are not this layer's
            line = shapely.LineString(xy)
            if not self.near.intersects(line):
                continue
            line = line.intersection(self.near)
            for part in shapely.get_parts(line):
                if part.geom_type == "LineString" and part.length > 8.0:
                    tracks.append((el["id"], t, part))
        self.track_lines = [ln for _, _, ln in tracks]
        self.track_tree = shapely.STRtree(self.track_lines) if tracks else None
        for wid, t, line in tracks:
            line = line.segmentize(10.0)
            xy = np.asarray(line.coords)
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
            zg = self.z(xy)
            k = max(1, min(15, len(xy) // 2))
            pad = np.pad(zg, k, mode="edge")
            smooth = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
            zr = np.maximum(smooth, zg + 0.30) + 0.17       # top of rail
            pad = np.pad(zr, 2, mode="edge")
            zr = np.maximum(np.convolve(pad, np.ones(5) / 5.0, mode="valid"), zg + 0.42)
            name = t.get("name") or {"yard": "차량기지·유치선", "siding": "측선", "crossover": "건넘선", "spur": "인입선"}.get(t.get("service"), "선로")
            main = t.get("name") == "경부선" and t.get("usage") == "main"
            # heights come from the whole stretch (MARGIN beyond the district); the geometry stops at the district
            # boundary, where the neighbouring district's own rail layer (구로구: output/rail_guro) takes over
            own = line.intersection(self.district.buffer(1.0))
            pieces = [g for g in shapely.get_parts(own) if g.geom_type == "LineString" and g.length > 2.0]
            for piece in pieces:
                self.add("rail", piece, self.info(
                    f"{name} 선로" if not name.endswith("선로") else name, "철도 선로 (지상)",
                    f"OSM way/{wid} (railway={t.get('railway')})",
                    "선로 위치는 OSM 도형. 경부선 본선은 수도권 전철 1호선과 선로를 함께 쓴다. 레일 높이는 지형을 약 300 m 구간으로 "
                    "평활한 모형값(실측 종단 아님), 궤간 1,435 mm·도상 폭 3.8 m는 표준 치수, 전철주 간격 50 m와 위치는 추정.",
                    osm=f"way/{wid}", height_source="model"), s=s, zr=zr, main=main, line=line)
        stations = {}
        for el in _load("geumcheon_rail.json"):
            t = el.get("tags", {})
            if el["type"] == "node" and t.get("railway") in ("station", "halt") and t.get("name"):
                stations[(t["name"], t.get("operator", ""))] = _tm([el])[0]
        for wid, t, poly in platforms:
            c = np.asarray(poly.centroid.coords[0])
            near = min(stations.items(), key=lambda kv: np.hypot(*(kv[1] - c)), default=None)
            sname = near[0][0] if near and np.hypot(*(near[1] - c)) < 250 else ""
            self.add("platform", poly, self.info(
                f"{sname}역 승강장" + (f" {t['ref']}번" if t.get("ref") else ""), "철도 승강장",
                f"OSM way/{wid} (railway=platform)",
                "승강장 외곽은 OSM 도형. 승강장 높이(레일 위 1.1 m, 전동차용 고상홈 표준)와 지붕(전 구간, 높이 3.4 m), 기둥 간격은 추정.",
                osm=f"way/{wid}", area_m2=round(poly.area, 1)))

    # ------------------------------------------------------------------ context (heritage, trails, furniture)
    def _context(self):
        els = _load("geumcheon_context.json")
        by_id = {(el["type"], el["id"]): el for el in els}
        I = self.info

        def node_xy(nid):
            return _tm([by_id[("node", nid)]])[0]

        # ---- 서울 호암산성
        pond = by_id.get(("way", 652934808))
        if pond:
            poly = shapely.Polygon(_tm(pond["geometry"])).buffer(0)
            self.add("pond", poly, I("한우물 (서울 호암산성 제1우물지)", "사적 · 석축 연못",
                                     "OSM way/652934808 (natural=water, 243 ㎡)",
                                     "서울 호암산성(사적, 1991년 지정 당시 '한우물 및 주변 산성지')의 석축 연못. 공식 설명의 크기는 "
                                     "동서 22 m × 남북 12 m로 OSM 외곽(243 ㎡)과 맞는다. 지형 메시를 파내지 않으므로 수면과 갓돌을 주변 지반의 가장 높은 곳 위에 수평으로 둔다(실제보다 높을 수 있음). 석축 높이·갓돌 폭은 추정.",
                                     heritage="서울 호암산성 (사적)", status="현존", area_m2=round(poly.area, 1)))
        if ("node", 13615939170) in by_id:
            self.add("stonedog", shapely.Point(node_xy(13615939170)), I(
                "석구상 (石狗像)", "석조물 (현존)", "OSM node/13615939170",
                "한우물 동북쪽 약 50 m에 있는 돌개 상. 길이 1.7 m, 폭 0.9 m, 높이 1.0 m는 공개 자료의 치수이고, 형태(몸통·머리 덩어리)와 "
                "바라보는 방향(북쪽)은 추정.", heritage="서울 호암산성 (사적) 권역", status="현존"))
        if ("node", 8573225768) in by_id:
            self.add("marker", shapely.Point(node_xy(8573225768)), I(
                "서울 호암산성 (사적) 안내 표지", "유적 표지 · 성벽은 만들지 않음", "OSM node/8573225768 (historic=ruins)",
                "통일신라 때 쌓은 테뫼식 석축 산성. 둘레는 자료에 따라 1,250 m 또는 1,547 m(금천구청)이고 약 300 m 구간에 성의 흔적이 "
                "남아 있다. 남은 성벽의 위치를 주는 공개 도형 자료가 없어 성벽은 만들지 않았다(존재하지 않는 구간을 지어내지 않기 위함). "
                "제2우물지·건물지는 2022~2025년 발굴 조사 구역으로 위치 자료가 없다. 이 표지는 위치 표시용 모형이다.",
                heritage="서울 호암산성 (사적)", status="성벽 미구현 (자료 없음)"), board=True)
        # ---- 순흥안씨 양도공파 묘역 (mapped tomb outlines)
        for wid in (1151212139, 1151212140):
            if ("way", wid) in by_id:
                poly = shapely.Polygon(_tm(by_id[("way", wid)]["geometry"])).buffer(0)
                self.add("tomb", poly, I("순흥안씨 양도공파 묘역 봉분", "시도유형문화유산 · 묘역 (현존)", f"OSM way/{wid} (historic=tomb)",
                                         "서울특별시 유형문화유산. 봉분의 위치·범위는 OSM 도형, 봉분의 높이와 형태는 추정. 석물은 만들지 않았다.",
                                         heritage="순흥안씨 양도공파 묘역", status="현존"))
        # ---- 시흥동 은행나무 (보호수) and 시흥행궁터
        if ("node", 4894644043) in by_id:
            p = node_xy(4894644043)
            self.add("ginkgo", shapely.Point(p), I(
                "시흥동 은행나무 (보호수)", "보호수 · 수령 약 830년 (현존)", "OSM node/4894644043 (natural=tree)",
                "시흥행궁길의 은행나무. 금천구 자료는 수령 약 830년의 은행나무와 보호수 세 그루('은행나무 삼형제')를 소개한다. "
                "OSM에 찍힌 한 그루만 그 위치에 세웠고 나머지 두 그루는 위치 자료가 없어 만들지 않았다. 나무의 크기와 형태는 추정.",
                heritage="시흥동 역사문화길", status="현존 (3그루 중 1그루만 위치 자료 있음)"))
            self.add("marker", shapely.Point(p + np.array([1.2, -3.2])), I(
                "시흥행궁터 표지 (위치 추정)", "터 표지 · 건물은 만들지 않음", "추정 위치: 은행나무(OSM node/4894644043) 옆",
                "시흥행궁은 1794년(정조 18) 무렵 능행길에 지은 행궁으로 현재 건물이 남아 있지 않다. 금천구의 2017년 연구는 자리를 "
                "은행나무 인근으로 추정할 뿐이어서 행궁 건물은 복원하지 않았다. 역사문화길의 다른 지점(단군전터, 삼층석탑, 시흥향교터, "
                "강희맹 살던 곳: 독산로32나길 36)은 좌표 자료가 없어 모형에 넣지 않고 문서에만 적었다. 표지의 위치는 추정이다.",
                heritage="시흥행궁터", status="터만 남음 (건물 미복원)"))      # on the tree's traffic island: no board beside it
        # ---- 호압사 경내 (positions estimated from the mapped halls)
        self.add("pagoda", shapely.Point(193413.0, 539235.0), I(
            "호압사 석탑 (위치·형식 추정)", "석탑 (추정 모형)", "추정 위치: 약사전으로 본 전각(OSM way/1140665435) 앞마당",
            "주불전 앞마당의 다층 석탑. 위치·층수(팔각 9층)·크기는 사진 기억에 기댄 추정이며 확인된 도면이나 좌표가 아니다.",
            heritage="호압사 (전통사찰)", status="추정 모형"))
        self.add("bell", shapely.Point(193415.2, 539218.5), I(
            "호압사 범종 (추정)", "범종 (추정 모형)", "추정 위치: 범종각으로 본 전각(OSM way/1150123025) 안",
            "범종각 안의 종. 크기는 추정.", heritage="호압사 (전통사찰)", status="추정 모형"))

        # ---- peaks, information boards
        for el in els:
            t = el.get("tags", {})
            if el["type"] != "node":
                continue
            p = _tm([el])[0]
            if not self.near.contains(shapely.Point(p)):
                continue
            if t.get("natural") == "peak" and t.get("name"):
                self.add("summit", shapely.Point(p), I(f"{t['name']} 정상석", "산 정상 표지", f"OSM node/{el['id']} (natural=peak)",
                                                       f"봉우리 위치는 OSM. 표고 {t.get('ele', '?')} m는 OSM 태그 값이고 모형의 높이는 지형 자료를 따른다. 표지석 형태는 추정."))
            elif t.get("tourism") == "information" and t.get("name") and t.get("information") in ("map", "board", "guidepost"):
                self.add("board", shapely.Point(p), I(t["name"], "안내판", f"OSM node/{el['id']} (tourism=information)",
                                                      "위치는 OSM, 안내판의 크기와 방향은 추정."))
            elif t.get("highway") == "bus_stop" and self.district.buffer(40).contains(shapely.Point(p)):
                self.add("busstop", shapely.Point(p), I((t.get("name") or "버스정류장") + " 정류장", "버스정류장",
                                                         f"OSM node/{el['id']} (highway=bus_stop)",
                                                         "위치는 OSM. 쉘터의 형태·크기와 방향(가까운 도로에 나란히)은 추정이며, 쉘터가 없는 정류장일 수 있다."))
            elif t.get("railway") == "subway_entrance":
                self.add("entrance", shapely.Point(p), I(f"지하철 출입구 {t.get('ref', '')}".strip(), "지하철 출입구",
                                                          f"OSM node/{el['id']} (railway=subway_entrance)",
                                                          "위치는 OSM. 캐노피의 형태·크기와 방향(가까운 도로에 나란히)은 추정."))
            elif t.get("power") == "tower":
                self.add("pylon", shapely.Point(p), I("송전탑", "송전 시설", f"OSM node/{el['id']} (power=tower)",
                                                      "위치는 OSM, 높이 30 m와 형태는 추정."))
        # ---- power lines, pitches, paths
        nodes_on_bridge = set()
        ways = []
        for el in els:
            t = el.get("tags", {})
            if el["type"] != "way" or len(el.get("geometry", [])) < 2:
                continue
            xy = _tm(el["geometry"])
            if t.get("power") == "line":
                line = shapely.LineString(xy)
                for part in self._inside(line):
                    self.add("powerline", part, I("송전선", "송전 시설", f"OSM way/{el['id']} (power=line)", "선로 위치는 OSM, 전선 높이는 추정."))
                continue
            if t.get("leisure") == "pitch" and len(xy) >= 4 and np.allclose(xy[0], xy[-1]):
                poly = shapely.Polygon(xy).buffer(0)
                if poly.geom_type == "Polygon" and 40 < poly.area < 30000 and self.near.intersects(poly):
                    sport = t.get("sport", "")
                    self.add("pitch", poly, I(t.get("name") or {"soccer": "축구장", "baseball": "야구장", "tennis": "테니스장", "basketball": "농구장",
                                                                  "badminton": "배드민턴장", "gateball": "게이트볼장", "skating": "인라인스케이트장"}.get(sport, "운동시설"),
                                              "운동시설", f"OSM way/{el['id']} (leisure=pitch)", "범위는 OSM 도형, 바닥 색은 종목에 따른 일반형.",
                                              area_m2=round(poly.area, 1)), sport=sport)
                continue
            hw = t.get("highway")
            if hw in ("path", "footway", "steps", "cycleway", "track", "pedestrian"):
                ways.append((el, t, xy))
                if t.get("bridge") not in (None, "no"):
                    nodes_on_bridge.update((_key(xy[0]), _key(xy[-1])))
        self.park = self._green_polygons()
        water = [shapely.LineString(_tm(el["geometry"])) for el in els
                 if el["type"] == "way" and el.get("tags", {}).get("waterway") in ("river", "stream") and len(el.get("geometry", [])) > 1]
        river = shapely.unary_union(water).buffer(140.0) if water else shapely.Polygon()
        shapely.prepare(river)
        deck_z = {}
        chosen = []
        for el, t, xy in ways:
            line = shapely.LineString(xy)
            if not self.near.intersects(line):
                continue
            hw, name = t["highway"], t.get("name", "")
            bridge = t.get("bridge") not in (None, "no")
            if t.get("tunnel") not in (None, "no") or t.get("indoor") == "yes" or t.get("level", "0").startswith("-"):
                continue
            boardwalk = t.get("bridge") == "boardwalk" or t.get("surface") == "wood" or "늘솔" in name
            if hw == "path" or hw == "steps" or hw == "track":
                style = "deck" if boardwalk else "steps" if hw == "steps" else "earth"
            elif hw == "cycleway":
                if not (bridge or river.intersects(line) or "천" in name):
                    continue                                 # on-street cycle lanes belong to the road model
                style = "cycle"
            else:                                            # footway / pedestrian: sidewalks are the road model's
                in_green = self.park is not None and self.park.intersects(line)
                if not (bridge or name or in_green or river.intersects(line)):
                    continue
                if hw == "pedestrian" and not (bridge or in_green or river.intersects(line)):
                    continue
                style = "deck" if boardwalk else "walk"
            chosen.append((el, t, xy, style, bridge and not boardwalk))
        for el, t, xy, style, bridge in chosen:              # deck heights of the bridges first (stairs lean on them)
            if bridge and style != "steps":
                zg = self.z(xy)
                lift = 5.2 if (_key(xy[0]) in nodes_on_bridge and _key(xy[-1]) in nodes_on_bridge
                               and any(tt["highway"] == "steps" and (_key(a[0]) in (_key(xy[0]), _key(xy[-1])) or _key(a[-1]) in (_key(xy[0]), _key(xy[-1])))
                                       for _, tt, a, _, _ in chosen)) else 0.35
                z0, z1 = zg[0] + lift, zg[-1] + lift
                deck_z[_key(xy[0])], deck_z[_key(xy[-1])] = z0, z1
        names = {"earth": "등산로", "steps": "계단", "deck": "데크길", "cycle": "자전거길", "walk": "산책로"}
        for el, t, xy, style, bridge in chosen:
            name = t.get("name") or names[style]
            kind = "bridge" if bridge else "trail"
            ends = (deck_z.get(_key(xy[0])), deck_z.get(_key(xy[-1])))
            note = ("보행 교량·육교. 위치는 OSM, 상판 높이는 양 끝 지반(계단이 붙은 육교는 지반 + 5.2 m)을 이은 모형값, 폭과 교각은 추정."
                    if bridge else "노선은 OSM 도형을 지형 위에 얹은 것. 폭과 바닥 재질(흙길·데크·포장)은 종류에 따른 일반형.")
            whole = shapely.LineString(xy)
            if bridge and not self.near.contains(whole):
                continue
            for part in ([whole] if bridge else self._inside(whole)):
                self.add(kind, part, I(name, {"earth": "등산로", "steps": "계단", "deck": "데크 탐방로", "cycle": "자전거도로",
                                                              "walk": "보행로"}[style] + (" (교량)" if bridge else ""),
                                                       f"OSM way/{el['id']} (highway={t['highway']})", note, osm=f"way/{el['id']}"),
                         style=style, ends=ends)

    def _inside(self, line):
        """The parts of a line that lie in the layer's area."""
        g = line.intersection(self.near)
        return [p for p in shapely.get_parts(g) if p.geom_type == "LineString" and p.length > 1.0]

    def _green_polygons(self):
        """Parks and woods (OSM, the district's grounds file) as one geometry: footways inside them are park paths."""
        polys = []
        for el in _load("geumcheon_grounds.json"):
            t = el.get("tags", {})
            if el["type"] == "way" and len(el.get("geometry", [])) >= 4 and (
                    t.get("leisure") in ("park", "garden") or t.get("natural") == "wood" or t.get("landuse") == "forest"):
                xy = _tm(el["geometry"])
                if np.allclose(xy[0], xy[-1]):
                    p = shapely.Polygon(xy).buffer(0)
                    if not p.is_empty:
                        polys.append(p)
        self.planted = shapely.unary_union([p for p in polys]) if polys else None      # where sbg.grounds plants or may plant
        g = shapely.unary_union(polys) if polys else None
        if g is not None:
            shapely.prepare(g)
        return g


# ---------------------------------------------------------------------------------------------- mesh helpers
def _ngon(c, r, n=8, rot=0.0):
    a = rot + 2 * np.pi * np.arange(n) / n
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def _prism(soups, ring, z0, z1, colour, fid, top=None):
    for s in soups:
        s.walls("plain", ring, z0, z1, colour, fid)
        s.quads("plain", np.column_stack([ring, np.full(len(ring), z1)])[None], None, colour if top is None else top, fid) \
            if len(ring) == 4 else s.cap("plain", shapely.Polygon(ring), z1, colour if top is None else top, fid)


def _rings_strip(soups, c, radii, heights, colour, fid, n=8):
    """Surface of revolution through rings (radius, height); a radius of 0 closes it in a point."""
    rows = [np.column_stack([_ngon(c, max(r, 1e-3), n), np.full(n, h)]) for r, h in zip(radii, heights)]
    for s in soups:
        for a, b in zip(rows[:-1], rows[1:]):
            _strip(s, "plain", a, b, colour, fid)


def _samples(line, step):
    """Points along a line every ~step m with unit left normals."""
    xy = np.asarray(line.segmentize(step).coords)
    if len(xy) < 2:
        return None, None
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    return xy, np.column_stack([-d[:, 1], d[:, 0]])


def _ribbon(soup, pts_l, pts_r, colour, fid):
    """Quads between a left and a right row of 3D points (faces up)."""
    if len(pts_l) < 2:
        return
    pos = np.stack([pts_r[:-1], pts_r[1:], pts_l[1:], pts_l[:-1]], axis=1)
    tri = np.concatenate([pos[:, [0, 1, 2]], pos[:, [0, 2, 3]]])
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if (area > 1e-5).any():
        soup.tris("plain", tri[area > 1e-5], None, colour, fid)


def _box(soups, centre, size, z0, yaw, colour, fid, top=None):
    for s in soups:
        s.box("plain", centre, size, z0, yaw, colour, fid, top)


# ---------------------------------------------------------------------------------------------- builders
class Builder:
    """Writes the features that fall on one tile into (lod0, lod1, far) soups. Coordinates are shifted by the tile
    corner on the way in: every helper below takes EPSG:5186 and subtracts self.o."""

    def __init__(self, scene, e, n):
        self.sc, self.o = scene, np.array([e, n])
        self.box = shapely.box(e, n, e + TILE, n + TILE)
        self.soups = (Soup(), Soup(), Soup())
        self.features, self.info = [], {}

    def fid(self, item):
        self.features.append(item["id"])
        self.info[item["id"]] = item["info"]
        return len(self.features) - 1

    def L(self, xy):
        return np.asarray(xy, float) - self.o

    def inside(self, p):
        return self.o[0] <= p[0] < self.o[0] + TILE and self.o[1] <= p[1] < self.o[1] + TILE

    def clip(self, line):
        g = line.intersection(self.box)
        return [p for p in shapely.get_parts(g) if p.geom_type == "LineString" and p.length > 0.5]

    # ---- rail
    def rail(self, item):
        parts = self.clip(item["geom"])
        if not parts:
            return
        fid = self.fid(item)
        lod0, lod1, far = self.soups
        sc = self.sc
        for part in parts:
            xy, nrm = _samples(part, 10.0)
            if xy is None:
                continue
            s = np.array([item["line"].project(shapely.Point(p)) for p in xy])
            zr = np.interp(s, item["s"], item["zr"])
            zt = zr - 0.17

            def row(off, z):
                return np.column_stack([self.L(xy + nrm * off), z])

            zl = np.minimum(sc.z(xy + nrm * 1.9), zt - 0.35) - 0.1
            zrr = np.minimum(sc.z(xy - nrm * 1.9), zt - 0.35) - 0.1
            for soup in (lod0, lod1):
                _ribbon(soup, row(1.9, zl), row(1.3, zt), lin(BALLAST), fid)
                _ribbon(soup, row(1.3, zt), row(-1.3, zt), lin(BED_TOP), fid)
                _ribbon(soup, row(-1.3, zt), row(-1.9, zrr), lin(BALLAST), fid)
            _ribbon(far, row(1.6, zt), row(-1.6, zt), lin(BED_TOP) * 0.9, fid)
            for side in (0.7175, -0.7175):                   # the two rails: head and both faces
                a, b = side + 0.035, side - 0.035
                _ribbon(lod0, row(a, zr), row(b, zr), lin(RAIL), fid)
                _ribbon(lod0, row(a, zt), row(a, zr), lin(RAIL) * 0.8, fid)
                _ribbon(lod0, row(b, zr), row(b, zt), lin(RAIL) * 0.8, fid)
            if item["main"]:                                 # catenary masts where no other track is in the way
                for d in np.arange(25.0 - (s[0] % 50.0), part.length, 50.0):
                    p = np.asarray(part.interpolate(float(d)).coords[0])
                    q = np.asarray(part.interpolate(float(min(d + 1.0, part.length))).coords[0])
                    t = q - p
                    if np.hypot(*t) < 1e-6:
                        continue
                    t /= np.hypot(*t)
                    left = np.array([-t[1], t[0]])
                    for sign in (-1.0, 1.0):
                        at = p + sign * 2.9 * left
                        if sc.track_tree is not None and len(sc.track_tree.query(shapely.Point(at).buffer(2.3), predicate="intersects")):
                            continue
                        z0 = float(sc.z(at)[0]) - 0.2
                        zrail = float(np.interp(item["line"].project(shapely.Point(p)), item["s"], item["zr"]))
                        yaw = math.atan2(t[1], t[0])
                        _box((lod0, lod1), self.L(at), (0.3, 0.3, zrail + 7.4 - z0), z0, yaw, lin(MAST), fid)
                        _box((lod0,), self.L(at - sign * 1.5 * left), (0.12, 3.2, 0.12), zrail + 6.4, yaw, lin(MAST), fid)
                        break

    def platform(self, item):
        poly = item["geom"]
        if not self.inside(poly.centroid.coords[0]):
            return
        fid = self.fid(item)
        lod0, lod1, far = self.soups
        zg = self.sc.z(np.asarray(poly.exterior.coords))
        top = float(np.median(zg)) + 0.45 + 1.1
        local = shapely.affinity.translate(shapely.geometry.polygon.orient(poly), -self.o[0], -self.o[1])
        ring = np.asarray(local.exterior.coords)[:-1]
        for s in self.soups:
            s.walls("plain" if s is not far else "far", ring, float(zg.min()) - 0.3, top, lin(PLATFORM) * 0.85, fid)
            s.cap("plain" if s is not far else "far", local, top, lin(PLATFORM), fid)
        roof = local.buffer(-0.3)
        if roof.geom_type == "Polygon" and roof.area > 30:
            rr = np.asarray(shapely.geometry.polygon.orient(roof).exterior.coords)[:-1]
            zc = top + 3.4
            for s in self.soups:
                m = "plain" if s is not far else "far"
                s.walls(m, rr, zc, zc + 0.25, lin(CANOPY), fid)
                s.cap(m, roof, zc + 0.25, lin(CANOPY), fid)
                s.cap(m, roof, zc, lin(CANOPY) * 0.7, fid, down=True)
            c = np.asarray(roof.minimum_rotated_rectangle.exterior.coords)[:4]
            e0, e1 = c[1] - c[0], c[2] - c[1]
            long_v = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
            ll = float(np.hypot(*long_v))
            u = long_v / ll
            centre = c.mean(axis=0)
            for d in np.arange(-ll / 2 + 4.0, ll / 2 - 3.0, 9.0):
                at = centre + u * d
                if roof.contains(shapely.Point(at)):
                    _box((lod0,), at, (0.3, 0.3, 3.4), top, math.atan2(u[1], u[0]), lin(MAST), fid)

    # ---- heritage and props
    def pond(self, item):
        poly = item["geom"]
        if not self.inside(poly.centroid.coords[0]):
            return
        fid = self.fid(item)
        local = shapely.affinity.translate(shapely.geometry.polygon.orient(poly), -self.o[0], -self.o[1])
        outer = shapely.geometry.polygon.orient(local.buffer(0.7, join_style="mitre"))
        zg = self.sc.z(np.asarray(poly.buffer(0.7).segmentize(2.0).exterior.coords))
        z0, top = float(zg.min()), float(zg.max()) + 0.45     # a level basin: rim and water clear the highest ground around it,
        water = top - 0.37                                    # because the terrain mesh is not cut out for the pond
        for s in self.soups:
            m = "plain" if s is not self.soups[2] else "far"
            s.walls(m, np.asarray(outer.exterior.coords)[:-1], z0 - 0.4, top, lin(GRANITE_DARK), fid)
            s.cap(m, outer.difference(local), top, lin(GRANITE), fid)
            s.walls(m, np.asarray(local.exterior.coords)[:-1][::-1], water - 0.3, top, lin(GRANITE_DARK) * 0.9, fid)
            s.cap(m, local, water, lin(WATER), fid)

    def point_item(self, item):
        p = np.asarray(item["geom"].coords[0])
        if not self.inside(p):
            return
        fid = self.fid(item)
        lod0, lod1, far = self.soups
        near, c = (lod0, lod1), self.L(p)
        z = float(self.sc.z(p)[0])
        kind = item["kind"]
        if kind == "stonedog":                               # 1.7 x 0.9 x 1.0 m: plinth, body, head (facing north)
            _box(near, c, (1.9, 1.1, 0.2), z - 0.1, np.pi / 2, lin(GRANITE_DARK), fid)
            _box(near, c + [0, -0.15], (1.3, 0.8, 0.55), z + 0.1, np.pi / 2, lin(GRANITE), fid)
            _box(near, c + [0, 0.55], (0.5, 0.6, 0.9), z + 0.1, np.pi / 2, lin(GRANITE) * 1.05, fid)
        elif kind == "marker":
            _box(near, c, (1.0, 0.7, 0.25), z - 0.1, 0.0, lin(GRANITE_DARK), fid)
            _box(near, c, (0.55, 0.28, 1.35), z + 0.15, 0.0, lin(GRANITE), fid)
            if item.get("board"):
                for dx in (-0.75, 0.75):
                    _box((lod0,), c + [2.0 + dx, 0.0], (0.08, 0.08, 1.7), z - 0.1, 0.0, lin((0.30, 0.24, 0.18)), fid)
                _box((lod0,), c + [2.0, 0.0], (1.6, 0.06, 0.9), z + 0.7, 0.0, lin((0.84, 0.80, 0.70)), fid)
        elif kind == "board":
            yaw = self.road_yaw(p)
            for d in (-0.6, 0.6):
                _box((lod0,), c + d * np.array([math.cos(yaw), math.sin(yaw)]), (0.08, 0.08, 1.8), z - 0.1, yaw, lin((0.30, 0.24, 0.18)), fid)
            _box((lod0,), c, (1.3, 0.06, 0.9), z + 0.8, yaw, lin((0.82, 0.78, 0.66)), fid)
        elif kind == "summit":
            _box(near, c, (0.9, 0.6, 0.3), z - 0.1, 0.0, lin(GRANITE_DARK), fid)
            _box(near, c, (0.5, 0.3, 1.2), z + 0.2, 0.0, lin(GRANITE), fid)
        elif kind == "pagoda":                               # two square bases, nine octagonal storeys with roof plates, finial
            _box(near, c, (2.6, 2.6, 0.45), z - 0.15, 0.0, lin(GRANITE_DARK), fid)
            _box(near, c, (1.9, 1.9, 0.5), z + 0.3, 0.0, lin(GRANITE), fid)
            zz, r = z + 0.8, 0.62
            for k in range(9):
                h = 0.52 - 0.02 * k
                _prism(near, _ngon(c, r, 8, np.pi / 8), zz, zz + h, lin(GRANITE), fid)
                _prism(near, _ngon(c, r * 1.75, 8, np.pi / 8), zz + h, zz + h + 0.12, lin(GRANITE_DARK), fid)
                zz, r = zz + h + 0.12, r * 0.92
            _rings_strip(near, c, [0.16, 0.22, 0.0], [zz, zz + 0.35, zz + 0.9], lin(GRANITE_DARK), fid)
            _box((far,), c, (1.6, 1.6, zz + 0.6 - z), z, 0.0, lin(GRANITE), fid)
        elif kind == "bell":
            _rings_strip(near, c, [0.56, 0.52, 0.42, 0.0], [z + 1.2, z + 2.2, z + 2.5, z + 2.62], lin(BRONZE), fid)
        elif kind == "ginkgo":
            _prism(near, _ngon(c, 0.9, 8), z - 0.3, z + 6.0, lin(BARK), fid)
            _rings_strip(self.soups, c, [3.5, 7.5, 8.0, 5.2, 0.0], [z + 4.5, z + 8.0, z + 12.5, z + 17.0, z + 20.0], lin(GINKGO), fid, 10)
        elif kind == "busstop":
            yaw, out = self.road_side(p)
            u = np.array([math.cos(yaw), math.sin(yaw)])
            cc = c + out * 0.9
            ring = rect_ring(cc, 3.8, 1.6, yaw)
            lod0.walls("plain", ring, z + 2.45, z + 2.6, lin((0.30, 0.32, 0.34)), fid)
            lod0.quads("plain", np.column_stack([ring, np.full(4, z + 2.6)])[None], None, lin((0.42, 0.44, 0.46)), fid)
            lod0.quads("plain", np.column_stack([ring[::-1], np.full(4, z + 2.45)])[None], None, lin((0.70, 0.70, 0.70)), fid)
            _box((lod0,), cc + out * 0.72, (3.6, 0.06, 2.0), z + 0.3, yaw, lin((0.56, 0.66, 0.72)), fid)
            for d in (-1.75, 1.75):
                _box((lod0,), cc + u * d + out * 0.72, (0.1, 0.1, 2.5), z - 0.05, yaw, lin((0.30, 0.32, 0.34)), fid)
            _box((lod0,), c + u * 2.4 + out * 0.2, (0.12, 0.12, 2.6), z - 0.05, yaw, lin((0.30, 0.32, 0.34)), fid)
            _box((lod0,), c + u * 2.4 + out * 0.2, (0.5, 0.08, 0.5), z + 2.1, yaw, lin((0.12, 0.36, 0.70)), fid)
        elif kind == "entrance":
            yaw, out = self.road_side(p)
            cc = c + out * 1.2
            ring = rect_ring(cc, 5.6, 2.6, yaw)
            lod0.walls("plain", ring, z, z + 0.9, lin((0.62, 0.62, 0.60)), fid)
            lod0.walls("plain", ring, z + 0.9, z + 2.5, lin((0.50, 0.62, 0.68)), fid)
            _prism((lod0,), rect_ring(cc, 6.0, 3.0, yaw), z + 2.5, z + 2.75, lin((0.36, 0.38, 0.40)), fid)
            _box((lod0,), cc + np.array([math.cos(yaw), math.sin(yaw)]) * 3.3, (0.14, 0.14, 3.2), z, yaw, lin((0.90, 0.72, 0.10)), fid)
        elif kind == "pylon":
            yaw = item.get("yaw", 0.0)
            base = rect_ring(c, 7.0, 7.0, yaw)
            mid = rect_ring(c, 1.8, 1.8, yaw)
            for s in self.soups:
                m = "plain" if s is not far else "far"
                _strip(s, m, np.column_stack([base, np.full(4, z - 0.3)]), np.column_stack([mid, np.full(4, z + 22.0)]), lin((0.62, 0.64, 0.66)), fid)
                s.walls(m, rect_ring(c, 1.4, 1.4, yaw), z + 22.0, z + 30.0, lin((0.62, 0.64, 0.66)), fid)
            for h, w in ((20.0, 11.0), (24.0, 9.0), (28.0, 7.0)):
                _box(near, c, (w, 0.35, 0.35), z + h, yaw + np.pi / 2, lin((0.58, 0.60, 0.62)), fid)

    def road_yaw(self, p):
        k = self.sc.road_tree.query(p)[1]
        t = self.sc.road_tan[k]
        return float(math.atan2(t[1], t[0]))

    def road_side(self, p):
        """(yaw of the nearest road, unit vector pointing from that road towards p)."""
        d, k = self.sc.road_tree.query(p)
        t = self.sc.road_tan[k]
        out = np.asarray(p) - self.sc.road_xy[k]
        left = np.array([-t[1], t[0]])
        side = left if float(out @ left) >= 0 else -left
        return float(math.atan2(t[1], t[0])), side

    def tomb(self, item):
        poly = item["geom"]
        c = np.asarray(poly.centroid.coords[0])
        if not self.inside(c):
            return
        fid = self.fid(item)
        r = float(np.clip(np.sqrt(poly.area / np.pi), 1.5, 4.5))
        z = float(self.sc.z(c)[0]) - 0.1
        _rings_strip(self.soups, self.L(c), [r, 0.9 * r, 0.68 * r, 0.38 * r, 0.0],
                     [z, z + 0.24 * r, z + 0.40 * r, z + 0.48 * r, z + 0.5 * r], lin(GRASS), fid, 12)

    def pitch(self, item):
        poly = item["geom"]
        if not self.inside(poly.centroid.coords[0]):
            return
        fid = self.fid(item)
        colour = {"soccer": (0.30, 0.50, 0.28), "baseball": (0.34, 0.50, 0.28), "tennis": (0.30, 0.46, 0.60), "basketball": (0.68, 0.44, 0.32),
                  "badminton": (0.32, 0.52, 0.44), "skating": (0.60, 0.60, 0.62), "gateball": (0.44, 0.56, 0.34)}.get(item.get("sport"), (0.52, 0.60, 0.44))
        tri = triangulate(poly.segmentize(12.0))
        if not len(tri):
            return
        z = self.sc.z(tri.reshape(-1, 2)).reshape(-1, 3) + 0.14
        pos = np.dstack([tri - self.o, z])
        for s in self.soups[:2]:
            s.tris("plain", pos, None, lin(colour), fid)

    # ---- trails and bridges
    def trail(self, item):
        parts = self.clip(item["geom"])
        if not parts:
            return
        fid = self.fid(item)
        lod0, lod1, far = self.soups
        style = item["style"]
        width, colour, lift, wide = {"earth": (1.3, EARTH, 0.28, False), "steps": (1.6, STEP, 0.30, False), "deck": (2.0, DECK, 0.55, True),
                                     "cycle": (3.2, CYCLE, 0.16, True), "walk": (2.2, WALK, 0.16, False)}[style]
        for part in parts:
            xy, nrm = _samples(part, 4.0 if style in ("earth", "steps", "deck") else 8.0)
            if xy is None:
                continue
            L, R = xy + nrm * width / 2, xy - nrm * width / 2
            zl, zr = self.sc.z(L) + lift, self.sc.z(R) + lift
            if style == "deck":                              # a level deck across the slope, on a skirt
                zl = zr = np.maximum(zl, zr)
            pl, pr = np.column_stack([self.L(L), zl]), np.column_stack([self.L(R), zr])
            for s in ((lod0, lod1) if wide else (lod0,)):
                _ribbon(s, pl, pr, lin(colour), fid)
            if style == "deck":
                gl, gr = np.column_stack([self.L(L), self.sc.z(L) - 0.1]), np.column_stack([self.L(R), self.sc.z(R) - 0.1])
                _ribbon(lod0, gl, pl, lin(colour) * 0.7, fid)
                _ribbon(lod0, pr, gr, lin(colour) * 0.7, fid)
            if style == "cycle":                             # centre line
                cl, cr = xy + nrm * 0.06, xy - nrm * 0.06
                z = self.sc.z(xy) + lift + 0.03
                _ribbon(lod0, np.column_stack([self.L(cl), z]), np.column_stack([self.L(cr), z]), lin((0.86, 0.86, 0.84)), fid)

    def bridge(self, item):
        line = item["geom"]
        parts = self.clip(line)
        if not parts:
            return
        fid = self.fid(item)
        lod0, lod1, far = self.soups
        xy0 = np.asarray(line.coords)
        z_end = [item["ends"][0] if item["ends"][0] is not None else float(self.sc.z(xy0[0])[0]) + 0.35,
                 item["ends"][1] if item["ends"][1] is not None else float(self.sc.z(xy0[-1])[0]) + 0.35]
        width = 3.6 if item["style"] == "cycle" else 2.6
        colour = STEP if item["style"] == "steps" else (0.58, 0.58, 0.57)
        for part in parts:
            xy, nrm = _samples(part, 6.0)
            if xy is None:
                continue
            s = np.array([line.project(shapely.Point(p)) for p in xy]) / max(line.length, 1e-6)
            z = z_end[0] + (z_end[1] - z_end[0]) * s
            z = np.maximum(z, self.sc.z(xy) + 0.3)
            L, R = self.L(xy + nrm * width / 2), self.L(xy - nrm * width / 2)
            for soup in (lod0, lod1):
                _ribbon(soup, np.column_stack([L, z]), np.column_stack([R, z]), lin(colour), fid)
                _ribbon(soup, np.column_stack([R, z - 0.5]), np.column_stack([L, z - 0.5]), lin(colour) * 0.6, fid)
                _ribbon(soup, np.column_stack([L, z - 0.5]), np.column_stack([L, z + 1.1]), lin((0.44, 0.46, 0.48)), fid)
                _ribbon(soup, np.column_stack([R, z + 1.1]), np.column_stack([R, z - 0.5]), lin((0.44, 0.46, 0.48)), fid)
            _ribbon(far, np.column_stack([L, z]), np.column_stack([R, z]), lin(colour), fid)
            for k in range(2, len(xy) - 2, 3):               # piers where the deck is clear of the ground
                g = float(self.sc.z(xy[k])[0])
                if z[k] - g > 2.5:
                    _box((lod0, lod1), self.L(xy[k]), (0.9, 0.9, z[k] - 0.5 - g + 0.3), g - 0.3, 0.0, lin((0.60, 0.60, 0.59)), fid)

    def powerline(self, item):
        parts = self.clip(item["geom"])
        if not parts:
            return
        fid = self.fid(item)
        for part in parts:
            xy, nrm = _samples(part, 30.0)
            if xy is None:
                continue
            z = self.sc.z(xy) + 26.0
            for off in (-4.5, 0.0, 4.5):
                a, b = xy + nrm * (off + 0.08), xy + nrm * (off - 0.08)
                for s in self.soups[:2]:
                    _ribbon(s, np.column_stack([self.L(a), z]), np.column_stack([self.L(b), z]), lin((0.20, 0.20, 0.21)), fid)

    def run(self):
        dispatch = {"rail": self.rail, "platform": self.platform, "pond": self.pond, "tomb": self.tomb, "pitch": self.pitch,
                    "trail": self.trail, "bridge": self.bridge, "powerline": self.powerline}
        for item in self.sc.items:
            if not item["geom"].intersects(self.box):
                continue
            dispatch.get(item["kind"], self.point_item)(item)
        return self


# ---------------------------------------------------------------------------------------------- forest
class Forest:
    """Tree rows of the mountain forest (the instancer's format, sbg.grounds.FIELDS)."""

    def __init__(self, scene, building_polys):
        self.sc = scene
        meta = json.loads((ROOT / "data" / "processed" / "master_meta.json").read_text(encoding="utf-8"))
        self.e0, self.n1, self.d = meta["extent"]["e_min"], meta["extent"]["n_max"], meta["spacing_m"]
        with rasterio.open(ROOT / "data" / "processed" / "master_landcover.tif") as src:
            cover = src.read(1) == 10                        # ESA WorldCover class 10: tree cover
        from scipy import ndimage
        self.core = ndimage.binary_erosion(cover, iterations=1)      # drops street-tree pixels inside the town
        gy, gx = np.gradient(scene.ground.h.astype(np.float64), self.d)
        self.slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        self.buildings = shapely.STRtree(building_polys) if len(building_polys) else None
        self.bpolys = building_polys
        self.pine_grove = shapely.Point(193230.0, 538880.0).buffer(230.0)      # 잣나무 산림욕장 일대 (추정 범위)
        self.clear = None

    def clearings(self, geoms):
        """No forest tree stands on these (paths, the pond, monuments, the temple precinct)."""
        self.clear = shapely.STRtree(geoms) if len(geoms) else None

    def _cell(self, e, n):
        c = np.clip(((e - self.e0) / self.d).astype(int), 0, self.core.shape[1] - 1)
        r = np.clip(((self.n1 - n) / self.d).astype(int), 0, self.core.shape[0] - 1)
        return r, c

    def rows(self, e, n, spacing=8.5):
        sc = self.sc
        rng = np.random.default_rng(int(e) * 9176 + int(n) + 5)
        g = np.arange(spacing / 2, TILE, spacing)
        gx, gy = np.meshgrid(g, g)
        px = e + gx.ravel() + rng.uniform(-0.4, 0.4, gx.size) * spacing
        py = n + gy.ravel() + rng.uniform(-0.4, 0.4, gx.size) * spacing
        r, c = self._cell(px, py)
        ok = self.core[r, c]
        if not ok.any():
            return np.zeros((0, 8), np.float32)
        px, py, r, c = px[ok], py[ok], r[ok], c[ok]
        ok = shapely.contains_xy(sc.district, px, py)
        if sc.planted is not None:
            ok &= ~shapely.contains_xy(sc.planted, px, py)   # parks and mapped woods: sbg.grounds plants them
        z = sc.ground.at(px, py)
        slope = self.slope[r, c]
        keep = np.clip(1.15 - slope / 45.0, 0.35, 1.0) * np.where(z > 330.0, 0.6, 1.0)      # steep rock and the summit ridge are thin
        ok &= rng.random(len(px)) < keep
        px, py, z, slope = px[ok], py[ok], z[ok], slope[ok]
        if self.buildings is not None and len(px):
            pts = shapely.points(np.column_stack([px, py]))
            hit = self.buildings.query(shapely.buffer(pts, 4.0), predicate="intersects")[0]
            free = np.ones(len(px), bool)
            free[np.unique(hit)] = False
            px, py, z, slope = px[free], py[free], z[free], slope[free]
        if self.clear is not None and len(px):
            hit = self.clear.query(shapely.points(np.column_stack([px, py])), predicate="within")[0]
            free = np.ones(len(px), bool)
            free[np.unique(hit)] = False
            px, py, z, slope = px[free], py[free], z[free], slope[free]
        k = len(px)
        if not k:
            return np.zeros((0, 8), np.float32)
        grove = shapely.contains_xy(self.pine_grove, px, py)
        conifer = rng.random(k) < np.where(grove, 0.85, np.where(z > 250.0, 0.38, 0.16))
        height = np.where(conifer, rng.uniform(10.0, 18.0, k), rng.uniform(8.0, 15.0, k)) * np.where(z > 330.0, 0.75, 1.0)
        radius = np.where(conifer, height * rng.uniform(0.15, 0.21, k), height * rng.uniform(0.26, 0.36, k))
        colour = np.where(conifer, 6 + rng.integers(2, size=k), rng.integers(6, size=k))
        return np.column_stack([px - E0, z - 0.25, -(py - N0), height, radius, colour, rng.uniform(0, 2 * np.pi, k),
                                np.ones(k)]).astype(np.float32)


# ---------------------------------------------------------------------------------------------- export
def _pad(soup, material):
    """A tile file must exist for every listed tile: an empty soup gets one tiny triangle below the ground."""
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


def build(only=None, verbose=True):
    """Write the whole layer. only: (e0, n0, e1, n1) limits the tiles (a test area). Returns the summary."""
    from .grounds import FIELDS, PALETTE
    scene = Scene()
    polys, precinct = [], []
    try:
        from . import db
        rows = db.buildings(db.connect())
        polys = [b["poly"] for b in rows]
        temple = [b["poly"] for b in rows if str(b["geometry_type"]) == "landmark:temple"]
        if temple:
            precinct = [shapely.unary_union(temple).convex_hull.buffer(4.0)]
    except Exception as err:                                  # the forest then ignores buildings
        print("  no building database:", err)
    forest = Forest(scene, np.asarray(polys, dtype=object))
    reach = {"trail": 2.4, "bridge": 3.0, "rail": 4.0, "pond": 8.0, "tomb": 3.0, "pitch": 2.0, "platform": 2.0, "powerline": 0.0}
    forest.clearings(precinct + [it["geom"].buffer(reach.get(it["kind"], 5.0)) for it in scene.items if reach.get(it["kind"], 5.0) > 0])
    for it in scene.items:                                   # pylons turn across their line
        if it["kind"] == "pylon":
            p = it["geom"]
            lines = [o["geom"] for o in scene.items if o["kind"] == "powerline" and o["geom"].distance(p) < 15.0]
            if lines:
                d = lines[0].project(p)
                a, b = lines[0].interpolate(max(d - 5, 0)).coords[0], lines[0].interpolate(min(d + 5, lines[0].length)).coords[0]
                it["yaw"] = math.atan2(b[1] - a[1], b[0] - a[0])
    x0, y0, x1, y1 = scene.near.bounds
    materials = glb.material_table({})
    for sub in ("lod0", "lod1", "far", "info", "collision", "trees"):
        (OUT / "tiles" / sub).mkdir(parents=True, exist_ok=True)
    version = json.dumps(sorted(scene.counts.items()))
    tiles, far_soups, far_children, far_top = [], defaultdict(Soup), defaultdict(list), defaultdict(float)
    totals = defaultdict(int)
    for e in np.arange(x0 // TILE * TILE, x1, TILE):
        for n in np.arange(y0 // TILE * TILE, y1, TILE):
            if not scene.near.intersects(shapely.box(e, n, e + TILE, n + TILE)):
                continue
            if only and not (only[0] <= e < only[2] and only[1] <= n < only[3]):
                continue
            b = Builder(scene, e, n).run()
            rows = forest.rows(e, n)
            if not b.features and not len(rows):
                continue
            tid = f"E{int(round(e / 100.0)):04d}_N{int(round(n / 100.0)):04d}"
            z_lo, z_hi = _z_range(b.soups)
            if len(rows):
                z_lo = min(z_lo, float(rows[:, 1].min())) if b.features else float(rows[:, 1].min())
                z_hi = max(z_hi, float((rows[:, 1] + rows[:, 3]).max()))
            tris, sizes = [], []
            for lod in (0, 1):
                _pad(b.soups[lod], "plain")
                t, nb = glb.write(OUT / "tiles" / f"lod{lod}" / f"{tid}.glb", b.soups[lod].arrays(), (e - E0, n - N0), materials,
                                  "../../textures/", f"SCN_{tid}_lod{lod}", {"tile": tid, "lod": lod, "features": b.features, "data_version": version})
                tris.append(t)
                sizes.append(nb)
            (OUT / "tiles" / "info" / f"{tid}.json").write_text(json.dumps(b.info, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
            (OUT / "tiles" / "collision" / f"{tid}.json").write_text("[]", encoding="utf-8")
            fe, fn = e // FAR * FAR, n // FAR * FAR
            fid = f"F{int(fe / 1000):d}_{int(fn / 1000):d}"
            _merge(far_soups[fid], b.soups[2], e - fe, n - fn)
            far_children[fid].append(tid)
            far_top[fid] = max(far_top[fid], z_hi)
            tile = {"id": tid, "x": e - E0, "z": -(n + TILE - N0), "far": fid, "count": len(b.features), "h_min": round(z_lo, 1),
                    "h_max": round(z_hi, 1), "lods": [0, 1], "triangles": tris, "bytes": sizes, "districts": ["금천구"]}
            if len(rows):
                (OUT / "tiles" / "trees" / f"{tid}.bin").write_bytes(rows.astype("<f4").tobytes())
                tile["trees"] = len(rows)
                totals["trees"] += len(rows)
            tiles.append(tile)
            totals["features"] += len(b.features)
            totals["lod0_triangles"] += tris[0]
            totals["lod1_triangles"] += tris[1]
            totals["bytes"] += sum(sizes)
            if verbose:
                print(f"  {tid}: {len(b.features)} features, lod0 {tris[0]} / lod1 {tris[1]} triangles, {len(rows)} trees", flush=True)
    far_tiles = []
    for fid, soup in sorted(far_soups.items()):
        fe, fn = (int(v) * 1000.0 for v in fid[1:].split("_"))
        _pad(soup, "far")
        t, nb = glb.write(OUT / "tiles" / "far" / f"{fid}.glb", soup.arrays(), (fe - E0, fn - N0), materials, "../../textures/",
                          f"SCN_{fid}", {"tile": fid, "lod": "far", "data_version": version})
        far_tiles.append({"id": fid, "x": fe - E0, "z": -(fn + FAR - N0), "children": far_children[fid], "buildings": 0,
                          "triangles": t, "bytes": nb, "h_max": round(far_top[fid], 1)})
        totals["far_triangles"] += t
    if only:
        return dict(totals, tiles=len(tiles), note="test area: manifest not rewritten")
    manifest = {
        "name": "SEOUL DIGITAL TWIN - 금천구 장면 레이어", "version": B["version"], "data_version": version, "district": "금천구",
        "world_frame": "x = easting - origin, y = height (m), z = -(northing - origin); origin as in the terrain manifest",
        "tile_size_m": TILE, "far_tile_size_m": FAR, "lod_distances_m": B["lod"]["distances_m"],
        "far_distance_m": B["lod"]["far_distance_m"], "max_distance_m": 12000,
        "tiles_path": "tiles/", "textures_path": "textures/", "materials": materials, "tiles": tiles, "far_tiles": far_tiles,
        "trees": {"path": "tiles/trees/", "stride": len(FIELDS), "fields": FIELDS, "palette": PALETTE, "max_distance_m": 1100,
                  "note": "Mountain forest from the land-cover tree class; positions are a thinned jittered grid, not mapped trees."},
        "features": dict(scene.counts),
        "attribution": ["© OpenStreetMap contributors (ODbL) - rail, platforms, paths, bridges, pitches, stops, heritage positions",
                        "ESA WorldCover 10 m 2021 v200 (CC BY 4.0) - tree cover of the mountain forest"],
        "note": "Positions are mapped (OSM) unless a feature says 'estimated'. Rail, platform and deck heights are model values.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    summary = dict(totals, tiles=len(tiles), far_tiles=len(far_tiles), features_by_kind=dict(scene.counts))
    listing = [{"id": it["id"], "kind": it["kind"], **{k: it["info"].get(k) for k in ("name", "category", "position", "status", "heritage")}}
               for it in scene.items if it["kind"] in ("pond", "stonedog", "marker", "tomb", "ginkgo", "pagoda", "bell", "platform", "summit")]
    (OUT / "reports" / "scene.json").write_text(json.dumps({"summary": summary, "named_features": listing}, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
