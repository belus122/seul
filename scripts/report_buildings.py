"""Urban-structure analysis and the generated reports of the building layer.

Run: python -I scripts/report_buildings.py
  tiles.morphology (database)                         per-tile density, floors and dominant building group
  output/buildings/reports/road_conflicts.json        buildings standing on the modelled roads, for the road pipeline
  output/buildings/reports/tiles.json                 per-tile bookkeeping (counts, files, validation)
  output/buildings/preview/map_*.png                  maps: data confidence, urban structure, building height
  docs/buildings/INVENTORY.md                         per-district and per-tile status (generated, do not edit)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbg import classify, db, sources  # noqa: E402
from sbg.config import B, DB_PATH, DOCS, OUT, TILE  # noqa: E402
from stg.config import ROOT  # noqa: E402

GU = B["district"].get("title", B["district"]["name"])

GROUP_KO = {"A": "A 고층 업무", "B": "B 대규모 공동주택", "C": "C 고밀 상업", "D": "D 일반 주거", "E": "E 공공·특수",
            "M": "혼합", "L": "저밀·녹지"}
GROUP_RGB = {"A": (60, 110, 190), "B": (235, 170, 60), "C": (205, 70, 70), "D": (110, 170, 90), "E": (150, 110, 180),
             "M": (150, 150, 150), "L": (215, 225, 205)}
CONF_RGB = {"A": (40, 110, 60), "B": (70, 130, 200), "C": (230, 150, 40), "D": (200, 60, 60)}


def morphology(bs, district_area):
    """Structure of one tile from its buildings: coverage, floors, floor-area share per group, a label."""
    n = len(bs)
    foot = sum(b["footprint_area"] for b in bs)
    gfa = defaultdict(float)
    for b in bs:
        gfa[classify.GROUP[b["building_category"]]] += b["footprint_area"] * b["above_ground_floors"]
    total = sum(gfa.values()) or 1.0
    share = {g: round(gfa[g] / total, 3) for g in "ABCDE"}
    floors = np.array([b["above_ground_floors"] for b in bs])
    cover = foot / max(district_area, 1.0)
    if n < 15 or cover < 0.03:
        label = "L"
    elif share["A"] >= 0.45 and np.percentile(floors, 90) >= 12:
        label = "A"
    elif share["B"] >= 0.5:
        label = "B"
    elif share["C"] >= 0.4:
        label = "C"
    elif share["D"] >= 0.4:
        label = "D"
    elif share["E"] >= 0.4:
        label = "E"
    else:
        label = "M"
    return {"label": label, "coverage": round(cover, 3), "far": round(total / max(district_area, 1.0), 2),
            "floors_median": int(np.median(floors)), "floors_p90": int(np.percentile(floors, 90)),
            "floors_max": int(floors.max()), "gfa_share": share}


def write_png(path, img):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path, "w", driver="PNG", width=img.shape[2], height=img.shape[1], count=3, dtype="uint8") as d:
            d.write(img)


def maps(builds, tiles_morph, district):
    x0, y0, x1, y1 = district.bounds
    px = 5.0
    w, h = int((x1 - x0) / px) + 20, int((y1 - y0) / px) + 20
    tr = from_origin(x0 - 50, y1 + 50, px, px)
    inside = features.rasterize([(district, 1)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8")

    def blank():
        img = np.zeros((3, h, w), np.uint8) + 236
        img[:, inside == 0] = 200
        return img

    def paint(img, polys, rgb):
        if not polys:
            return
        m = features.rasterize([(p, 1) for p in polys], out_shape=(h, w), transform=tr, fill=0, dtype="uint8", all_touched=True)
        for i in range(3):
            img[i][m == 1] = rgb[i]

    img = blank()
    for k, rgb in CONF_RGB.items():
        paint(img, [b["poly"] for b in builds if b["data_confidence"] == k], rgb)
    write_png(OUT / "preview" / "map_confidence.png", img)
    img = blank()
    import shapely
    for tid, m in tiles_morph.items():
        e, n = int(tid[1:5]) * 100.0, int(tid[7:11]) * 100.0
        cell = shapely.box(e, n, e + TILE, n + TILE).intersection(district)
        if not cell.is_empty:
            paint(img, [cell], tuple(int(c * 0.45 + 255 * 0.55) for c in GROUP_RGB[m["label"]]))
    for g in "ABCDE":
        paint(img, [b["poly"] for b in builds if classify.GROUP[b["building_category"]] == g], GROUP_RGB[g])
    write_png(OUT / "preview" / "map_structure.png", img)
    img = blank()
    for lo, hi, rgb in ((0, 10, (190, 200, 210)), (10, 20, (140, 170, 200)), (20, 40, (90, 130, 190)), (40, 80, (60, 80, 170)),
                        (80, 150, (130, 50, 150)), (150, 999, (210, 40, 60))):
        paint(img, [b["poly"] for b in builds if lo <= b["building_height"] < hi], rgb)
    write_png(OUT / "preview" / "map_height.png", img)


def main():
    con = db.connect()
    builds = db.buildings(con)
    district = sources.district_polygon()
    import shapely
    by_tile = defaultdict(list)
    for b in builds:
        by_tile[b["tile_id"]].append(b)
    morph = {}
    for tid, bs in by_tile.items():
        e, n = int(tid[1:5]) * 100.0, int(tid[7:11]) * 100.0
        area = shapely.box(e, n, e + TILE, n + TILE).intersection(district).area
        morph[tid] = morphology(bs, area)
        con.execute("UPDATE tiles SET morphology = ? WHERE tile_id = ?", (json.dumps(morph[tid], ensure_ascii=False), tid))
    con.commit()
    (OUT / "preview").mkdir(parents=True, exist_ok=True)
    maps(builds, morph, district)

    # road conflicts for the road pipeline
    conflicts = [{"building_id": r["building_id"], "kind": r["kind"], "severity": r["severity"], "easting": r["x"], "northing": r["y"],
                  "tile": r["tile_id"], "detail": r["detail"]}
                 for r in con.execute("SELECT * FROM qa_issues WHERE kind IN ('road_overlap','road_touch','sidewalk_overlap','deck_conflict') ORDER BY kind, building_id")]
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "reports" / "road_conflicts.json").write_text(json.dumps(conflicts, indent=1, ensure_ascii=False), encoding="utf-8")

    tiles = [dict(r) for r in con.execute("SELECT * FROM tiles ORDER BY tile_id")]
    for t in tiles:
        t["districts"] = json.loads(t["districts"])
        t["files"] = json.loads(t["files"]) if t["files"] else None
        t["morphology"] = json.loads(t["morphology"]) if t["morphology"] else None
    (OUT / "reports" / "tiles.json").write_text(json.dumps(tiles, indent=1, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------ INVENTORY.md
    unmatched = Counter(r[0] for r in con.execute("SELECT legal_dong FROM register_unmatched"))
    issues = Counter((r[0], r[1]) for r in con.execute(
        "SELECT b.district_id, q.kind FROM qa_issues q JOIN buildings b ON b.building_id = q.building_id"))
    by_d = defaultdict(list)
    for b in builds:
        by_d[b["district_id"]].append(b)
    L = [f"# {GU} 건물 현황 (자동 생성)", "",
         f"`scripts/report_buildings.py`가 `{DB_PATH.relative_to(ROOT).as_posix()}`에서 만든 문서다. 데이터 버전 {db.get_meta(con, 'data_version')}, "
         f"OSM 기준 시각 {db.get_meta(con, 'osm_timestamp')}.", "",
         "신뢰도: **A** 건축물대장을 주소로 직접 대조한 OSM 도형 · **B** 대장을 단지 단위·도로명 번호 보간으로 대조했거나 OSM 태그의 층수·높이 · "
         "**C** 층수·높이가 추정값인 OSM 도형 · **D** 대장 좌표에 세운 추정 외곽(사각형).", "",
         "## 1. 행정동별", "",
         "| 행정동 | 건물 | A | B | C | D | 실측 층수 비율 | 중앙 층수 | 최고 높이 m | 건축면적 합 ㎡ | 도로 침범(오류) | 도로 접촉(경고) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if B.get("clsm") or B.get("survey2018"):      # districts with more footprint sources (sbg/extra.py): say so up front
        src = Counter(b["source_type"] for b in builds)
        fl = Counter(b["floors_source"] for b in builds)
        note = ["이 구는 외곽 출처가 넷이다(설계 문서 2절). B에는 2018 서울시 건물 조사의 층수와, 대장이 대조된 CLSM 영상 판독 도형이 포함되고, "
                "D는 2018 조사 중심점 또는 대장 좌표에 세운 추정 사각형이다. 아래 표의 '실측 층수'는 대장·OSM 태그만 센다.", "",
                "| 외곽 출처 | 건물 | | 층수 출처 | 건물 |", "|---|---:|---|---|---:|"]
        names = {"osm_footprint": "OSM 도형", "clsm_footprint": "CLSM 영상 판독 도형", "survey_point": "추정 사각형 (2018 조사 중심점·면적)",
                 "register_point": "추정 사각형 (대장 좌표)"}
        fnames = {"register": "건축물대장", "survey_2018": "2018 서울시 건물 조사", "osm_tag": "OSM 태그", "neighbours": "주변 건물 중앙값(추정)",
                  "default": "유형 기본값(추정)", "from_height": "높이에서 환산", "landmark_estimate": "랜드마크 추정값",
                  "landmark_reference": "랜드마크 참고값"}
        a, b_ = src.most_common(), fl.most_common()
        for i in range(max(len(a), len(b_))):
            l = f"| {names.get(a[i][0], a[i][0])} | {a[i][1]} |" if i < len(a) else "| | |"
            r = f" | {fnames.get(b_[i][0], b_[i][0])} | {b_[i][1]} |" if i < len(b_) else " | | |"
            note.append(l + r)
        k = L.index("## 1. 행정동별")
        L[k:k] = note + [""]
    for d in sorted(by_d, key=lambda k: -len(by_d[k])):
        bs = by_d[d]
        c = Counter(b["data_confidence"] for b in bs)
        real = sum(1 for b in bs if b["floors_source"] in ("register", "osm_tag"))
        L.append(f"| {d} | {len(bs)} | {c['A']} | {c['B']} | {c['C']} | {c['D']} | {real / len(bs):.0%} | "
                 f"{int(np.median([b['above_ground_floors'] for b in bs]))} | {max(b['building_height'] for b in bs):.0f} | "
                 f"{sum(b['footprint_area'] for b in bs):,.0f} | {issues[(d, 'road_overlap')]} | {issues[(d, 'road_touch')]} |")
    c = Counter(b["data_confidence"] for b in builds)
    real = sum(1 for b in builds if b["floors_source"] in ("register", "osm_tag"))
    L.append(f"| **합계** | **{len(builds)}** | {c['A']} | {c['B']} | {c['C']} | {c['D']} | {real / len(builds):.0%} | "
             f"{int(np.median([b['above_ground_floors'] for b in builds]))} | {max(b['building_height'] for b in builds):.0f} | "
             f"{sum(b['footprint_area'] for b in builds):,.0f} | {sum(v for (d, k), v in issues.items() if k == 'road_overlap')} | "
             f"{sum(v for (d, k), v in issues.items() if k == 'road_touch')} |")
    L += ["", "## 2. 건물 유형별", "", "| 유형 | 도시 구조 구분 | 건물 | 중앙 층수 | 최고 층수 | 대장 대조 비율 |", "|---|---|---:|---:|---:|---:|"]
    by_c = defaultdict(list)
    for b in builds:
        by_c[b["building_category"]].append(b)
    for cat in sorted(by_c, key=lambda k: -len(by_c[k])):
        bs = by_c[cat]
        L.append(f"| {classify.CATEGORY_KO[cat]} | {GROUP_KO[classify.GROUP[cat]]} | {len(bs)} | "
                 f"{int(np.median([b['above_ground_floors'] for b in bs]))} | {max(b['above_ground_floors'] for b in bs)} | "
                 f"{sum(1 for b in bs if b['usage_source'] == 'register') / len(bs):.0%} |")
    L += ["", "## 3. 건축물대장에는 있으나 도형이 없는 건물 (법정동별)", "",
          "대장 주건축물 가운데 OSM 도형에도, 추정 외곽에도 연결하지 못한 행이다. 위치를 지어내지 않았으므로 3D에는 없다.", "",
          "| 법정동 | 건수 |", "|---|---:|"]
    for d, v in unmatched.most_common():
        L.append(f"| {d} | {v} |")
    L.append(f"| **합계** | **{sum(unmatched.values())}** |")
    reasons = Counter(r[0] for r in con.execute("SELECT reason FROM register_unmatched"))
    L += ["", "| 사유 | 건수 |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in reasons.most_common()]
    L += ["", "## 4. 타일별 (500 m)", "",
          "구조: A 고층 업무 · B 대규모 공동주택 · C 고밀 상업 · D 일반 주거 · E 공공·특수 · M 혼합 · L 저밀·녹지 (연면적 비중 기준, `tiles.morphology`). "
          f"건폐: 타일 안 {GU} 면적 대비 건축면적. 미연결: 좌표는 있으나 도형이 없는 대장 건물 수.", "",
          "| 타일 | 행정동 | 건물 | 생성 | 검증 통과 | 미연결 | 도로 침범 | 구조 | 건폐 | 중앙/최고 층 | lod0 삼각형 | 파일 MB | 상태 |",
          "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for t in tiles:
        m, f = t["morphology"] or {}, t["files"] or {}
        dn = ", ".join(sorted(t["districts"], key=lambda k: -t["districts"][k])[:2])
        L.append(f"| {t['tile_id']} | {dn} | {t['building_count']} | {t['generated_count']} | {t['verified_count']} | {t['missing_count']} | "
                 f"{t['collision_count']} | {m.get('label', '-')} | {m.get('coverage', 0):.0%} | {m.get('floors_median', '-')}/{m.get('floors_max', '-')} | "
                 f"{f.get('lod0', {}).get('triangles', 0):,} | {(t['bytes'] or 0) / 1e6:.1f} | {t['export_status']} |")
    labels = Counter(m["label"] for m in morph.values())
    L += ["", "구조별 타일 수: " + ", ".join(f"{GROUP_KO[k]} {v}" for k, v in labels.most_common()), ""]
    docs = DOCS
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "INVENTORY.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(json.dumps({"tiles": len(tiles), "structure": dict(labels), "road_conflicts": len(conflicts),
                      "register_without_geometry": sum(unmatched.values())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
