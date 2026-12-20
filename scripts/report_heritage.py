"""Write docs/heritage/INVENTORY.md (every registry item) and docs/heritage/VALIDATION.md from the build outputs.

Run after build_heritage.py and validate_heritage.py:  python -I scripts/report_heritage.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg.config import ROOT  # noqa: E402
from shg.config import H, OUT  # noqa: E402

DOCS = ROOT / "docs" / "heritage"
STATUS_KO = {"modelled": "모델", "marker_only": "위치만", "no_location": "좌표 없음"}
PERIOD_KO = {p["id"]: p["ko"] for p in H["registry"]["periods"]}
PERIOD_KO["unknown"] = "미상"


def esc(t):
    return str(t if t is not None else "").replace("|", "\\|").replace("\n", " ")


def inventory(reg):
    cats = H["registry"]["categories"]
    items = reg["items"]
    lines = ["# 서울 역사문화유산 목록 (자동 생성)", "",
             f"`scripts/report_heritage.py`가 `output/heritage/registry.json`에서 만든다. 생성 {reg['generated']}.", "",
             "출처: 국가유산청 open API(이름·종목·시대·공식 좌표·면적), OpenStreetMap(도형). "
             "'모델' = 3D 모델 있음, '위치만' = 공식 좌표에 핀만, '좌표 없음' = 공식 기록에 좌표가 없음.", ""]
    total = Counter(i["model"]["status"] for i in items)
    lines += [f"전체 {len(items)}건 — " + ", ".join(f"{STATUS_KO[k]} {v}" for k, v in total.items()), "",
              "| 분류 | 전체 | 모델 | 위치만 | 좌표 없음 |", "|---|---:|---:|---:|---:|"]
    for c, name in cats.items():
        sub = [i for i in items if i["category"] == c]
        cc = Counter(i["model"]["status"] for i in sub)
        lines.append(f"| {c} {name} | {len(sub)} | {cc.get('modelled', 0)} | {cc.get('marker_only', 0)} | {cc.get('no_location', 0)} |")
    for c, name in cats.items():
        sub = [i for i in items if i["category"] == c]
        if not sub:
            continue
        lines += ["", f"## {c}. {name} ({len(sub)}건)", "",
                  "| ID | 명칭 | 종목 | 시대 | 구 | 좌표 (경도, 위도) | 부지 OSM/공식 ㎡ | 상태 | 신뢰도 | 검증 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for i in sub:
            ll = f"{i['lonlat'][0]:.5f}, {i['lonlat'][1]:.5f}" if i["lonlat"] else "—"
            b = i.get("boundary")
            area = f"{b['area_m2']:,.0f} / {b['official_area_m2']:,.0f}" if b and b.get("official_area_m2") else \
                (f"{b['area_m2']:,.0f} / —" if b else "")
            era = esc(i["era_text"]) or PERIOD_KO.get(i["period"], i["period"])
            name = f"[{esc(i['name'])}]({i['source']})"
            if i.get("relocated_from"):
                name += f" (이건: {i['relocated_from']})"
            lines.append(f"| {i['id']} | {name} | {esc(i['designation'])} | {era} | {esc(i['district'])} | {ll} | {area} | "
                         f"{STATUS_KO[i['model']['status']]} | {esc(i['confidence'])} | {esc(i.get('verification'))[:60]} |")
    hist = reg.get("historical", [])
    if hist:
        lines += ["", "## 역사 레이어 (사라진 구조물, 위치만)", "", "| ID | 명칭 | 사라진 시기 | 위치 근거 |", "|---|---|---|---|"]
        for h in hist:
            lines.append(f"| {h['id']} | {esc(h['name'])} | {esc(h['lost'])} | {esc(h['location_source'])} |")
    (DOCS / "INVENTORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validation(val, man, build):
    L = ["# 역사유산 레이어 검증 결과 (자동 생성)", "",
         "`scripts/validate_heritage.py`의 `output/heritage/reports/validation.json`을 요약한다.", ""]
    loc = val["location"]
    L += ["## 1. 위치", "",
          f"모델이 있는 유산 {loc['checked']}건의 공식 좌표를 모델 도형(자기 건물 외곽선 또는 부지 경계)과 비교했다.", "",
          f"- 도형 안: {loc['inside']}건", f"- 10 m 이내: {loc['within_10m']}건", f"- 30 m 넘게 떨어짐: {len(loc['over_30m'])}건", ""]
    if loc["over_30m"]:
        L += ["| ID | 명칭 | 비교 대상 | 거리 m |", "|---|---|---|---:|"]
        L += [f"| {x['id']} | {esc(x['name'])} | {x['against']} | {x['distance_m']} |" for x in loc["over_30m"]]
        L += [""]
    ss = val["site_size"]
    L += ["## 2. 부지 규모 (OSM 경계 ÷ 공식 면적)", "",
          f"공식 면적이 있는 {ss['checked']}건 중 0.6–1.6배 안: {ss['within_0_6_1_6']}건", "",
          "| ID | 명칭 | OSM ㎡ | 공식 ㎡ | 비율 | 경계 출처 |", "|---|---|---:|---:|---:|---|"]
    L += [f"| {x['id']} | {esc(x['name'])} | {x['osm_m2']:,} | {x['official_m2']:,} | {x['ratio']} | {esc(x['source'])} |" for x in ss["detail"]]
    L += ["", "## 3. 유형 구분", "", "| 부재 종류 | 개수 |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in sorted(val["typology"]["feature_kinds"].items(), key=lambda x: -x[1])]
    L += ["", "분류별 지붕 형식 (목조 건축, 날개 단위):", ""]
    for c, r in sorted(val["typology"]["roof_forms_by_category"].items()):
        L.append(f"- {c}: " + ", ".join(f"{k} {v}" for k, v in sorted(r.items(), key=lambda x: -x[1])))
    t = val["terrain"]
    L += ["", "## 4. 지형 정합", "", f"부재 {t['features_checked']}개 중 지면에 닿음 {t['grounded']}개, 떠 있음 {t['floating_count']}개 ({t['rule']}).", ""]
    if t["floating"]:
        L += ["| 타일 | 부재 | 유산 | 틈 m |", "|---|---|---|---:|"] + \
             [f"| {x['tile']} | {esc(x['feature'])} | {x['item']} | {x['gap_m']} |" for x in t["floating"][:30]]
    r = val["roads"]
    L += ["", "## 5. 도로망 정합", ""]
    if "crossed_by_drivable_road" in r:
        L += [f"모델 건물 {r['buildings_checked']}동 중 지상 차도 중심선이 지나가는 건물: {len(r['crossed_by_drivable_road'])}동 ({r['rule']}).", ""]
        if r["crossed_by_drivable_road"]:
            L += ["| OSM | 건물 | 도로 | 등급 |", "|---|---|---|---|"] + \
                 [f"| {x['osm']} | {esc(x['name'])} | {esc(x['road'])} | {x['highway']} |" for x in r["crossed_by_drivable_road"]]
    f = val["files"]
    L += ["", "## 6. 파일", "", f"GLB 오류 {len(f['errors'])}건, 없는 텍스처 {len(f['missing_textures'])}개, 원형(prop) {len(f['props'])}개.", "",
          "| LOD | 타일 | 최대 삼각형 | 평균 | 합계 |", "|---|---:|---:|---:|---:|"]
    L += [f"| {l} | {v['count']} | {v['max_triangles']:,} | {v['mean_triangles']:,} | {v['total']:,} |" for l, v in sorted(f["tiles"].items())]
    b = val["budget"]
    L += ["", "## 7. 성능 예산", "",
          f"가장 붐비는 지점(world x,z = {b['at_world_xz']})에서 웹 LOD 거리로 그려지는 유산 삼각형: **{b['worst_case_triangles']:,}** "
          f"(태블릿 예산 {b['tablet_budget']:,}, {'이내' if b['within_budget'] else '초과'}). {b['note']}", ""]
    L += ["## 8. 현재 / 과거 레이어", "", f"- 현재: {val['layers']['present_day']}", "- 과거(위치 핀만, 형상 없음):"]
    L += [f"  - {h['name']}: {'위치 확인' if h['located'] else '위치 미확인'} ({esc(h['location_source'])})" for h in val["layers"]["historical"]]
    L += ["", "## 9. 추정값 집계", "", "| 값 | 건수 |", "|---|---:|"]
    L += [f"| {esc(k)} | {v} |" for k, v in sorted(val["estimates"].items())]
    L += ["", "## 빌드 요약", "", "```", json.dumps({k: v for k, v in build.items() if k != "site_status"}, ensure_ascii=False, indent=1), "```"]
    (DOCS / "VALIDATION.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    reg = json.loads((OUT / "registry.json").read_text(encoding="utf-8"))
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    inventory(reg)
    vp = OUT / "reports" / "validation.json"
    if vp.exists():
        validation(json.loads(vp.read_text(encoding="utf-8")), man,
                   json.loads((OUT / "reports" / "build_report.json").read_text(encoding="utf-8")))
    print("wrote", DOCS / "INVENTORY.md", DOCS / "VALIDATION.md")


if __name__ == "__main__":
    main()
