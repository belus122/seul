"""구로구 산업 유산·개발 상태 필드: 건물 DB 옆에 'industrial_heritage' 표를 만들고 보고서를 쓴다.

건물 표(buildings)의 공통 필드는 모든 구가 같아서 건드리지 않고, 구로구만의 필드를 따로 둔다:
    industrial_heritage_id, historical_usage, current_usage, industrial_period, reuse_status, historical_reference
    development_status, status_reference_date, planned_or_existing, construction_status

자료가 말하는 것만 적는다:
    - 옛 구로공단 1단지(한국수출산업공업단지 제1단지, 1967 준공)의 범위는 OSM 외곽 way/302746692(시간 레이어 구역).
      그 안의 건물은 '1단지 산업용지 위의 건물'이라는 사실만 historical_usage에 적는다. 1960~70년대 공장 하나하나의
      도형·용도 자료는 없어서 건물별 옛 용도는 'unknown'이다(과거 공장을 만들어 넣지 않는다).
    - current_usage는 건축물대장 주용도(없으면 OSM 태그)다.
    - industrial_period는 대장 사용승인 연도로 나눈다.
    - reuse_status는 현재 용도와 연도의 조합이다(재건축된 지식산업센터, 산업화 시기 건물로 남은 공장, 지원시설 등).
    - 개발 상태는 시간 레이어(sbg/timeline.py)가 source_reference.development에 남긴 값을 옮긴다.

Run: python -I scripts/report_guro_industrial.py      (B2 다음; --district guro는 필요 없다)
Out: data/buildings_guro/buildings.sqlite 표 industrial_heritage, output/buildings_guro/reports/industrial_heritage.json
"""
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

os.environ["SBG_DISTRICT"] = "guro"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import shapely  # noqa: E402

from sbg.config import B, DB_PATH, OUT  # noqa: E402
from stg.coords import lonlat_to_tm  # noqa: E402

COMPLEX_WAY = 302746692
KI_WORDS = ("지식산업센터", "아파트형공장", "아파트형 공장")


def complex_zone():
    zone = next(z for z in B["time_layers"]["zones"] if z.get("osm_way") == COMPLEX_WAY)
    data = json.loads((Path(__file__).resolve().parents[1] / B["grounds"]["file"]).read_text(encoding="utf-8"))
    el = next(e for e in data["elements"] if e["type"] == "way" and e["id"] == COMPLEX_WAY)
    a = np.array([(q["lon"], q["lat"]) for q in el["geometry"]])
    e, n = lonlat_to_tm(a[:, 0], a[:, 1])
    return shapely.Polygon(np.column_stack([e, n])).buffer(0), zone


def period(year):
    if not year:
        return "unknown"
    if year <= 1979:
        return "export_complex_1967_1979"
    if year <= 1999:
        return "guro_complex_late_1980_1999"
    return "digital_complex_2000_on"


def main():
    poly, zone = complex_zone()
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT building_id, building_name, building_category, building_usage, usage_source, approved_year, "
                       "x, y, source_reference FROM buildings").fetchall()
    out = []
    for bid, name, cat, usage, usrc, year, x, y, ref in rows:
        ref = json.loads(ref or "{}")
        usage = usage or ""
        in_complex = poly.contains(shapely.Point(x, y))
        factory = usrc == "register" and (usage.startswith("공장") or usage.startswith("창고"))
        ki = usage.startswith("공장") and any(w in usage for w in KI_WORDS) or (in_complex and usage.startswith("공장") and cat in ("office", "office_tower"))
        dev = ref.get("development")
        if not (in_complex or factory or dev):
            continue
        if in_complex and ki:
            reuse = "redeveloped_knowledge_industry_centre"
        elif in_complex and factory and year and year <= 1999:
            reuse = "industrial_era_building_in_use"
        elif in_complex and factory:
            reuse = "industrial_use_rebuilt"
        elif in_complex:
            reuse = "support_or_converted_use"
        elif ki:
            reuse = "knowledge_industry_centre_outside_complex"
        elif factory:
            reuse = "industrial_outside_complex"
        else:
            reuse = None
        ih = in_complex or factory
        out.append({
            "building_id": bid, "building_name": name,
            "industrial_heritage_id": f"GR-IH-{bid.split('-', 1)[1]}" if ih else None,
            "historical_usage": ("구로공단 1단지 산업용지 (1967 준공); 건물별 옛 용도 자료 없음" if in_complex else
                                 ("unknown" if ih else None)),
            "current_usage": usage or None,
            "industrial_period": period(year) if ih else None,
            "reuse_status": reuse,
            "historical_reference": zone["reference"] if in_complex else None,
            "in_complex_1": int(in_complex),
            "development_status": dev["status"] if dev else ("existing" if ih else None),
            "status_reference_date": dev.get("status_reference_date") if dev else B["time_layers"]["reference_date"],
            "planned_or_existing": "existing",
            "construction_status": dev["layer"] if dev else "completed",
        })
    cols = list(out[0].keys()) if out else []
    con.execute("DROP TABLE IF EXISTS industrial_heritage")
    con.execute(f"CREATE TABLE industrial_heritage ({', '.join(c + ' TEXT' for c in cols)}, PRIMARY KEY (building_id))")
    con.executemany(f"INSERT INTO industrial_heritage VALUES ({', '.join('?' * len(cols))})", [[r[c] for c in cols] for r in out])
    con.commit()
    inside = [r for r in out if r["in_complex_1"]]
    report = {
        "zone": {"name": zone["name"], "osm": f"way/{COMPLEX_WAY}", "area_m2": round(poly.area), "reference": zone["reference"]},
        "buildings_in_complex_1": len(inside),
        "reuse_status_in_complex_1": dict(Counter(r["reuse_status"] for r in inside).most_common()),
        "industrial_period_in_complex_1": dict(Counter(r["industrial_period"] for r in inside).most_common()),
        "industrial_buildings_outside_complex": sum(1 for r in out if not r["in_complex_1"] and r["industrial_heritage_id"]),
        "development_flagged": sum(1 for r in out if r["development_status"] not in (None, "existing")),
        "note": "옛 공장 건물은 만들지 않았다: 1967~1990년대 공장의 건물별 도형·사진 자료가 공개 자료에 없다. "
                "1단지 범위와 현재 건물의 대장 용도·연도만으로 나눈 값이다.",
        "rows": len(out),
    }
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "reports" / "industrial_heritage.json").write_text(json.dumps(dict(report, buildings=out), ensure_ascii=False, indent=1),
                                                              encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
