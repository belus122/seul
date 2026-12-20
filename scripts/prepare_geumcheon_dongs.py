"""금천구 행정동 경계 10개를 통계청 SGIS 기반 공개 경계에서 꺼내 건물 파이프라인이 읽는 OSM 모양 JSON으로 쓴다.

구로구(scripts/prepare_guro_dongs.py)와 같은 원자료·같은 출력 모양이다: vuski/admdongkor ver20261001
(CC BY 4.0, 원자료 통계청 SGIS 행정동 경계, 공공누리 제1유형). 금천구는 가산동, 독산제1~4동, 시흥제1~5동.

Run: python -I scripts/prepare_geumcheon_dongs.py
In:  data/raw/buildings/admdong/HangJeongDong_ver20261001.geojson  (원본, 고치지 않음)
Out: data/buildings_geumcheon/dongs_sgis.json  ({"elements": [relation, members: outer/inner ways with lon/lat]})
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/buildings/admdong/HangJeongDong_ver20261001.geojson"
OUT = ROOT / "data/buildings_geumcheon/dongs_sgis.json"
SGG = "11545"                     # 금천구

# SGIS 이름(독산1동) -> 행정안전부 행정기관 명칭(독산제1동)
OFFICIAL = {f"{stem}{k}동": f"{stem}제{k}동" for stem, last in (("독산", 4), ("시흥", 5)) for k in range(1, last + 1)}


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))
    elements = []
    for f in data["features"]:
        p = f["properties"]
        if p.get("sgg") != SGG:
            continue
        short = p["adm_nm"].split()[-1]
        polys = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        members = []
        for poly in polys:
            for r, ring in enumerate(poly):
                members.append({"type": "way", "role": "outer" if r == 0 else "inner",
                                "geometry": [{"lon": x, "lat": y} for x, y in ring]})
        elements.append({"type": "relation", "id": int(p["adm_cd2"]), "members": members,
                         "tags": {"name": OFFICIAL.get(short, short), "name:sgis": short, "adm_cd2": p["adm_cd2"],
                                  "adm_cd": p["adm_cd"], "boundary": "administrative", "admin_level": "8"}})
    if len(elements) != 10:
        sys.exit(f"expected 10 administrative dongs of 금천구, found {len(elements)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "vuski/admdongkor ver20261001 (https://github.com/vuski/admdongkor), CC BY 4.0; "
                  "원자료 통계청 SGIS 행정동 경계, 공공누리 제1유형(출처표시)",
        "note": "OSM 모양으로 옮긴 사본. 이름은 행정안전부 행정기관 명칭, name:sgis는 원자료 이름.",
        "elements": elements}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(elements)} dongs -> {OUT.relative_to(ROOT)}: " + ", ".join(e["tags"]["name"] for e in elements))


if __name__ == "__main__":
    main()
