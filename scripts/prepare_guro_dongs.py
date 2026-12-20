"""구로구 행정동 경계 16개를 통계청 SGIS 기반 공개 경계에서 꺼내 건물 파이프라인이 읽는 OSM 모양 JSON으로 쓴다.

OSM의 admin_level=8 경계에는 항동이 없다: 항동은 2020-01-01 오류2동에서 나뉜 행정동인데(구로구 동명칭 및
구역획정 조례 제1422호), OSM은 아직 15개 동이다. 그래서 구로구만은 통계청 SGIS 행정동 경계를 가공해 배포하는
vuski/admdongkor ver20261001(CC BY 4.0, 원자료 SGIS 공공누리 제1유형)을 쓴다.

Run: python -I scripts/prepare_guro_dongs.py
In:  data/raw/buildings/admdong/HangJeongDong_ver20261001.geojson  (원본, 고치지 않음)
Out: data/buildings_guro/dongs_sgis.json  ({"elements": [relation, members: outer/inner ways with lon/lat]})
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/buildings/admdong/HangJeongDong_ver20261001.geojson"
OUT = ROOT / "data/buildings_guro/dongs_sgis.json"
SGG = "11530"                     # 구로구

# SGIS 이름(구로1동) -> 행정안전부 행정기관 명칭(구로제1동)
OFFICIAL = {"구로1동": "구로제1동", "구로2동": "구로제2동", "구로3동": "구로제3동", "구로4동": "구로제4동",
            "구로5동": "구로제5동", "고척1동": "고척제1동", "고척2동": "고척제2동", "개봉1동": "개봉제1동",
            "개봉2동": "개봉제2동", "개봉3동": "개봉제3동", "오류1동": "오류제1동", "오류2동": "오류제2동"}


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))
    elements = []
    for k, f in enumerate(data["features"]):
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
    if len(elements) != 16:
        sys.exit(f"expected 16 administrative dongs of 구로구, found {len(elements)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "vuski/admdongkor ver20261001 (https://github.com/vuski/admdongkor), CC BY 4.0; "
                  "원자료 통계청 SGIS 행정동 경계, 공공누리 제1유형(출처표시)",
        "note": "OSM 모양으로 옮긴 사본. 이름은 행정안전부 행정기관 명칭, name:sgis는 원자료 이름.",
        "elements": elements}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(elements)} dongs -> {OUT.relative_to(ROOT)}: " + ", ".join(e["tags"]["name"] for e in elements))


if __name__ == "__main__":
    main()
