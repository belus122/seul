# 서초구 건물 — 기존 프로젝트 분석과 자료 조사

조사·수집일: 2026-12-19. 대상: 서울특별시 서초구 전체(46.71 km², 행정동 18개, 법정동 10개). 상태 구분은 강남구 문서([../DATA_AND_RESEARCH.md](../DATA_AND_RESEARCH.md))와 같다: **확보**(받아서 열어 봄, 파이프라인이 사용), **존재 확인**(받지 못했거나 쓰지 않음), **미확보**.

## 1. 기존 프로젝트 분석 (작업 전 상태)

| 항목 | 확인한 내용 |
|---|---|
| 건물 파이프라인 | 강남구용 `sbg/` + `scripts/*buildings*.py` + `blender/build_buildings.py` + `web/seoul-buildings.js`. 한 구만 다루도록 설정·경로·ID 접두어(`GN-`)가 고정돼 있었다 |
| 좌표·타일·GLB | 강남구와 같다: EPSG:5186, 원점 (198000, 552000), 500 m 타일, 원거리 1 km 타일, NumPy GLB 기록기, 공유 텍스처 |
| 서초구 경계 | `data/raw/osm/seoul_districts.json`의 OSM relation 2414779 |
| 지형·도로 | 서울 전체가 이미 있다. 도로 타일 `data/roads/tiles`는 2026-12-19 12:14에 다시 만들어졌고, 서초구 결과는 그 뒤에 만든 것이다 |
| 서초구 건물 | **없음** (유산 레이어의 유적 건물만) |

이에 따라 파이프라인을 **구를 고르는 방식**으로 바꿨다: `--district seocho`(또는 환경 변수 `SBG_DISTRICT`)를 주면 `config/buildings_seocho.json`이 기본 설정 위에 덮이고, DB·출력·문서가 `data/buildings_seocho`, `output/buildings_seocho`, `docs/buildings/seocho`로 간다. 인자가 없으면 강남구가 전과 같은 경로로 만들어진다. 건물 ID는 `SC-`로 시작한다.

## 2. 확보해서 쓰는 자료

| 자료 | 받는 곳 (로그인 불필요) | 파일 | 서초구 분량 | 쓰임 | 이용 조건 (배포처 표기) |
|---|---|---|---|---|---|
| OpenStreetMap 건물 도형 | Overpass API | `data/raw/buildings/osm/seocho_buildings.json` 22.5 MB, 기준 2026-12-19T03:04Z | 구 안 5,759개 (층수 태그 2,012, 높이 1,532, 이름 1,506) | 위치·외곽 (1순위) | ODbL |
| 서울시 건축물대장 표제부 (OA-22424) | 서울 열린데이터광장 CSV, 필터 "서초" | `data/raw/buildings/seoul_ledger/OA-22424_seocho.csv` 8.7 MB | 17,645행 (주건축물 16,644) | 층수·높이·용도·연도 (공식) | 제한 없음 |
| 상가(상권)정보 2026-09 | 공공데이터포털 15083033 | 강남구와 같은 파일 | 업소 34,968개 | 주소 → 좌표, 상가 층 | 제한 없음 |
| **CLSM 동아시아 건물 도형** (Shi et al. 2024) | Zenodo 10.5281/zenodo.8174931. 23 GB 압축 파일에서 대한민국 shapefile만 HTTP Range로 읽음 | `data/raw/buildings/clsm/South_Korea_build_final.*` 654 MB (전국 3,793,567개) | 구 안 11,826개 → OSM에 없는 6,118개 사용 | OSM이 그리지 않은 건물의 외곽 | CC BY 4.0. 일부 도형은 OSM과 같아 ODbL 표시도 함께 한다 |
| **서울시 건물 태양에너지 등급도 2018** (OA-15944) | 서울 열린데이터광장 | `data/raw/buildings/seoul_survey2018/OA-15944.zip` 161 MB (서울 1,029,872행) | 37,151점 | 건물 중심점·건축면적·층수·이름 | 제한 없음 |
| **승강기 설치 건물 좌표 목록** 2025-12 | 공공데이터포털 15156424 | `data/raw/buildings/elevator/elevator_buildings_20251212.csv` 36 MB | 5,217동 | 도로명주소 → 좌표 (대장 대조의 추가 열쇠) | 제한 없음 |
| OSM 토지이용·공원·주차장·수목 | Overpass API | `data/raw/buildings/osm/seocho_grounds.json` 4.2 MB | 단지 외곽 508, 공원·녹지 910, 주차장 857, 공사장 70, 수목 열 65, 나무 259 | 재건축 구역 제외, 단지·공원 식재 | ODbL |
| OSM 행정동 경계 | Overpass API | `data/raw/buildings/osm/seocho_dongs.json` | 18개 동 | 행정동 표기 | ODbL |

원본은 `data/raw`에만 두고 해시를 `data/raw/MANIFEST.json`에 기록한다. 다시 받는 명령은 `python -I scripts/fetch_buildings.py --district seocho`.

### 새 자료의 성격과 한계

- **CLSM**: 고해상도 위성영상을 기계 판독한 외곽선에 기존 지도 도형을 합친 연구 자료다. 측량 성과가 아니고, 높이·용도·이름이 없다. 83 %가 사각형이며 저층 주거지(방배동)에서는 건물을 빠뜨린 곳이 많다. 영상 촬영 시점이 적혀 있지 않아 그 뒤 철거된 건물이 들어 있을 수 있다.
- **2018 건물 조사 (OA-15944)**: 서울시가 2018년 건물 단위로 만든 목록이다. 점(중심)과 면적·층수·이름만 있고 외곽선과 주소는 없다. 높이 열은 모든 행이 층수 × 3.5 m라서 실측이 아니므로 읽지 않는다. 층수 0은 미기재로 본다. 좌표계는 EPSG:5179이며 이름이 같은 OSM 건물 121동으로 확인했다(중앙 오차 0 m).
  - 층수의 정확도: 대장과 주소로 직접 대조된 건물 4,636동에서 조사 층수가 대장과 ±1층 이내 84.7 %, 일치 72.4 %였다(2018년 이후의 증축·재건축 포함).
- 두 자료 모두 오늘의 도시보다 오래됐다. **재건축된 곳을 되살리지 않도록** OSM 공사장(69곳)과 건축 중으로 표시된 도형(2곳), 대장 사용승인이 2018년 이후인 10층 이상 건물(251동) 주변 25 m를 제외 구역(3.83 km²)으로 두었다. 그래도 공사장으로 표시되지 않은 철거지는 걸러지지 않는다.

## 3. 조사했으나 쓰지 못한 자료

| 자료 | 확인한 내용 | 쓰지 못한 이유 |
|---|---|---|
| 서울시 S-Map 3D, 서울 열린데이터광장의 건물 도형 | 목록에서 "건물, 건축물, 수치지형도, 건물통합정보, 공간정보, 도로명주소, SHP, 3D" 검색 | 내려받을 수 있는 건물 도형 데이터셋이 없다. OA-22241은 등고선·경사뿐 |
| 국토교통부 GIS건물통합정보, 연속수치지형도 건물, 건축물연령 (data.go.kr 15125047, 15052097, 15083092, 15146873, 15125069, 15048122) | 건물 도형 + 층수·높이 | 모두 V-World로 연결되며 로그인 또는 키가 필요하다. **확보하면 OSM·CLSM·추정 외곽을 대체할 최선의 자료** |
| 도로명주소 건물 도형·위치정보요약DB·내비게이션용DB | 사이트 API에 공개 여부 N | 신청과 본인 확인이 필요 |
| 연속지적도(필지) | data.go.kr 15125044, 15045882 | V-World 연결. 필지가 있으면 대장의 지번으로 모든 건물을 제 필지에 놓을 수 있으나 확보하지 못했다. **필지 경계 검증은 하지 못했다** |
| GlobalBuildingAtlas (TUM 2025) | 건물별 추정 높이 포함, Hugging Face 익명 접근 가능 | 비상업(CC BY-NC) 조건이고 내려받기가 이용약관 동의를 뜻한다. 사용자 결정이 필요해 받지 않았다 |
| Overture Maps 건물 | OSM + CLSM을 합친 것 | 서초구에서 새로 얻는 것이 없다(높이는 OSM 태그뿐) |
| Google Open Buildings, Microsoft ML Footprints | 대한민국 구역 없음 | 해당 없음 |
| 항공사진·정사영상 | — | 확보하지 않았다. 입면·지붕은 유형별 일반형이며 실물 대조를 하지 못했다 |

## 4. 출처 표시 (결과물을 배포할 때)

- © OpenStreetMap contributors (ODbL) — 건물 도형, 단지·공원 외곽, 수목, 행정동 경계
- CLSM East Asian buildings, Shi et al. 2024, Zenodo 10.5281/zenodo.8174931 (CC BY 4.0) — OSM에 없는 건물 외곽
- 서울특별시 건축물대장 표제부, 서울시 건물 태양에너지 등급도 2018 (서울 열린데이터광장)
- 소상공인시장진흥공단 상가(상권)정보, 한국승강기안전공단 승강기 설치 건물 좌표 목록 (공공데이터포털)

이용 조건은 각 배포처 표기를 옮긴 것이다. 상업적 배포 전에는 원문을 직접 확인해야 한다.

## 참고한 페이지

- https://zenodo.org/records/8174931
- https://data.seoul.go.kr/dataList/OA-15944/S/1/datasetView.do
- https://www.data.go.kr/data/15156424/fileData.do
- https://data.seoul.go.kr/dataList/OA-22424/S/1/datasetView.do
- https://huggingface.co/datasets/zhu-xlab/GBA.LoD1
