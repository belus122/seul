# SEOUL BUILDING GENESIS — 설계

지형·도로와 같은 좌표·원점 위의 독립 패키지 `sbg/`. 강남구의 모든 건물을 실제 위치·외곽·높이로 세우고, 타일 단위 GLB로 내보낸다. 지형·도로·유산의 코드와 데이터는 바꾸지 않는다.

## 1. 흐름

```
data/raw/buildings/            원본 (수정 금지, MANIFEST.json에 해시)
   │ scripts/fetch_buildings.py        OSM 도형·행정동, 건축물대장 표제부, 상가정보
   │ scripts/build_building_db.py
   │   sbg/sources.py   원본 읽기 (EPSG:5186)
   │   sbg/match.py     건축물대장 ↔ 건물 도형 대조
   │   sbg/classify.py  유형·높이·지붕 결정과 출처 기록
   │   sbg/terrain.py   지반고 (지형 메시 높이)
   │   sbg/roads.py     도로 점유 래스터 (추정 외곽을 도로 위에 세우지 않기 위해)
   │   sbg/clearance.py 도로에 걸친 건물의 이격 이동
   │   sbg/style.py     유형·연대별 입면 양식
   ▼
data/buildings/buildings.sqlite        건물 DB (가공 데이터만)
   │ scripts/build_buildings.py [--site | --tiles | --buildings]
   │   sbg/facade.py    입면 텍스처 23종 (NumPy)
   │   sbg/generate.py  건물 형상, LOD 3단계
   │   sbg/mesh.py      삼각형 누적기      sbg/glb.py  GLB 기록기
   ▼
output/buildings/   textures/  tiles/lod0  tiles/lod1  tiles/far  tiles/info  tiles/collision  manifest.json
   │ scripts/validate_buildings.py     데이터·공간·형상 검증 → qa_issues, collision_status
   │ scripts/report_buildings.py       도시 구조 분류, 지도, 도로 충돌 목록, docs/buildings/INVENTORY.md
   │ blender/build_buildings.py        .blend, 미리보기 렌더
   ▼
web/seoul-buildings.js  →  web/index.html
```

## 2. 건물 데이터베이스 (`data/buildings/buildings.sqlite`)

| 표 | 내용 |
|---|---|
| `buildings` | 건물 1동 = 1행. 아래 열 |
| `parts` | OSM `building:part` 볼륨 (9동, 40개) |
| `history` | DB 재구축·수동 수정 때 바뀐 열마다 1행 (건물, 개정 번호, 시각, 열, 이전·이후 값, 사유) |
| `register_unmatched` | 도형에 연결하지 못한 대장 건물과 그 사유 |
| `tiles` | 500 m 타일: 행정동, 건물 수, 생성 수, 검증 통과 수, 미연결 수, 도로 침범 수, 파일·크기, 데이터 버전, 도시 구조 |
| `qa_issues` | 검증 결과. 문제마다 고유 ID·건물·타일·종류·심각도·좌표·설명 |
| `meta` | 데이터 버전, OSM 기준 시각, 원거리 타일 목록 |

`buildings`의 열: `building_id`(고유, 원본 ID에서 유도: `GN-W<OSM way>`, `GN-R<relation>`, `GN-L<대장 일련번호>`), `source_id`, `source_type`(`osm_footprint` | `register_point`), `district_id`(행정동), `legal_dong`, `tile_id`, `building_name`, `building_category`, `building_usage`, `usage_source`, `footprint`(WKB, EPSG:5186), `footprint_area`, `x`, `y`, `rotation`(긴 변의 방향), `ground_elevation`·`ground_min`·`ground_max`, `building_height`, `height_source`, `above_ground_floors`, `floors_source`, `underground_floors`, `roof_type`, `roof_source`, `geometry_type`(`extruded_footprint` | `parts` | `estimated_footprint`), `model_type`(입면 양식), `lod_level`, `data_confidence`, `source_reference`(JSON: OSM ID, 대장 일련번호·주소, 대조 방법), `approved_year`, `structure`, `gfa_m2`, `households`, `retail_floors`, `landmark`, `generation_status`, `collision_status`, `collision_detail`, `revision`, `updated_utc`.

- 원본과 가공 데이터의 분리: 원본은 `data/raw`에만, DB는 다시 만들 수 있는 가공물이다.
- **실제와 추정의 구분**: 값마다 출처 열이 있다. `floors_source`·`height_source` = `register`(대장) / `osm_tag` / `from_floors`·`from_height`(다른 값에서 환산) / `neighbours`(주변 건물 중앙값) / `default`(유형 기본값).
- 신뢰도 `data_confidence`: **A** 대장을 주소로 직접 대조한 OSM 도형 · **B** 대장을 단지 단위·번호 보간으로 대조했거나 OSM 태그 층수·높이 · **C** 층수·높이가 추정 · **D** 외곽이 추정(대장 좌표의 사각형).
- 수정 이력: 재구축하면 바뀐 건물만 `revision`이 오르고 `history`에 남는다. 데이터 버전은 건물이 하나라도 바뀌었을 때만 바뀐다.
- 수동 수정: `config/building_overrides.json` (`{"GN-W123": {"building_height": 120, "reason": "..."}}`)이 재구축 마지막에 적용된다.
- 특정 건물·타일만 다시 생성: `build_buildings.py --buildings <id,…>` 또는 `--tiles <id,…>`.

## 3. 건축물대장 ↔ 도형 대조 (`sbg/match.py`)

대장에는 좌표가 없다. 주소를 세 단계로 위치시키고 방법을 건물마다 기록한다.

| 방법 | 근거 | 대장 행 |
|---|---|---:|
| `address` | 대장의 지번 또는 도로명주소가 상가정보(좌표 있음)나 OSM `addr:*` 태그에 있고, 그 점이 놓인 도형(6 m 이내, 없으면 면적이 맞는 16 m 이내의 빈 도형) | 10,797 |
| `address_group` | 한 지번에 대장 건물이 여러 동(아파트 단지, 코엑스 등). 위치가 잡힌 도형과 주변의 빈 도형을 동 이름(101동, 비동=B동, 공통 문자열)과 건축면적으로 짝지음(헝가리안 배정) | 1,869 |
| `interpolated` | 같은 도로·같은 쪽(홀짝)에서 위치가 잡힌 번호 사이를 보간한 지점에서, 면적이 0.55–1.8배인 가장 가까운 빈 도형 | 3,492 |
| (추정 외곽) | 좌표는 있으나 그 자리에 OSM 도형이 없는 단독 건물: 대장 건축면적의 사각형을 가장 가까운 건물과 같은 방향으로 세움. 다른 도형이나 도로와 겹치면 만들지 않음 | 1,446 |
| (미연결) | 좌표를 찾지 못했거나 위 조건에 맞지 않음. **3D로 만들지 않는다** | 5,977 |

대조는 건물 위치를 바꾸지 않는다. 대조가 틀려도 틀리는 것은 속성(층수·용도)이지 위치가 아니다. 정확도는 `VALIDATION.md` 1절. 위치가 바뀌는 경우는 도로 모형과 겹친 건물의 이격 이동 하나뿐이다(8절).

속성 결정(`sbg/classify.py`): 층수는 대장 → OSM `building:levels` → 높이에서 환산 → 주변 유사 건물 12동의 중앙값 → 유형 기본값. 높이는 대장 높이(층수와 양립할 때) → OSM `height` → 층수 × 유형별 층고. 지붕 종류는 대장의 지붕 코드·기타지붕명(기와·슬레이트·경사·슁글 → 경사지붕).

## 4. 타일

- 500 m 타일(지형·도로 2 km 타일의 4×4 분할, 같은 격자 원점). ID는 남서 모서리의 100 m 단위: `E2020_N5440` = E 202.0 km, N 544.0 km. 건물은 중심점이 든 타일에 속한다(160개).
- 원거리 타일 1 km (`F202_544`, 51개): 그 칸의 모든 건물을 한 메시로.

## 5. 형상 생성 (`sbg/generate.py`)

| 값 | 근거 |
|---|---|
| 외곽선, 방향 | DB 도형 그대로 (0.15 m 허용 오차로 겹친 점만 정리) |
| 바닥 | 도형 아래 지형 최저점 − 0.6 m 까지 벽을 내림(경사지에서 뜨지 않음). 1층 바닥 = 도형 아래 평균 지반고 |
| 꼭대기 | 평균 지반고 + `building_height` |
| 층고 | (높이 − 파라펫) ÷ 층수. 데이터에서 유도 |
| 입면 무늬·색, 옥상 구조물, 캐노피, 간판대 | **건물 유형의 일반형**. 건물 ID로 시드를 정해 건물마다 다르지만 재현 가능. 실제 입면이 아니다 |

유형(`building_category`)과 연대에 따라 양식(`model_type`, 30종)이 정해진다: 고층 유리 커튼월·띠창 타워, 석재 격자 오피스, 1980년대 복도식·1990년대 판상형·2005년 이후 아파트(측벽은 창 없는 벽), 붉은 벽돌 다세대·석재 필로티 빌라·스터코, 타일·패널·유리 근생, 학교, 호텔, 주차 건물 등.

- **lod0 (근거리)**: 띠 단위 벽(기초·1층·기준층·파라펫)에 텍스처, 파라펫 뒤로 내려앉은 옥상 슬래브와 두겁, 대장에 경사지붕으로 적힌 저층 건물의 모임지붕, 옥탑(계단실), 아파트 승강기 기계실(약 20 m마다), 타워 옥상 설비층, 옥상 실외기, 도로 쪽 출입구 캐노피, 상가 건물 1층 위 간판대와 돌출 간판(글자 없는 색면). 간판은 상가정보에 그 층 점포가 있는 건물과 근생에만 붙는다.
- **lod1 (중거리)**: 같은 벽·지붕에서 파라펫 깊이와 작은 물체를 뺀 것. 실루엣을 만드는 설비층·기계실·경사지붕은 유지.
- **far (원거리)**: 1.2 m로 단순화한 외곽의 기둥, 정점색만(입면 평균색 × 건물 색).
- `building:part`가 있는 건물은 부분 볼륨으로 만든다(대장 높이와 15–20 % 안에서 맞으면 대장 높이로 비례 조정).
- 랜드마크(`config/buildings.json`의 `landmarks`, OSM 이름으로 지정): 위치·외곽·높이·층수는 다른 건물과 같은 자료에서 오고 **양식과 색만** 따로 지정한다. 실물의 재현이 아니다.

프롬프트의 LOD 이름과의 대응: LOD0(원거리) = `far`, LOD1 = `lod1`, LOD2·LOD3 = `lod0`. 파일 번호는 기존 프로젝트 관례(0이 가장 정밀)를 따랐다.

## 6. 텍스처와 재질 (`sbg/facade.py`, `sbg/glb.py`)

- 512² JPEG 23장, 합계 0.5 MB, 사진 없음. 벽 텍스처는 2칸 × 2층이 한 장이고 양방향으로 이어진다. 벽은 `u = 칸 수 ÷ 2`, `v = 층 수 ÷ 2`로 입히므로 창이 층과 칸에 맞는다.
- 벽은 거의 흰색으로 그리고 건물 색은 정점색으로 곱한다. 유리는 어둡게 남는다. 그래서 재질 수가 텍스처 수와 같다(건물마다 재질을 만들지 않는다).
- GLB는 텍스처를 상대 경로로만 참조한다. 타일마다 재질별 프리미티브 하나, 속성은 위치(float32)·법선(int8)·UV·정점색(uint8)·`_FEATURE_ID`(타일의 건물 목록 번호).

## 7. 웹 통합 (`web/seoul-buildings.js`)

`SeoulBuildings` 클래스. `update(camera)`마다:

- 원거리 타일(1 km)은 30 km 안에서 항상 후보. 카메라가 1.6 km 안으로 들어온 칸은 500 m 타일 4장으로 **분할**하고, 450 m 안의 타일은 lod0, 나머지는 lod1.
- 분할된 칸의 원거리 메시는 그 칸의 500 m 타일이 모두 도착한 뒤에 숨긴다(구멍 없음). ±12 % 이력 구간.
- 내려받기는 가까운 타일부터 동시 6개, 숨긴 타일은 40개까지 캐시.
- 재질은 manifest에서 한 번 만들어 모든 타일이 공유한다.
- `pick(raycaster)` → 건물 ID와 `tiles/info/<타일>.json`의 속성(출처·신뢰도 포함). `collision(타일)` → 외곽 기둥 목록(게임 충돌용).

뷰어에서는 "건물" 버튼으로 켜고 끄고, 건물을 누르면 층수·높이의 출처와 신뢰도가 표시된다. `?buildings=0`으로 끌 수 있다.

## 8. 도로와의 관계

- 검증은 도로 모델이 실제로 만든 메시를 0.5 m 래스터로 바꿔 쓴다(`sbg/roads.py`): 지상 차도, 보도, 고가·교량 상판 높이. 터널·지하차도는 점유로 보지 않는다.
- 고가 아래 건물은 건물 꼭대기가 상판 1.5 m 아래까지 닿을 때만 충돌이다(2D 겹침만으로 판단하지 않음).
- 도로 폭은 도로 등급별 가정이고 건물 외곽은 지도 데이터이므로, 겹침의 원인은 대부분 도로 쪽 가정 폭이다.
- **도로 이격 이동 (`sbg/clearance.py`, 2026-12-19 사용자 결정).** 차도에 1 m² 넘게 또는 보도에 3 m² 넘게 걸친 건물(검증이 표시하는 건물)만, 도로를 벗어나는 가장 짧은 평행이동으로 옮긴다. 모양·크기·방향은 그대로다.
  - 이동은 도로 래스터 칸(0.5 m) 단위, 지도 위치에서 최대 3 m (`config/buildings.json`의 `road_clearance`).
  - 우선순위: 차도 겹침 0 → 보도 겹침이 기준 이하 → (1 m 이내 추가로 되면) 보도 겹침 0 → 가장 짧은 거리.
  - 옮긴 자리가 다른 건물과 0.3 m² 넘게 새로 겹치면 그 자리는 쓰지 않는다. 이웃이 먼저 비켜 자리가 날 수 있어 변화가 없을 때까지 반복한다.
  - 차도를 완전히 벗어날 자리가 없으면 겹침을 절반 이하로 줄이는 자리로 옮기고(`partial`), 그것도 없으면 옮기지 않는다(`not_moved`).
  - 건물마다 이동량이 `source_reference.displacement`(동·북 방향 m, 거리, 결과, 이동 전후 겹침 면적)에 남는다. 지도상 위치 = 현재 도형 − 이동량. 뷰어 정보창에 "위치 보정"으로 표시된다.
  - DB를 구축할 때마다 그때의 도로 모형으로 다시 계산한다. `road_clearance.enabled`를 `false`로 하고 다시 구축하면 지도 위치로 돌아간다.
  - 칸 단위 이동은 건물 래스터를 그대로 옮기므로, 이동 계산이 예측한 겹침과 검증이 재는 겹침이 같다.
- 남은 겹침은 `collision_status`와 `output/buildings/reports/road_conflicts.json`(건물 ID·좌표·면적·깊이)에 기록된다.
- 도로 타일이 다시 만들어지는 동안(`data/roads/tiles/index.json`이 없는 동안)에는 도로 점유를 읽지 않고 오류로 멈춘다. 타일이 없는 칸을 "도로 없음"으로 읽으면 모든 겹침이 사라진 것처럼 보이기 때문이다.
