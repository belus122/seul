# 잠실권역 건물 — 설계

강남구 건물 파이프라인(`docs/buildings/ARCHITECTURE.md`)을 그대로 쓴다. 좌표계·원점·500 m 타일 격자·DB 스키마·GLB 형식·웹 모듈이 같다. 이 문서는 잠실에서 달라지거나 더해진 것만 적는다.

## 1. 실행

모든 건물 스크립트에 `--district jamsil`을 붙인다. 설정은 `config/buildings_jamsil.json`(기본 설정 위에 덮임).

| 순서 | 명령 | 결과 |
|---|---|---|
| B1 | `& $py -I scripts/fetch_buildings.py --district jamsil` | `data/raw/buildings/` 송파구 대장, 잠실 OSM 건물·행정동·단지 도형 |
| B2 | `& $py -I scripts/build_building_db.py --district jamsil` | `data/buildings_jamsil/buildings.sqlite`, `output/buildings_jamsil/reports/database.json` — 약 1분 15초 |
| B3 | `& $py -I scripts/build_buildings.py --district jamsil` | `output/buildings_jamsil/` 텍스처, `tiles/lod0·lod1·far·info·collision`, `manifest.json` — 약 1분 |
| B4 | `& $py -I scripts/validate_buildings.py --district jamsil` | `qa_issues`, `collision_status`, `reports/validation.json` |
| B5 | `& $py -I scripts/report_buildings.py --district jamsil` | 지도 3장, `reports/road_conflicts.json`, `docs/buildings/jamsil/INVENTORY.md` |
| B6 | `blender -b --factory-startup --python blender/build_buildings.py -- --district jamsil` | `output/buildings_jamsil/blend/jamsil_buildings.blend`, `preview/blender_jamsil_*.png` |

시험 구역(`--site`): `tower`(잠실역·롯데월드타워·롯데월드), `apartments`(엘스·리센츠), `sports`(종합운동장), `lake`(석촌호수 남측), `park`(올림픽공원), `backstreet`(잠실본동). 건물 ID 접두어는 `JS-`.

## 2. 권역이 구 전체가 아닐 때 (공용 코드에 더한 선택 키)

모두 키가 없으면 기존 동작 그대로다(강남구 4개 타일 716동의 삼각형 수가 수정 전과 같음을 확인).

| 설정 키 | 동작 | 코드 |
|---|---|---|
| `district.admin_dongs` | 권역 = 나열한 행정동의 합집합(구 경계로 자름). OSM 도형, 검증, 지도가 이 경계를 쓴다 | `sbg/sources.py district_polygon()` |
| `dongs.rename` | 잘못 적힌 행정동 이름 바로잡기 | `sbg/sources.py`, `scripts/build_building_db.py` |
| `ledger.legal_dongs` | 대장에서 이 법정동의 행만 읽는다 | `sbg/sources.py ledger()` |
| (admin_dongs가 있을 때) | 좌표가 권역 밖인 대장 행은 추정 건물도, 누락 집계도 하지 않는다(252행) | `scripts/build_building_db.py` |
| `osm.duplicate_parts` | 큰 도형 안에 그려져 중복으로 빠지던 도형이 `building:part` 태그를 가지면 그 건물의 부분 볼륨이 된다(롯데월드 단지 안의 롯데호텔월드) | `scripts/build_building_db.py` |
| `match.facility_names` | 도형 이름이 주민센터·어린이집·상가 등인데 같은 필지의 아파트 동 대장 행이 붙는 것을 막는 벌점 | `sbg/match.py` |
| `landmarks[].osm / model / category / height / floors / reference` | 랜드마크를 OSM ID로 지정, 전용 형상 모델, 대장·참고 수치와 그 출처 | `scripts/build_building_db.py` |

## 3. 랜드마크 전용 형상 (`sbg/landmarks.py`)

랜드마크 항목에 `model`이 있으면 DB의 `geometry_type`이 `landmark:<model>`이 되고 `sbg/generate.py build()`가 이 모듈에 넘긴다. 모델이 자료를 찾지 못하면 일반 생성기로 돌아간다. 위치·외곽·높이·층수는 다른 건물과 같은 자료에서 오고, 아래 "가정" 열은 실측이 아니다.

| 모델 | 대상 | 자료에서 오는 것 | 가정 |
|---|---|---|---|
| `tower` | 롯데월드타워 | 바닥 외곽, 대장 높이 555 m·123층, OSM `building:part` 단면 7개(42·50·79·85·107·118·120층 바닥 윤곽), 상부 두 꼭지의 위치(이음매 방향) | 단면 사이를 방향별 단조 스플라인으로 이어 매끄러운 테이퍼를 만든다. 마지막 단면(494 m) 위는 이음매를 따라 갈라지는 두 장의 유리 껍질(끝이 뾰족함)로 555 m까지 올린다. 설비층 띠와 유리 색 |
| `bowl` | 올림픽주경기장, 잠실야구장, 올림픽공원 테니스경기장·경륜장 | 바깥 외곽과 그라운드(도형의 구멍) 윤곽, 최고 높이 | 테두리 높이는 스탠드 깊이에 비례(깊은 쪽이 높다), 좌석 2단, 지붕 캐노피의 범위, 그라운드·트랙 색 |
| `dome` | 잠실실내체육관·실내수영장·학생체육관, KSPO DOME, 올림픽수영경기장, 핸드볼경기장, 올림픽홀 | 외곽, 최고 높이 | 높이 가운데 지붕이 차지하는 비율(`rise_ratio`), 지붕면은 벽에서의 거리에 따라 올라가는 포물면 |
| `complex` | 롯데월드(어드벤처·호텔) | 단지 외곽, 부분 도형 3개, 대장 높이(호텔 128.65 m, 어드벤처 50.25 m) | 기단 높이 22 m, 어드벤처 유리 지붕의 솟음 18 m, 어느 대장 동이 어느 도형인지의 짝짓기(수동) |
| `gate` | 세계평화의 문 | 외곽 사각형, 높이 24 m(OSM) | 두 기둥과 끝이 들린 날개 지붕. 실물은 조각된 콘크리트 구조물이다 |

LOD: `lod0`(타워 64각 × 62단, 경기장 120분할) · `lod1`(32각 × 26단, 60분할) · `far`(16각 × 9단, 32분할, 정점색). 원거리에서도 타워는 상자가 아니라 테이퍼 실루엣이다. 롯데월드몰·백화점·올림픽기념관은 전용 형상 없이 양식·색·수치만 지정했다.

## 4. 타일과 LOD

- 500 m 타일 74개(`E2060_N5455` …), 원거리 1 km 타일 23개. 타일마다 `tiles/lod0`, `lod1`, `info`(속성), `collision`(충돌 기둥) 파일. 타일 장부는 DB `tiles` 표(건물 수, 생성·검증 수, 도로 침범 수, 파일·크기, 데이터 버전, 도시 구조)와 `output/buildings_jamsil/reports/tiles.json`.
- 프롬프트의 LOD 이름과의 대응은 강남구와 같다: LOD0 = `far`, LOD1 = `lod1`, LOD2·LOD3 = `lod0`(랜드마크 포함).
- 전체를 한 GLB로 만들지 않는다. 합계 lod0 39.0 MB, lod1 21.9 MB, far 4.7 MB. 가장 큰 타일 lod0 3.0 MB, 44,347 삼각형.

## 5. 수변 공간

- 석촌호수·한강의 윤곽과 수면은 지형 레이어의 것 그대로다(건물 레이어는 수면을 만들거나 바꾸지 않는다).
- 검증이 모든 건물 외곽을 지형이 쓰는 수면 도형과 겹쳐 본다(`in_water` 절반 넘게 잠김, `water_overlap` 일부). 섬(석촌호수 매직아일랜드)은 수면 도형의 구멍이라 그 위 건물은 정상이다. 수상 구조물과 지도 오류를 자동으로 구분할 수 없어 경고로 남기고 건물은 옮기지 않는다.

## 6. 웹 통합

- `web/index.html`: `BUILDING_LAYERS` 배열에 `['잠실권역', '../output/buildings_jamsil/']` 한 줄. 레이어는 차례로 불러오고 뒤의 레이어는 첫 레이어의 재질·텍스처를 공유한다(`SeoulBuildings`의 `sharedMaterials`). 시점 버튼: 잠실 전경, 롯데월드타워, 롯데월드·석촌호수, 종합운동장, 잠실 아파트, 올림픽공원.
- `web/seoul-buildings.js`: 원거리 타일 내려받기도 동시 요청 한도(6개)에 들어간다. 두 구를 함께 켜면 요청이 한꺼번에 몰려 지형·도로 타일이 실패하던 문제의 수정이다.
- 건물을 누르면 높이·층수의 출처가 나온다(`건축물대장`, `OSM 태그`, `랜드마크 추정값` 등). 전용 형상 건물은 세부가 모형의 가정임을 표시한다.
