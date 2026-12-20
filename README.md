# SEOUL TERRAIN GENESIS

실제 측량·관측 자료로 서울특별시 전체 지형을 **행정구역 모양 그대로** 재구축하는 파이프라인. 원본 자료 → 마스터 격자(10 m) → 2 km 타일 204개 → Blender 원본과 웹용 GLB.

- 설계와 결정 근거: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 데이터 출처와 한계: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)
- 정확도·성능 검증 결과: [docs/VALIDATION.md](docs/VALIDATION.md)

## 지형이 무엇으로 만들어졌나

| 영역 | 원본 | 성격 |
|---|---|---|
| 서울시 안 | 서울시 1:5,000 등고선(5 m 간격) + 표고점 (서울 열린데이터광장 OA-22241, 국토지리정보원 수치지형도 추출) | 측량 기반 맨땅 고도 |
| 서울시 밖 | 내보내지 않음 (지형은 시 경계에서 잘림) | — |
| 시·구 경계 | OpenStreetMap 행정경계 (서울시, 25개 자치구) | 커뮤니티 제작 지도 |
| 수면 윤곽 | OpenStreetMap 수역 도형 | 커뮤니티 제작 지도 |
| 수면 높이 | Copernicus가 관측한 수면 높이, 없으면 주변 지형 최저점 | 추정값 (실측 수위 아님) |
| 강바닥 | 없음 → **가상 단면** | 자료가 없어 만들어 넣은 값, 출처 ID 4로 표시 |
| 지표 색 | ESA WorldCover 10 m 토지피복 (2021) | 위성 분류 |

모든 격자점은 출처 ID를 가진다(`master_source.tif`, 메시 속성 `source_id`). 1 등고선, 2 Copernicus, 3 Copernicus를 경계에서 등고선 지형에 맞춘 구간, 4 가상 강바닥.

## 환경

- Python 3.14 가상환경: `%USERPROFILE%\.venvs\seoul-terrain-genesis` (OneDrive 동기화를 피하려고 프로젝트 밖에 둠). 패키지는 `requirements.txt`.
- Blender 5.1: `C:\Program Files\Blender Foundation\Blender 5.1\blender.exe`. 추가 설치 없음.

## 실행 순서

프로젝트 폴더에서 실행한다. `$py`는 가상환경의 `Scripts\python.exe`.

| 순서 | 명령 | 결과 |
|---|---|---|
| 0 | `& $py -m tests.test_coords` | 좌표 엔진 수학 검증 |
| 1 | `& $py -I scripts/fetch_data.py` | `data/raw/` 원본 (있으면 건너뜀) |
| 2 | `& $py -I scripts/build_dem.py` | `data/processed/` 마스터 지형 (약 5분) |
| 3 | `& $py -I scripts/build_tiles.py` | `data/tiles/`, `output/glb/manifest.json`, `output/reports/quality_report.json` |
| 4 | `& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" -b --factory-startup --python blender/build_terrain.py -- --lod 0` | `output/blend/seoul_terrain.blend`(10 m 메시), 렌더 6장, 전체 GLB (약 2분) |
| 5 | `& $py -I scripts/validate.py` | `output/reports/validation.json` |

모든 설정은 `config/project.json`에 있다. 2단계에 `--reuse-dtm`을 붙이면 등고선 보간을 다시 하지 않는다. 4단계에 `--lod 1`을 주면 20 m 메시의 가벼운 `.blend`가 된다(GLB는 항상 전 단계 출력).

## 도로 (SEOUL ROAD GENESIS)

같은 좌표·타일 체계 위의 별도 패키지 `srg/`. 서울 도로망 8,729 km(간선급 3,359 km + 이면도로 5,370 km)를 원본 좌표와 연결 그대로 두고, 램프·분기부, 고가·교량(상판·거더·교각), 터널·지하차도(내부·갱문), 방호벽·차선·조명을 만든다. 도로 높이는 실측이 아니라 모형이다.

- 기존 시스템 분석과 자료: [docs/roads/DATA_AND_RESEARCH.md](docs/roads/DATA_AND_RESEARCH.md)
- 설계: [docs/roads/ARCHITECTURE.md](docs/roads/ARCHITECTURE.md)
- 검증 결과와 미완성 항목: [docs/roads/VALIDATION.md](docs/roads/VALIDATION.md)

| 순서 | 명령 | 결과 |
|---|---|---|
| R1 | `& $py -I scripts/build_roads.py` | `data/roads/tiles/` (타일 배열, 지형 정합·절개 파일, `build_report.json`, 교차로·결함 기록 `junctions.json`) — 약 97분 (2026-12-18 측정). 기하 검사가 하나라도 실패하면 종료 코드 1 (출력은 그대로 쓰인다) |
| R2 | `& $py -I scripts/build_tiles.py` | 지형 타일을 도로에 맞춰 다시 만든다 (위 3단계와 같은 명령) |
| R3 | 지형 4단계(Blender)와 5단계(검증) 다시 실행 | 도로에 맞춘 지형 GLB |
| R4 | `& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" -b --factory-startup --python blender/build_roads.py` | `output/roads/blend`, `glb`, `preview` |
| R5 | `& $py -I scripts/validate_roads.py` | `output/roads/reports/validation.json` |

R1은 역사유산 레이어가 세우는 건물의 외곽선(`output/heritage/footprints.json`, 아래 H2가 만든다)을 읽어 보도·길섶을 건물 벽 앞에서 멈추게 하므로, **H2를 R1보다 먼저** 돌린다(파일이 없으면 건물을 고려하지 않고 만든다).

시험 구간만 만들려면 R1·R4·R5에 `--site ramp`(성산대교 북단 분기점), `--site tunnel`(남산1호터널), `--site elevated`(내부순환로 홍제천 고가), `--site junction`(광화문~시청 교차로군), `--site streets`(정릉동 생활도로)를 붙인다. Blender에는 `-- --site ramp`처럼 `--` 뒤에 쓴다. 구간 하나는 30초~2분이면 만들어지므로, 도로 생성 코드를 고치면 다섯 구간에서 먼저 검사를 통과시킨 뒤 서울 전체를 만든다.

웹에서는 [web/seoul-roads.js](web/seoul-roads.js)의 `SeoulRoads`를 지형 모듈과 함께 쓴다. 뷰어 주소에 `?roads=glb_site_ramp`를 붙이면 시험 구간만 불러온다.

## 역사유산 (SEOUL HERITAGE GENESIS)

같은 좌표·원점 위의 독립 레이어 `shg/`. 서울에 등록된 부동 유산 전체(국가유산청 공식 기록)를 레지스트리로 만들고, OSM 도형이 있는 유적은 유형별 3D(궁궐 목조 건축, 왕릉, 성곽·성문, 토성, 적석총, 움집, 근대 건축)로 실제 위치에 세운다. 지형과 도로는 건드리지 않는다.

- 조사 보고서: [docs/heritage/RESEARCH_REPORT.md](docs/heritage/RESEARCH_REPORT.md)
- 설계: [docs/heritage/ARCHITECTURE.md](docs/heritage/ARCHITECTURE.md)
- 전체 목록(자동 생성): [docs/heritage/INVENTORY.md](docs/heritage/INVENTORY.md)
- 검증 결과(자동 생성): [docs/heritage/VALIDATION.md](docs/heritage/VALIDATION.md)

| 순서 | 명령 | 결과 |
|---|---|---|
| H1 | `& $py -I scripts/fetch_heritage.py` | `data/raw/heritage/` 국가유산청 목록·상세, OSM 도형 (있으면 건너뜀) |
| H2 | `& $py -I scripts/build_heritage.py` | `output/heritage/` 텍스처, 원형, 250 m 타일 LOD 0–2, 유적별 GLB, `registry.json`, `manifest.json` |
| H3 | `& $py -I scripts/validate_heritage.py` | `output/heritage/reports/validation.json`, 레지스트리 검증 상태 |
| H4 | `& $py -I scripts/report_heritage.py` | `docs/heritage/INVENTORY.md`, `docs/heritage/VALIDATION.md` |
| H5 | `& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" -b --factory-startup --python blender/build_heritage.py` | `output/heritage/blend/seoul_heritage.blend`, `output/heritage/preview/*.png` |

일부 유적만 만들려면 H2에 `--only gyeongbokgung,jongmyo`(설정의 `code`)를 붙인다. 모든 설정은 `config/heritage.json`. 뷰어 주소에 `?site=gyeongbokgung`을 붙이면 그 유적으로 바로 간다. 건물·석물·성벽·핀을 누르면 공식 기록과 모델 출처가 나온다.

## 건물 (SEOUL BUILDING GENESIS)

같은 좌표·원점 위의 독립 패키지 `sbg/`. 강남구 건물 20,068동을 실제 위치·외곽(OpenStreetMap)과 건축물대장의 층수·높이·용도·연도로 세우고 500 m 타일 GLB로 내보낸다. 입면 무늬와 색은 건물 유형의 일반형이며 실제 입면이 아니다. 도로 모형의 차도·보도에 걸친 건물 1,747동은 최대 3 m 평행이동해 도로에서 떼었다(이동량은 건물마다 기록, `config/buildings.json`의 `road_clearance`로 끌 수 있음). 지형·도로·유산은 건드리지 않는다.

- 기존 프로젝트 분석과 자료: [docs/buildings/DATA_AND_RESEARCH.md](docs/buildings/DATA_AND_RESEARCH.md)
- 설계: [docs/buildings/ARCHITECTURE.md](docs/buildings/ARCHITECTURE.md)
- 행정동·타일별 현황(자동 생성): [docs/buildings/INVENTORY.md](docs/buildings/INVENTORY.md)
- 검증 결과와 미완성 항목: [docs/buildings/VALIDATION.md](docs/buildings/VALIDATION.md)

| 순서 | 명령 | 결과 |
|---|---|---|
| B1 | `& $py -I scripts/fetch_buildings.py` | `data/raw/buildings/` OSM 도형·행정동, 건축물대장 표제부, 상가정보 (있으면 건너뜀) |
| B2 | `& $py -I scripts/build_building_db.py` | `data/buildings/buildings.sqlite` (대조·분류·지반고, 변경 이력), `output/buildings/reports/database.json` — 약 1분 |
| B3 | `& $py -I scripts/build_buildings.py` | `output/buildings/` 텍스처, `tiles/lod0·lod1·far·info·collision`, `manifest.json` — 약 3분 |
| B4 | `& $py -I scripts/validate_buildings.py` | `qa_issues`, 건물별 `collision_status`, `reports/validation.json`. 오류가 남으면 종료 코드 1 |
| B5 | `& $py -I scripts/report_buildings.py` | 도시 구조 분류, 지도 3장, `reports/road_conflicts.json`, `docs/buildings/INVENTORY.md` |
| B6 | `& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" -b --factory-startup --python blender/build_buildings.py` | `output/buildings/blend/gangnam_buildings.blend`, `output/buildings/preview/blender_*.png` |

시험 구역만 만들려면 B3·B4에 `--site station`(강남역~역삼역), `coex`, `daechi`, `apgujeong`, `segok`을 붙인다(Blender는 `-- --site station`). 타일이나 건물 단위로 다시 만들려면 B3에 `--tiles E2020_N5440,…` 또는 `--buildings GN-W74056379,…`. 건물 하나의 값을 고치려면 `config/building_overrides.json`에 적고 B2부터 다시 실행한다(바뀐 건물만 개정 번호가 오르고 `history` 표에 남는다).

웹에서는 [web/seoul-buildings.js](web/seoul-buildings.js)의 `SeoulBuildings`를 지형 모듈과 함께 쓴다. 뷰어의 "강남 전경", "강남역·테헤란로", "코엑스", "대치 은마", "강남 골목" 시점으로 볼 수 있고, 건물을 누르면 층수·높이의 출처와 신뢰도가 나온다.

### 잠실권역 (`--district jamsil`)

같은 파이프라인으로 송파구 잠실권역(잠실·신천동과 석촌호수·올림픽공원·한강변 인접 동, 행정동 14개) 건물 6,281동을 세웠다. 모든 건물 스크립트에 `--district jamsil`을 붙인다(Blender는 `-- --district jamsil`). 설정은 `config/buildings_jamsil.json`, DB는 `data/buildings_jamsil/`, 출력은 `output/buildings_jamsil/`, 건물 ID는 `JS-`로 시작한다. 롯데월드타워·롯데월드·주경기장·야구장·올림픽공원 경기장 등 14동은 전용 형상(`sbg/landmarks.py`)이고, 높이·층수는 건축물대장 값이며 지붕·좌석·상부 형태는 모형의 가정이다. 저층 주거지는 건물 도형이 없어 비어 있는 블록이 있다.

- 범위·자료·한계: [docs/buildings/jamsil/DATA_AND_RESEARCH.md](docs/buildings/jamsil/DATA_AND_RESEARCH.md)
- 설계(권역 설정 키, 랜드마크 모델): [docs/buildings/jamsil/ARCHITECTURE.md](docs/buildings/jamsil/ARCHITECTURE.md)
- 현황(자동 생성): [docs/buildings/jamsil/INVENTORY.md](docs/buildings/jamsil/INVENTORY.md)
- 검증·성능·미완성 항목: [docs/buildings/jamsil/VALIDATION.md](docs/buildings/jamsil/VALIDATION.md)

시험 구역: `--site tower`(잠실역·롯데월드타워), `apartments`, `sports`(종합운동장), `lake`(석촌호수), `park`(올림픽공원), `backstreet`. 뷰어 시점: "잠실 전경", "롯데월드타워", "롯데월드·석촌호수", "종합운동장", "잠실 아파트", "올림픽공원".

### 서초구 (`--district seocho`)

같은 파이프라인으로 서초구 전체(행정동 18개) 건물 18,791동을 세웠다. 모든 건물 스크립트에 `--district seocho`를 붙인다(Blender는 `-- --district seocho`). 설정은 `config/buildings_seocho.json`, DB는 `data/buildings_seocho/`, 출력은 `output/buildings_seocho/`, 건물 ID는 `SC-`로 시작한다.

서초구는 OSM 도형이 건축물대장의 3분의 1뿐이어서 외곽 출처가 넷이다: OSM 도형 5,670 · CLSM 위성영상 판독 도형 6,117 · 서울시 2018 건물 조사의 중심점·면적으로 세운 **추정 사각형** 6,687 · 대장 주소 좌표의 추정 사각형 317 (`sbg/extra.py`). 층수는 대장 64 %, 2018 조사 26 %, 나머지는 OSM 태그와 추정이다. 재건축 구역(공사장, 2018년 이후 신축 고층 주변)은 오래된 자료를 쓰지 않는다. 단지·공원 식재와 가로수 77,460그루는 타일별 인스턴스 파일(`tiles/trees/`)로 내보낸다(`sbg/grounds.py`; 외곽은 지도 자료, 나무 위치는 일반 식재).

- 기존 분석·자료·한계: [docs/buildings/seocho/DATA_AND_RESEARCH.md](docs/buildings/seocho/DATA_AND_RESEARCH.md)
- 설계(구 선택, 외곽 출처, 랜드마크, 수목): [docs/buildings/seocho/ARCHITECTURE.md](docs/buildings/seocho/ARCHITECTURE.md)
- 현황(자동 생성): [docs/buildings/seocho/INVENTORY.md](docs/buildings/seocho/INVENTORY.md)
- 검증·성능·미완성 항목: [docs/buildings/seocho/VALIDATION.md](docs/buildings/seocho/VALIDATION.md)

시험 구역: `--site beopjo`(법조단지), `samsung`(삼성타운·강남대로 서측), `banpo`, `jamwon`, `bangbae`, `yangjae`, `umyeon`(예술의전당), `naegok`. 뷰어 시점: "서초 전경", "서초 법조단지", "서초 삼성타운", "반포", "방배 골목", "양재", "예술의전당". 도로 타일을 다시 만든 뒤에는 B2(`build_building_db.py`)부터 다시 돌린다.

### 종로구 (`--district jongno`)

같은 파이프라인으로 종로구 전체(행정동 17개) 건물 22,128동을 세웠다. 모든 건물 스크립트에 `--district jongno`를 붙인다. 설정 `config/buildings_jongno.json`, DB `data/buildings_jongno/`, 출력 `output/buildings_jongno/`, 건물 ID `JN-`. 외곽 출처는 서초구와 같은 넷(OSM·CLSM·2018 조사 추정 사각형·대장 좌표).

- **궁궐·종묘·성곽·문화유산은 역사유산 레이어 몫**이다. 유산 레이어가 세운 건물과 그 부지 안의 건물 532동은 건물 레이어에서 뺀다(`sbg/heritage_link.py`, 목록 `reports/heritage_excluded.json`). 그래서 **유산 레이어(H2)를 먼저** 만든다.
- **한옥 3,494동**: 건축물대장의 목구조 + 흙기와 지붕 + 2층 이하 기록으로 판별하고, 유산 레이어의 목조 엔진을 주택 규모로 재사용해 실제 외곽 위에 곡면 기와지붕·창호·기단을 세운다(`sbg/hanok.py`). 지붕 형식은 OSM 태그가 없는 한 팔작·맞배 추정이다. 청와대 본관·관저·상춘재·춘추관도 같은 엔진(랜드마크).
- 출처 교차 검사(`sbg/consistency.py`): 필지 단위로 잘못 붙은 대장 행 12건, 지붕 구조물에 붙은 조사 층수 8건, 추정 외곽에 붙은 큰 건물의 대장 행 6건, 산림 안 무자료 건물의 4층 기본값 94건을 바로잡았다. OSM `type=building` 관계(그랑서울)를 읽는다(`osm.building_relations`). 타일·행정동별 한옥·유산 현황은 `python -I scripts/report_jongno_tiles.py`.

- 범위·자료·한계: [docs/buildings/jongno/DATA_AND_RESEARCH.md](docs/buildings/jongno/DATA_AND_RESEARCH.md)
- 설계(레이어 분담, 중복 제외, 한옥, 교차 검사): [docs/buildings/jongno/ARCHITECTURE.md](docs/buildings/jongno/ARCHITECTURE.md)
- 현황(자동 생성): [docs/buildings/jongno/INVENTORY.md](docs/buildings/jongno/INVENTORY.md)
- 검증·성능·미완성 항목: [docs/buildings/jongno/VALIDATION.md](docs/buildings/jongno/VALIDATION.md)

시험 구역: `--site gwanghwamun`, `bukchon`, `insadong`(익선동 포함), `seochon`, `daehakro`, `changsin`, `pyeongchang`(부암동 포함). 뷰어 시점: "종로 전경", "북촌 한옥마을", "북촌 골목", "익선동·인사동", "서촌", "광화문·세종대로", "대학로", "창신동 경사지", "평창동".

### 중구 (`--district junggu`)

같은 파이프라인으로 중구 전체(행정동 15개) 건물 13,277동을 세웠다. 모든 건물 스크립트에 `--district junggu`를 붙인다(Blender는 `-- --district junggu`). 설정은 `config/buildings_junggu.json`, DB는 `data/buildings_junggu/`, 출력은 `output/buildings_junggu/`, 건물 ID는 `JG-`로 시작한다. **유산 레이어(H2)를 먼저** 만든다: 덕수궁·숭례문·환구단·명동성당·구 서울역사 등은 유산 레이어가 세우고 건물 레이어는 겹치는 65동을 내지 않는다.

외곽 출처는 OSM 도형 6,237 · CLSM 판독 2,238 · **추정 사각형 4,800**(을지로 골목·남대문시장·신당·다산의 저층 밀집지)이다. 전용 형상(`sbg/landmarks_junggu.py`): 동대문디자인플라자(곡면 외피), 남산서울타워(축대·전망대·철탑, 구 경계 밖 30 m여서 `osm.include`로 포함), 서울시청 신청사(기운 유리면), 서울역(실제 외곽 세 동이 승강장 위에 선 선상역사, 승강장 14면·선로 포함, 용산구 쪽이어서 `osm.include`), 포스트타워(갈라진 타워), 장충체육관(돔), 남산골한옥마을(한옥 엔진). 외곽·높이는 자료값이고 곡률·기울기 같은 형태는 모형의 가정이며 실물의 재현이 아니다. 철거 중인 밀레니엄 힐튼 등 10동은 설정의 `exclude`에 사유와 함께 적어 뺐다.

- 기존 분석·자료·한계: [docs/buildings/junggu/DATA_AND_RESEARCH.md](docs/buildings/junggu/DATA_AND_RESEARCH.md)
- 설계(레이어 분담, 경계 밖 랜드마크, 전용 형상, 제외 목록): [docs/buildings/junggu/ARCHITECTURE.md](docs/buildings/junggu/ARCHITECTURE.md)
- 현황(자동 생성): [docs/buildings/junggu/INVENTORY.md](docs/buildings/junggu/INVENTORY.md)
- 검증·성능·미완성 항목: [docs/buildings/junggu/VALIDATION.md](docs/buildings/junggu/VALIDATION.md)

시험 구역: `--site sogong`(시청·소공·정동), `myeongdong`, `euljiro`, `namdaemun`, `station`(서울역·중림), `ddp`, `namsan`, `jangchung`, `sindang`, `yaksu`. 뷰어 시점: "중구 전경", "시청·소공동", "명동", "을지로·세운상가", "남대문시장", "서울역", "DDP", "남산·N서울타워", "장충동", "신당동", "약수·다산 경사지".

### 용산구 (`--district yongsan`)

같은 파이프라인으로 용산구 전체(행정동 16개) 건물 18,581동을 세웠다. 모든 건물 스크립트에 `--district yongsan`을 붙인다(Blender는 `-- --district yongsan`). 설정은 `config/buildings_yongsan.json`, DB는 `data/buildings_yongsan/`, 출력은 `output/buildings_yongsan/`, 건물 ID는 `YS-`로 시작한다. **유산 레이어(H2)를 먼저** 만든다.

- 외곽 출처는 OSM 도형 6,734 · CLSM 판독 3,451 · **추정 사각형 8,396**(후암·청파·해방촌·보광의 저층 밀집지)이다.
- 전용 형상(`sbg/landmarks_yongsan.py`): 국립중앙박물관(동·서관, 열린마당 지붕, 원형 홀 — OSM 부분 볼륨과 공식 높이 43.08 m), 전쟁기념관 본관(돔·열주)과 전사자명비 회랑. 용산역은 중구의 선상역사 모델로 승강장 6면·선로와 함께 선다. 아모레퍼시픽 본사는 OSM 부분 볼륨(개구부가 뚫린 큐브)을 110 m에 맞춰 세운다. 외곽·높이는 자료값이고 그 밖의 형태는 모형의 가정이며 실물의 재현이 아니다.
- **현재 도시만** 세운다(`time_layers`, `sbg/timeline.py`): 철거된 한남3구역의 옛 건물 63동은 빼고, 공사 중인 건물 11동은 표시해 두며, 용산국제업무지구 같은 계획 건물은 만들지 않는다. 구역 기록은 `reports/time_layers.json`.
- 서울역·남산서울타워는 중구 레이어가 이미 세웠으므로 용산구에서는 뺀다. 국립중앙박물관 본관은 유산 레이어가 관내 석탑의 건물로 잘못 잡고 있던 것을 고쳐(`config/heritage.json` `match.exhibit_buildings`) 건물 레이어가 세운다.
- 선로 위 건물 검사: `python -I scripts/check_rail.py --district yongsan` → `reports/rail_conflicts.json`.

- 기존 분석·자료·현황 조사: [docs/buildings/yongsan/DATA_AND_RESEARCH.md](docs/buildings/yongsan/DATA_AND_RESEARCH.md)
- 설계(요청 항목 대응, 시간 레이어, 포디엄 위 타워, 랜드마크, 철도): [docs/buildings/yongsan/ARCHITECTURE.md](docs/buildings/yongsan/ARCHITECTURE.md)
- 현황(자동 생성): [docs/buildings/yongsan/INVENTORY.md](docs/buildings/yongsan/INVENTORY.md)
- 검증·성능·실제/추정 구분·미완성 항목: [docs/buildings/yongsan/VALIDATION.md](docs/buildings/yongsan/VALIDATION.md)

시험 구역: `--site station`(한강로·용산역·전자상가), `museum`, `war`, `itaewon`, `hannam`, `huam`, `ichon`, `cheongpa`, `hyochang`. 뷰어 시점: "용산구 전경", "용산역·아이파크몰", "용산역 선로", "용산전자상가", "한강로 주상복합", "국립중앙박물관", "전쟁기념관", "이태원", "한남동", "후암동·해방촌 경사지", "이촌동 한강변", "청파동·남영동", "효창동·용문동".

### 구로구 (`--district guro`)

같은 파이프라인으로 구로구 전체(행정동 16개) 건물 15,700여 동을 세웠다. 모든 건물 스크립트에 `--district guro`를 붙인다. 설정 `config/buildings_guro.json`, DB `data/buildings_guro/`, 출력 `output/buildings_guro/`, 건물 ID `GR-`. 외곽 출처는 서초구와 같은 넷(OSM·CLSM·2018 조사 추정 사각형·대장 좌표).

- **행정동**: OSM 경계에는 항동(2020년 오류2동에서 분동)이 없어, 통계청 SGIS 경계를 가공한 vuski/admdongkor(CC BY 4.0)에서 16개 동을 꺼내 쓴다(`python -I scripts/prepare_guro_dongs.py`, B2 전에 한 번).
- **G밸리 지식산업센터**: 대장 주용도가 '공장'인 지식산업센터·아파트형공장은 업무시설로 분류한다(설정 `knowledge_industry`).
- **전용 형상**(`sbg/landmarks_guro.py`): 고척스카이돔(A, 타원 외피·흰 막 지붕·동서 트러스, 67.59 m), 디큐브시티(B, 저층부 + 42층 189.95 m 타워; 타워 평면은 항공사진 추정). 테크노마트·G-TOWER 등은 값·외관 보정. 외곽·높이는 자료값이고 곡률·막 범위·타워 위치는 모형의 가정이다.
- **구로공단**: 1단지(1967 준공) 범위는 시간 레이어의 역사 구역으로만 두고 옛 공장은 만들지 않는다. 건물별 산업 이력·개발 상태 필드는 `python -I scripts/report_guro_industrial.py`가 DB의 `industrial_heritage` 표로 쓴다.

- 기존 분석·자료·한계: [docs/buildings/guro/DATA_AND_RESEARCH.md](docs/buildings/guro/DATA_AND_RESEARCH.md)
- 설계(분류 규칙, 랜드마크, 공유 코드 수정, 시간 레이어, 산업 유산 표): [docs/buildings/guro/ARCHITECTURE.md](docs/buildings/guro/ARCHITECTURE.md)
- 현황(자동 생성): [docs/buildings/guro/INVENTORY.md](docs/buildings/guro/INVENTORY.md)
- 검증·성능·실제/추정 구분·미완성 항목: [docs/buildings/guro/VALIDATION.md](docs/buildings/guro/VALIDATION.md)

시험 구역: `--site gdigital`, `garibong`, `guro_station`, `sindorim`, `gocheok`, `guro_market`, `gaebong`, `oryu`, `hangdong`, `sugung`. 뷰어 시점: "구로구 전경", "구로디지털단지(G밸리)", "신도림역·디큐브시티", "고척스카이돔", "고척스카이돔 지붕", "구로역", "가리봉동", "구로시장·구로구청", "개봉동", "오류동", "항동".

### 금천구 (`--district geumcheon`)

같은 파이프라인으로 금천구 전체(행정동 10개) 건물 14,068동을 세웠다. 모든 건물 스크립트에 `--district geumcheon`을 붙인다. 설정 `config/buildings_geumcheon.json`, DB `data/buildings_geumcheon/`, 출력 `output/buildings_geumcheon/`, 건물 ID `GC-`.

- 외곽 출처는 OSM 도형 1,695 · CLSM 판독 4,148 · **추정 사각형 8,225**(독산·시흥 주거지)이다. 금천구는 공개 주소 좌표가 부족해 건축물대장 5,273행이 도형에 이어지지 못했고, 2018 조사에 층수가 없는 건물도 추정 사각형으로 세운다(`survey2018.unknown_floors`, 층수는 대장 대조 또는 주변 중앙값).
- **G밸리**: 대장상 '공장'인 지식산업센터 151동은 전용 생성기 `kic`(저층부 로비·상가·하역장, 사용승인 연도별 세 세대의 입면), 5층 이하 공장·창고 233동은 `factory`(골강판·셔터·박공 지붕)로 세운다(`sbg/landmarks_geumcheon.py`, 재질 `sbg/facade_geumcheon.py`). 입면·색은 유형의 가정이고 실제 입면이 아니다.
- **전용 형상**: 금천구청 본관(`civic`), 금나래아트홀(`arts_hall`), 호압사 전각 6동(`temple`: 유산 레이어의 목조 엔진에 단청·기와·창호 재질, `sbg/temple.py`). 호압사의 전각 이름 배정은 배치·규모에 따른 추정이다.
- **장면 레이어** `output/scene_geumcheon/` (`python -I scripts/build_geumcheon_scene.py`, `sbg/scene_geumcheon.py`): 건물이 아닌 것을 같은 타일 형식으로 낸다 — 경부선·1호선 지상 선로 39구간과 승강장 8면(구로구 쪽은 구 경계에서 잘라 구로구 철도 레이어가 잇는다), 서울 호암산성의 한우물·석구상·표지(**성벽은 도형 자료가 없어 만들지 않음**), 시흥동 은행나무·시흥행궁터 표지(건물 복원 없음), 등산로·호암늘솔길·안양천 자전거길·보행 교량, 운동시설, 정류장·지하철 출입구·송전탑, 호암산 산림 21,728그루. 신안산선은 2026-12 현재 미개통이라 만들지 않았다.

- 기존 분석·자료·조사: [docs/buildings/geumcheon/DATA_AND_RESEARCH.md](docs/buildings/geumcheon/DATA_AND_RESEARCH.md)
- 설계(요청 항목 대응, 공유 코드의 선택형 수정, 유형 생성기, 사찰, 장면 레이어): [docs/buildings/geumcheon/ARCHITECTURE.md](docs/buildings/geumcheon/ARCHITECTURE.md)
- 현황(자동 생성): [docs/buildings/geumcheon/INVENTORY.md](docs/buildings/geumcheon/INVENTORY.md)
- 검증·성능·실제/추정 구분·미완성 항목: [docs/buildings/geumcheon/VALIDATION.md](docs/buildings/geumcheon/VALIDATION.md)

시험 구역: `--site gvalley_station`, `gvalley3`, `gvalley_south`, `doksan_station`, `office`(금천구청), `doksan_res`, `siheung`, `yutong`, `hoapsa`, `hoamsanseong`, `anyangcheon`. 뷰어 시점: "금천구 전경", "G밸리 가산디지털단지역", "G밸리 3단지 지식산업센터", "가산 아울렛(현대·마리오·W몰)", "독산역·독산1동", "금천구청·금나래아트홀", "안양천·경부선(금천구청역)", "독산동 주거지", "시흥동 은행나무·시흥행궁터", "시흥유통상가", "호암산 전경", "호압사", "호암산성 한우물".

### 영등포구 (`--district yeongdeungpo`)

같은 파이프라인으로 영등포구 전체(행정동 18개) 건물 14,729동을 세웠다. 모든 건물 스크립트에 `--district yeongdeungpo`를 붙인다. 설정 `config/buildings_yeongdeungpo.json`, DB `data/buildings_yeongdeungpo/`, 출력 `output/buildings_yeongdeungpo/`, 건물 ID `YD-`. 외곽 출처는 OSM 2,962 · CLSM 7,075 · 2018 조사 추정 사각형 3,559 · 대장 좌표 추정 사각형 1,133이다(여의도는 거의 전부 OSM 실제 외곽). 건축물대장 주 건물의 절반 이상은 형상 자료가 없어 신길·대림·도림의 저층 주거지는 실제보다 성기다.

- **여의도 랜드마크 6건은 입면까지 형상으로 만든 2세대 모델**이다(`sbg/landmarks_yeouido.py`): 63스퀘어(금색 패널 8,400여 장, 샤프트, 간판, 안테나), 파크원 타워 1·2(가로 띠 입면, 붉은 대형 기둥과 보, 코어 동), One·Two·Three IFC(기울어진 면의 결정체), 국회의사당(열주, 창 홈, 경선 줄이 돋은 돔), KBS 본관(기둥 열과 내민 지붕 판), FKI타워(층마다 접힌 외벽). 텍스처 없이 설정의 PBR 재질(`materials`: 유리·금속·도장)과 면별 색을 쓴다. 높이·치수는 문헌과 지도 자료, 구성은 사진 판독, 나머지는 가정이며 건물마다 구분해 적었다. 검수 렌더는 `blender/render_landmark.py`로 만든다(`output/buildings_yeongdeungpo/landmarks/`).
- 더현대 서울·영등포역(선상역사 + 백화점 동)·타임스퀘어 등은 1세대 모델(`sbg/landmarks_yeongdeungpo.py`: 전용 실루엣 + 공유 텍스처)이다.
- **문래동 양식 구역**(`style_zones`, `sbg/zones.py`): 문래동1–4가의 2005년 이전 저층 건물 582동에 철공소 양식을 준다. 어느 건물이 창작 공간인지의 자료는 없어 그 양식은 건물 ID 해시로 고른다.

- 범위·자료·조사·한계: [docs/buildings/yeongdeungpo/DATA_AND_RESEARCH.md](docs/buildings/yeongdeungpo/DATA_AND_RESEARCH.md)
- 설계(도시 유형, 랜드마크 모델, 재질, 양식 구역, 공유 코드 변경): [docs/buildings/yeongdeungpo/ARCHITECTURE.md](docs/buildings/yeongdeungpo/ARCHITECTURE.md)
- 랜드마크 재설계 기록과 검수표: [docs/buildings/yeongdeungpo/LANDMARKS.md](docs/buildings/yeongdeungpo/LANDMARKS.md)
- 현황(자동 생성): [docs/buildings/yeongdeungpo/INVENTORY.md](docs/buildings/yeongdeungpo/INVENTORY.md)
- 검증·성능·미완성 항목: [docs/buildings/yeongdeungpo/VALIDATION.md](docs/buildings/yeongdeungpo/VALIDATION.md)

시험 구역: `--site finance`, `assembly`, `kbs`, `sixtythree`, `station`, `mullae`, `dangsan`, `yangpyeong`, `seonyudo`, `singil`, `daerim`, `dorim`. 뷰어 시점: "영등포구 전경", "여의도 한강 원경", "여의도 금융지구", "IFC·파크원", "63스퀘어", "국회의사당", "KBS·FKI타워", "영등포역·타임스퀘어", "문래동 철공소 골목", "당산동", "양평동", "선유도", "신길뉴타운", "대림동", "도림동".

## 웹에서 보기

```powershell
python -m http.server 8765 --bind 127.0.0.1
```

브라우저에서 `http://127.0.0.1:8765/web/` 을 연다. 게임에 넣을 때는 [web/seoul-terrain.js](web/seoul-terrain.js)의 `SeoulTerrain` 클래스만 가져가면 된다(사용법은 파일 머리말).

## 폴더

```
config/    project.json (지형), roads.json (도로 등급별 치수, 종단 가정, 구조물 치수, 시험 구간),
           heritage.json (유적 목록·경계·왕릉 석물·건물별 출처·추정 치수·역사 레이어)
srg/       도로: network 그래프  alignment 선형  profile 종단고도  surface 노면  structures 구조물
           assemble 조립  export 타일  observe 표고점  palette 재질
shg/       역사유산: khs 공식기록  registry 레지스트리  osm 도형  sites 대응·조립·내보내기  timber 목조건축
           walls 성벽·담장·토성  tombs 왕릉  ancient 고대  modern 근대  nature 수목·지면  props 석물원형
           textures PBR 텍스처  materials 재질  mesh 기하  glb 내보내기  terrain 지면
stg/       coords 좌표  dem 래스터  contour 등고선→지형  vector 경계·수역  compose 합성
           quality 품질  tiling 타일·수면  clip 시 경계 절단  mesh 메시  material 색
           glb 내보내기  shp 읽기
scripts/   fetch_data, build_dem, build_tiles, validate, build_roads, validate_roads,
           fetch_heritage, build_heritage, validate_heritage, report_heritage
blender/   build_terrain.py, build_roads.py, build_heritage.py
sbg/       건물: sources 원본  match 대장↔도형 대조  classify 유형·높이  db 데이터베이스  terrain 지반고  roads 도로 점유
           style 양식  facade 텍스처  generate 형상  mesh 삼각형  glb 내보내기
web/       seoul-terrain.js, seoul-roads.js, seoul-heritage.js, seoul-buildings.js (게임 통합 모듈), index.html (뷰어)
tests/     test_coords.py
data/      raw(원본, 수정 금지) / processed / tiles / roads
output/    blend / glb(lod0~3, water, manifest.json, districts.json) / preview / reports / roads(blend, glb, preview, reports)
           heritage(textures, props, tiles/lod0~2, tiles/instances, sites, blend, preview, reports, registry.json, manifest.json)
docs/      ARCHITECTURE.md, DATA_SOURCES.md, VALIDATION.md, roads/, heritage/
```
"# seul" 
