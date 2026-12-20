# 중구 건물 — 설계 (강남·서초·종로와 다른 점)

파이프라인·DB·타일·GLB·웹 모듈은 강남구([../ARCHITECTURE.md](../ARCHITECTURE.md)), 외곽 출처 넷(OSM·CLSM·2018 조사·대장 좌표)과 수목은 서초구([../seocho/ARCHITECTURE.md](../seocho/ARCHITECTURE.md)), 유산 레이어와의 중복 제외·한옥·출처 교차 검사는 종로구([../jongno/ARCHITECTURE.md](../jongno/ARCHITECTURE.md))와 같다. 이 문서는 중구를 위해 **추가한 것**만 적는다. 추가분은 모두 구 설정(`config/buildings_junggu.json`)에 해당 키가 있을 때만 동작한다.

```
python -I scripts/fetch_buildings.py    --district junggu
python -I scripts/build_heritage.py                         # 유산 레이어가 먼저 있어야 한다 (H2)
python -I scripts/build_building_db.py  --district junggu
python -I scripts/build_buildings.py    --district junggu   [--site myeongdong]
python -I scripts/validate_buildings.py --district junggu   [--site myeongdong]
python -I scripts/report_buildings.py   --district junggu
blender -b --factory-startup --python blender/build_buildings.py -- --district junggu [--site ddp]
```

| | 중구 |
|---|---|
| DB | `data/buildings_junggu/buildings.sqlite` |
| 출력 | `output/buildings_junggu/` (타일 `tiles/lod0·lod1·far·info·collision·trees`, `manifest.json`, `reports/`) |
| 문서 | `docs/buildings/junggu/` |
| 수동 수정 | `config/building_overrides_junggu.json` (없음), 설정의 `landmarks[]`·`exclude` |
| 건물 ID | `JG-…` (`W`/`R` OSM, `C` CLSM, `S` 2018 조사 사각형, `L` 대장 좌표 사각형) |
| 시험 구역 | `sogong`(시청·소공·정동), `myeongdong`, `euljiro`(세운상가 포함), `namdaemun`, `station`(서울역·중림), `ddp`, `namsan`, `jangchung`, `sindang`(황학 포함), `yaksu`(청구·다산) |

## 1. 레이어의 역할 분담 (현재 도시)

| 무엇 | 어느 레이어 | 근거 |
|---|---|---|
| 덕수궁(전각 42동·담장), 숭례문, 환구단, 명동성당, 구 서울역사(문화역서울284), 한국은행 화폐박물관, 정동교회, 약현성당, 서울시의회(구 국회의사당), 서울시립미술관(구 대법원) 등 지정·등록 건조물, 한양도성 남산 구간 | 역사유산 `shg/` (`output/heritage`) | 국가유산청 기록 + OSM 도형. 중구 등록 43건 중 30건이 모델, 나머지는 위치 핀 |
| 현대 랜드마크 (DDP, 남산서울타워, 시청 신청사, 서울역 민자역사, 포스트타워, 장충체육관 …) | 건물 `sbg/` + 전용 형상 (`sbg/landmarks_junggu.py`, `sbg/landmarks.py`) | OSM 도형·부분 볼륨, 대장 높이 |
| 남산골한옥마을·한국의집 한옥, 대장상 목구조·기와 주택 | 건물 `sbg/` + `sbg/hanok.py` (종로구의 한옥 엔진) | 대장, OSM 도형 |
| 그 밖의 모든 건물 | 건물 `sbg/` 일반 생성기 | 대장·OSM·CLSM·2018 조사 |
| 지형(남산 포함)·도로 | `stg/`, `srg/` | 그대로 (건드리지 않음) |

유산 레이어가 세운 건물과 외곽이 30 % 넘게 겹치거나 유산 부지 경계(덕수궁, 환구단) 안에 중심이 든 건물은 건물 레이어에서 빠진다(`heritage_exclusion`, 종로구와 같은 규칙). 목록은 `output/buildings_junggu/reports/heritage_excluded.json`.

**시간 레이어.** 건물 레이어는 *현재 도시*다. 사라졌거나 철거 중인 건물은 넣지 않는다(§5의 `exclude`: 밀레니엄 힐튼). 과거 구조물(소의문 터, 환구단 본단 터)은 유산 레이어의 `registry.json` `historical`에 위치 핀으로만 있고 기본으로 꺼져 있다.

## 2. 구 경계 밖의 랜드마크 (`osm.include`, `sbg/sources.py`)

남산서울타워는 남산 능선의 구 경계에서 약 30 m 용산구 쪽(용산동2가)에 서 있다. 중구의 경관을 이루는 건물이므로 `osm.include`에 OSM ID를 적어 포함했다. 포함된 건물 도형 안에 든 `building:part`도 함께 읽는다. 검증은 이 건물의 `outside_district`를 오류가 아닌 정보로 남긴다. 서울역 복합역사(OSM relation/7307085, 용산구 동자동 한강대로 405)도 같은 방법으로 포함했다: 외곽의 6 %만 중구 안이다. 이 relation은 외곽 고리 3개(남측동·본관·북측동)로 되어 있는데 기존 파서는 가장 큰 고리 하나만 읽었으므로, `osm.split`에 적은 relation은 고리마다 건물 하나(`relation/7307085-1`…`-3`, 남→북)로 읽는다. 나중에 용산구 건물 레이어를 만들면 이 건물들이 겹치므로 그쪽에서 빼거나 여기서 `include`를 지운다.

## 3. 랜드마크 전용 형상 (`sbg/landmarks_junggu.py`)

`landmarks[]` 항목의 `model`이 형상 생성기를 고른다. 위치·외곽·높이·층수는 다른 건물과 같은 자료에서 오고, "가정" 열은 실측이 아니다. 모델이 자료를 찾지 못하면 일반 생성기로 돌아간다. `class`는 요청서의 품질 등급이다.

| 모델 | 대상 (등급) | 자료에서 오는 것 | 가정 |
|---|---|---|---|
| `blob` | 동대문디자인플라자 (A) | 외곽 OSM relation/10647068 (22,634 ㎡, 실제의 굽은 평면 그대로), 높이 29.0 m·4층 대장 | 벽이 지붕으로 말려 올라가는 어깨 반경 15 m, 평면이 깊은 곳일수록 높아지는 비율 0.34, 패널 색. 삼각형마다 밝기를 달리해 금속 패널처럼 보이게 했다. 개구부, 잔디 지붕, 지하 광장, 다리는 없음 |
| `mast_tower` | 남산서울타워 (A) | 기단 건물 외곽, 축대 반경, 전망대 두 단의 높이(88–100 m, 100–112 m)와 반경, 최고 높이 236.7 m — 모두 OSM `building:part` | 축대가 아래로 갈수록 35 % 굵어짐, 철탑 굵기와 적·백 띠 |
| `wave` | 서울특별시청 신청사 (A) | 외곽 OSM, 13층 53.5 m 대장, 앞면 방향(옛 청사 도형의 중심 쪽) | 유리 앞면이 위로 갈수록 9 m 내밀고 꼭대기에서 둥글게 말리는 형태 |
| `station` | 서울역 본관 (A)·남측동·북측동·연결부 (B) | 세 동의 외곽(OSM relation 고리), 층수(2018 조사: 본관 5·남측 6·북측 3층), 승강장 14면의 외곽과 선로(OSM 원자료 `data/raw/buildings/osm/junggu_station_map.osm`), 선로 위에 지어졌다는 사실(OSM: 아래 선로가 `covered=yes`) | 선로 위 바닥 높이 9 m, 높이(층수 환산), 기둥 배치, 역사 밖 승강장 지붕, 광장 쪽 차양 7 m, 입면·색 |
| `split` | 서울중앙우체국 포스트타워 (B) | 외곽, 21층 (OSM) | 높이의 48 %에서 둘로 갈라져 꼭대기에서 길이의 24 %만큼 벌어지는 형태. 도형 전체를 타워로 세움 |
| `dome` (기존) | 장충체육관 (B) | 외곽 OSM, 높이 26.5 m 대장 | 돔이 높이에서 차지하는 비율 0.42 |
| `hanok` (종로구 엔진) | 남산골한옥마을·한국의집 22동 (B) | 외곽 OSM/CLSM/조사 | 층수 1, 지붕 형식 |

LOD: `lod0`(DDP 격자 5 m·어깨 등고선 6줄, 타워 32각) · `lod1`(10 m·3줄, 16각) · `far`(24 m, 10각, 정점색). 어느 단계에서나 실루엣(곡면 외피, 축대와 전망대, 기운 유리면)이 남는다.

외관만 지정(등급 B·C, 형상은 일반 생성기): 서울스퀘어(적갈색 격자창), 롯데백화점 본점·롯데호텔 본관·신관, 신세계백화점 본관·신관, 서울도서관(옛 시청사), 두산타워, SK T타워, 센터원, 페럼타워, 시그니쳐타워, 파인에비뉴, 서울파이낸스센터, 더플라자, 프레스센터, 신라호텔, 국립극장 해오름·달오름, 세운상가군 7동, 평화시장, 동대문 쇼핑몰 4동. 실물의 재현이 아니다.

### 3-1. 서울역 (`station`)

서울역은 선로 위에 지은 역사다(OSM에서 역사 아래 선로가 `covered=yes`, 승강장 14면이 역사 밑으로 이어진다). 복합역사 relation의 고리 셋과 연결부 2동을 각각 `model: "station"`으로 세운다.

| 부분 | 어떻게 |
|---|---|
| 선로 위 부분 | 외곽 중 선로 구역(승강장 외곽 + 선로 2.6 m 버퍼를 6 m로 닫은 영역) 위에 있는 부분은 기둥 위에 선다. 바닥판 밑면은 동 아래 가장 낮은 지면 + 9 m(가정). 기둥 1.3 m 각, 승강장 중심선을 따라 16 m마다와 가장자리를 따라(선로 위는 피함) |
| 지면 부분 | 선로 구역 밖(본관의 광장 쪽 전면과 서부역 쪽)은 땅에서 바닥판까지 로비 층(유리), 그 위로 같은 입면 |
| 위층 | 바닥판 띠(1.6 m) 위로 층수에 맞춘 입면: 본관 유리 커튼월, 남측동 띠창, 북측동 패널. 평지붕과 난간 |
| 승강장 | OSM 외곽을 25 m 조각으로 나눠 조각마다 지면 + 1.05 m 높이의 판, 가장자리 노란 선(lod0). 역사 밖으로 나온 조각에는 지붕(판 + 4.4 m, 가정)과 기둥 |
| 선로 | OSM 선로(지상·`covered`, 지하·계획선 제외)를 폭 3 m 도상과 레일 두 줄(lod0)로, 지면을 따라 |
| 나눠 그리기 | 승강장·선로는 남측동(타일 `E1970_N5500`)과 본관(타일 `E1970_N5505`)이 `rail` 상자로 나눠 그린다. 타일 밖으로 150 m 넘게 나가는 형상이 없고 두 번 그리지 않는다 |
| far | 동마다 외곽 각기둥(선로 위 부분은 바닥판부터) |

높이는 근거가 층수뿐이다: 2000년 서울시 계획의 높이 제한(옛 역사 돔 하단 이하)은 돔 하단의 수치를 찾지 못해 확인하지 않았다. 본관 26 m·남측동 27 m·북측동 19 m는 선로 위 바닥 9 m에 층고를 더한 추정이다. 같은 단계에서 바로잡은 주변 도형: 본관과 북측동 사이 틈의 CLSM 조각(8층 대장 행이 붙어 지붕 위로 솟음)은 `exclude`, 광장 쪽 OSM 지붕 2개(`building=roof`)에 붙은 대장 행(운전보안시설 2층 16.7 m)은 버리고 8 m 지붕으로.

**수동 교정한 값** (`landmarks[].floors/height`, 출처 표시 `landmark_estimate`):

| 건물 | 자동 값 | 교정 | 이유 |
|---|---|---|---|
| 롯데백화점 본점 | 37층 150.2 m | 14층 68 m (추정) | 같은 필지(소공동 1)의 호텔 고층부 행이 붙었다. 14층은 일반 자료이며 대장으로 확인하지 못함 |
| 국립극장 해오름극장 | 2층 8.5 m | 4층 30 m (추정) | 부속 건물의 대장 행이 붙었다 |
| 서울신라호텔 | 3층 | 20층 (OSM `building:levels`), 높이 83.2 m (OSM 부분 볼륨) | 저층 부속동의 대장 행이 붙었다 |

## 4. 한옥 (`hanok.uses`, `sbg/hanok.py`)

종로구의 판별(대장: 목구조 + 흙기와 + 2층 이하)을 그대로 쓰되, 중구는 `uses: ["residential", "cultural_other"]`로 **주거·문화 용도만** 목조 한옥 모델로 세운다. 을지로·충무로의 목조 기와 상가주택(근린생활·판매 용도)은 일반 생성기에 대장의 경사 기와지붕을 얹는다: 길가 입면이 상점 전면이지 한옥 창호가 아니기 때문이다. 키가 없는 종로구는 전과 같다.

## 5. 제외 목록 (`exclude`, `scripts/build_building_db.py`)

검증이나 조사에서 틀린 것으로 드러난 도형을 건물 ID와 사유로 적어 DB에 넣지 않는다.

| 대상 | 사유 |
|---|---|
| CLSM 판독 도형 3동, 2018 조사 사각형 4동 | 청계천 등 수면 위 (검증 `in_water`) |
| 2018 조사 사각형 1동 | 구 경계 밖 (검증 `outside_district`) |
| 밀레니엄 힐튼 서울 (OSM way/305453132) | 2022년 말 영업 종료, 2025년부터 해체 공사 중으로 보도됨 → 현재 도시에 없음 |
| OSM way/1559930374 (을지로4가) | 이름·층수 없이 `height=166`만 있고 대장 행이 없다. 준공과 높이를 확인하지 못함 |

## 6. 도로·지형과의 관계

- 공통 규칙 `road_clearance`가 적용된다(차도·보도에 걸친 건물을 3 m 안에서 평행이동). 을지로·남대문시장·신당동의 골목은 도로 모형의 등급 기본 폭이 실제보다 넓어 이동이 많다(수치는 [VALIDATION.md](VALIDATION.md)). 도로 엔진과 도로 타일은 건드리지 않았다.
- 건물 바닥은 건물 레이어의 지반 조회(도로 보정이 반영된 지형)에서 온다: 벽은 외곽 아래 가장 낮은 지면 밑 0.6 m까지 내려가므로 남산 기슭·약수·다산의 경사지에서 뜨지 않는다. 경사가 큰 부지는 검증의 `steep_site`에 남는다.
- 서울역 구내(승강장·선로)만 역사 모델(§3-1)이 함께 그린다. 그 밖의 철도, 서울로7017, 청계천 수면, 남산 케이블카·산책로·성곽은 건물 레이어의 대상이 아니다.

## 7. 웹·Blender

- `web/index.html`: `BUILDING_LAYERS`에 `['중구', '../output/buildings_junggu/']`, 시점 11개(중구 전경, 시청·소공동, 명동, 을지로·세운상가, 남대문시장, 서울역, DDP, 남산·N서울타워, 장충동, 신당동, 약수·다산 경사지). 덕수궁·숭례문은 유산 레이어의 `?site=deoksugung`, `?site=sungnyemun`.
- Blender: `output/buildings_junggu/blend/junggu_buildings.blend`, 렌더 `output/buildings_junggu/preview/blender_*.png` (시점은 설정의 `blender_views`, 웹 시점과 같은 좌표).
