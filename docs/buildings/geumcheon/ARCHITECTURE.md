# 금천구 — 설계 (다른 구와 다른 점)

기본 구조는 [건물 레이어 설계](../ARCHITECTURE.md)와 같다. 여기에는 금천구에서 더한 것만 적는다. 모든 건물 스크립트에 `--district geumcheon`을 붙인다. 설정 `config/buildings_geumcheon.json`, DB `data/buildings_geumcheon/`, 건물 출력 `output/buildings_geumcheon/`(ID `GC-`), 장면 출력 `output/scene_geumcheon/`(ID `GCS-`).

## 1. 요청서의 항목과 이 프로젝트의 대응

| 요청 | 대응 | 레이어 |
|---|---|---|
| 전 행정구역 10개 동 | 구 경계 안 건물 14,068동, 타일 63개 | 건물 |
| G밸리 지식산업센터 / 옛 공장 구분 | 유형 전용 생성기 `kic`(151동, 세대 3단계), `factory`(233동) | 건물 |
| 금천구청·금나래아트홀 | 전용 형상 `civic`, `arts_hall` | 건물 |
| 호압사 | 전각 6동을 실제 외곽 위에 목조 엔진 + 단청 재질(`temple`), 석탑·범종 | 건물 + 장면 |
| 서울 호암산성 | 한우물·석구상·표지. **성벽은 만들지 않음**(도형 자료 없음) | 장면 |
| 시흥행궁 역사공간 | 은행나무 1그루(지도 위치), 행궁터 표지(위치 추정). 건물 복원 없음 | 장면 |
| 호암산 지형·산림 | 지형은 기존 레이어. 산림 수목 21,728그루(토지피복 + 경사) | 장면 |
| 안양천 | 수면·둔치는 기존 지형. 자전거길·둑길·보행 교량·운동시설 | 장면 |
| 경부선·1호선 | 지상 선로 39구간, 승강장 8면, 전철주 (구 경계에서 자름) | 장면 |
| 7호선·경부고속선·신안산선 | 지하이거나 미개통: 만들지 않고 기록만 | — |
| 가로 시설물 | 정류장 346, 지하철 출입구 16, 송전탑 6, 안내판 103 (지도 위치). 가로수·가로등·횡단보도는 기존 건물·도로 레이어 | 장면 |
| 타일·LOD | 500 m 타일 lod0/lod1 + 1 km far, 수목 인스턴스 | 건물 + 장면 |

요청서의 폴더 구조(Gasan_Digital_Complex 등 구역별 GLB) 대신 기존 프로젝트의 **위치 타일** 구조를 그대로 쓴다. 구역별로 보려면 시험 구역(`--site gvalley_station`, `gvalley3`, `gvalley_south`, `doksan_station`, `office`, `doksan_res`, `siheung`, `yutong`, `hoapsa`, `hoamsanseong`, `anyangcheon`)을 쓴다.

## 2. 공유 코드에 넣은 선택형 수정 (설정 키가 없으면 동작이 같다)

| 파일 | 키 | 내용 |
|---|---|---|
| `sbg/extra.py` | `survey2018.unknown_floors` | 층수가 없는 2018 조사 건물도 추정 사각형으로 세운다. 층수는 대장 대조 또는 주변 중앙값 |
| `scripts/build_building_db.py` | `landmarks[].where` | 용도·층수·연도·면적·행정동으로 유형 전용 생성기의 대상을 고른다 |
| `scripts/build_buildings.py` | `extra_textures` | `write_textures()`를 가진 모듈의 재질을 구 출력 폴더에 쓴다 |
| `sbg/grounds.py` | `trees.keep_clear` | [E, N, 반지름] 원 안에는 일반 식재를 하지 않는다 |
| `sbg/landmarks.py` | — | `landmarks_geumcheon` 모델 등록 |
| `web/index.html` | — | 시점 13개, 레이어 2줄, 장면 요소 정보창(`b.scene`) |

`knowledge_industry`(대장 '공장' 중 6층 이상·지식산업센터를 업무시설로 분류)는 구로구 세션이 넣은 규칙을 그대로 쓴다.

## 3. 건물 유형 전용 생성기 (`sbg/landmarks_geumcheon.py`, 재질 `sbg/facade_geumcheon.py`)

- **`kic` 지식산업센터.** 대상은 대장 주용도가 '공장'이면서 업무시설로 분류된 5층 이상 건물과 이름으로 확인되는 건물. 저층부(1~3층)는 도로 모형에서 가장 가까운 면에 로비, 다른 도로 쪽 면에 상가, 뒷면에 하역 셔터·차량 진출입구(`gv_dock`)를 두고 캐노피를 단다. 상부는 큰 최근 건물에서 1~3 m 후퇴한다. 사용승인 연도로 세대를 나눈다: 2006년 이전 알루미늄 패널(`gv_alu`)·띠창, 2006~2014 혼합, 2015년 이후 핀이 달린 커튼월(`gv_fin`). 유리·패널 색은 건물 ID로 고른다. 옥상에 설비 코어와 냉각탑.
- **`factory` 기존 공장·창고.** 대상은 산업 분류의 5층 이하 건물. 골강판 외벽(`gv_corrugated`), 도로 쪽 셔터(`gv_shutter`), 2층 이하이거나 대장 지붕이 금속·경사이면 박공 지붕(폭 26 m를 넘으면 연속 박공), 그 밖은 평지붕과 물탱크.
- **`civic` 금천구청 본관, `arts_hall` 금나래아트홀.** 외곽·층수·높이는 자료값, 입면 구성은 가정(설정의 `estimates`).
- 유형 생성기는 랜드마크 장치를 빌려 쓰므로 DB의 `landmark`가 `gvalley_kic` / `old_factory`이고 설정에 `rule: true`로 구분해 두었다.

## 4. 사찰 (`sbg/temple.py`)

호압사 전각은 OSM에 외곽 여섯 동이 그려져 있다(이름은 '호암사'로 잘못 적혀 있다). 종로구 한옥(`sbg/hanok.py`)과 같은 목조 엔진(`shg/timber.py`)을 쓰되, 민가용 맨 목재 대신 유산 레이어의 **단청·석간주 기둥·창호·기와·화강석** 재질을 `tp_*` 텍스처로 써서 사찰 전각으로 세운다. lod0는 엔진의 최고 상세(서까래·공포대·기둥·문)다. 어느 외곽이 어느 전각인지는 배치와 규모로 정한 **추정**이고 이름에 '(추정 배정)'을 붙였다. 화장실 동(OSM amenity=toilets)은 한옥 모형을 쓰지 않는다.

## 5. 장면 레이어 (`sbg/scene_geumcheon.py`, `scripts/build_geumcheon_scene.py`)

건물이 아닌 것을 건물 레이어와 **같은 타일 형식**으로 내보낸다. 그래서 `web/seoul-buildings.js`가 그대로 스트리밍·LOD·선택을 처리하고 뷰어에는 레이어 한 줄만 더했다. 재질은 텍스처 없는 정점 색 두 개뿐이다.

- **철도**: OSM 지상 선로(터널·고가 제외)를 구 경계까지 그린다(이웃 구의 철도 레이어와 겹치지 않게). 높이는 경계 밖 250 m 구간까지 읽어 평활한다. 레일 높이는 지형을 약 300 m로 평활한 값(지반 위 0.42 m 이상), 도상·레일은 표준 치수. 전철주는 경부선 본선에 50 m마다, 옆 선로와 겹치지 않는 쪽에 세운다. 승강장은 OSM 외곽을 레일 위 1.1 m로 올리고 지붕을 씌운다.
- **유적**: 한우물은 OSM 연못 외곽(공식 치수와 일치). 지형 메시를 파내지 않으므로 갓돌과 수면을 주변 최고 지반 위에 수평으로 둔다. 석구상은 공개 치수의 덩어리 모형. 호암산성 표지·시흥행궁터 표지는 "만들지 않은 것"을 설명하는 표지다.
- **탐방로**: 등산로·계단·데크·자전거길·공원 보행로를 지형 위에 얹는다. 도로변 보도(이름 없는 footway)는 도로 레이어 몫이라 뺀다. 보행 교량의 상판은 양 끝 지반을 잇고, 계단이 붙은 육교는 지반 + 5.2 m.
- **산림**: 토지피복의 수목 격자(가장자리 1칸 제외)에 8.5 m 흩뜨린 격자. 경사가 급할수록, 표고 330 m 위에서 성기게 두고, 잣나무 산림욕장 일대(추정 범위)는 침엽수 85 %. 건물 4 m, 탐방로·유적 주변은 비운다. 공원·소규모 숲은 건물 레이어의 일반 식재가 맡는다.
- 눌러 보면 요소마다 위치 근거(OSM id 또는 '추정 위치')와 어느 치수가 공개값이고 어느 것이 모형값인지 나온다.

## 6. 시간 레이어

`time_layers`: 옛 구로공단 2·3단지는 역사 구역으로 기록만 하고(1960~70년대 공장은 도형이 없어 만들지 않음), 신안산선 신독산역 출구 공사와 미확인 공사 구역 두 곳은 공사 중으로 적는다. `reports/time_layers.json`.

## 7. 실행 순서

```
python -I scripts/prepare_geumcheon_dongs.py
python -I scripts/fetch_buildings.py --district geumcheon
python -I scripts/build_building_db.py --district geumcheon      # 약 10분
python -I scripts/build_buildings.py --district geumcheon        # 약 4분
python -I scripts/validate_buildings.py --district geumcheon ; python -I scripts/report_buildings.py --district geumcheon
python -I scripts/check_rail.py --district geumcheon
python -I scripts/build_geumcheon_scene.py                       # 약 30초
```
