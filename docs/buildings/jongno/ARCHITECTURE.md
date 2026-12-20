# 종로구 건물 — 설계 (강남·서초와 다른 점)

파이프라인·DB·타일·GLB·웹 모듈은 강남구([../ARCHITECTURE.md](../ARCHITECTURE.md)), 외곽 출처 넷(OSM·CLSM·2018 조사·대장 좌표)과 수목은 서초구([../seocho/ARCHITECTURE.md](../seocho/ARCHITECTURE.md))와 같다. 이 문서는 종로구를 위해 **추가한 것**만 적는다. 모두 구 설정(`config/buildings_jongno.json`)에 해당 키가 있을 때만 동작하므로 다른 구의 결과는 바뀌지 않는다(강남구 타일 3개 1,511동을 메모리에서 다시 만들어 삼각형 수가 전과 같음을 확인).

```
python -I scripts/fetch_buildings.py    --district jongno
python -I scripts/build_heritage.py                         # 유산 레이어가 먼저 있어야 한다 (H2)
python -I scripts/build_building_db.py  --district jongno
python -I scripts/build_buildings.py    --district jongno   [--site bukchon]
python -I scripts/validate_buildings.py --district jongno   [--site bukchon]
python -I scripts/report_buildings.py   --district jongno
blender -b --factory-startup --python blender/build_buildings.py -- --district jongno [--site bukchon]
```

| | 종로구 |
|---|---|
| DB | `data/buildings_jongno/buildings.sqlite` |
| 출력 | `output/buildings_jongno/` (`reports/heritage_excluded.json` 추가) |
| 문서 | `docs/buildings/jongno/` |
| 수동 수정 | `config/building_overrides_jongno.json` (없음) |
| 건물 ID | `JN-…` |
| 시험 구역 | `gwanghwamun`, `bukchon`, `insadong`(익선동 포함), `seochon`, `daehakro`, `changsin`, `pyeongchang`(부암동 포함) |

## 1. 세 레이어의 역할 분담 (현재 도시)

| 무엇 | 어느 레이어 | 근거 |
|---|---|---|
| 궁궐·종묘·사직단·문묘·운현궁·동관왕묘의 모든 건물, 성곽·성문, 지정·등록 건조물 | 역사유산 `shg/` (`output/heritage`) | 국가유산청 기록 + OSM 도형, 목조 엔진 LOD 0–2 |
| 한옥 (대장상 목구조·흙기와, 2층 이하) | 건물 `sbg/` + `sbg/hanok.py` | 건축물대장 + OSM/CLSM/추정 외곽, 목조 엔진 재사용 |
| 그 밖의 건물 | 건물 `sbg/` 일반 생성기 | 대장·OSM·2018 조사 |
| 지형·도로 | `stg/`, `srg/` | 그대로 |

**시간 레이어.** 세 레이어 모두 *현재 도시*(CURRENT CITY)다. 유산 레이어는 OSM에 그려진 오늘의 모습(복원 포함)을 세우고, 사라진 구조물(돈의문 터 등)은 `registry.json`의 `historical`에 위치 핀으로만 두며 기본으로 꺼져 있다(HISTORICAL RECONSTRUCTION). 건물 레이어에는 과거 건물을 넣지 않는다. 한옥 레코드에는 `source_reference.hanok.time_layer = "current"`를 두어, 나중에 과거 도시 모드를 만들 때 같은 필드에 `historical`을 쓴 별도 레코드를 더할 수 있게 했다.

## 2. 역사유산 레이어와의 중복 제외 (`sbg/heritage_link.py`, 설정 `heritage_exclusion`)

유산 레이어는 건물 레이어와 같은 OSM 도형으로 전각을 세우고, 부지 경계(사적 경복궁 등) 안의 건물은 모두 자기가 만든다. 제외 규칙:

1. 유산 레이어가 모델로 만든 건물(`footprints.json`, 서울 전체 672동)이 외곽의 30 % 이상을 덮는 건물
2. 중심점이 유산 레이어가 채운 부지 경계(`registry.json`의 `boundary`, 건물 수 > 0, 합성 경계 제외) 안인 건물 — OSM 외곽뿐 아니라 CLSM·2018 조사·대장 좌표의 추정 사각형도 여기서 걸러진다

제외한 532동은 소유 유산 ID와 이유를 붙여 `reports/heritage_excluded.json`에 남긴다(창덕궁 159, 경복궁 154, 종묘 36, 창경궁 31, 사직단 21, 경희궁지 17 …). 유산 레이어를 다시 만들면 B2부터 다시 돌린다.

## 3. 한옥 (`sbg/hanok.py`, 설정 `hanok`)

### 3-1. 판별 (DB 단계)

주 대장 행이 **목구조**(구조코드 "목구조", "목조") + **흙기와 지붕**("기와", "와즙", "한식기와"; "세멘와"·강판 제외) + **지상 2층 이하**이고, 도형이 대장 건축면적 합의 3배를 넘지 않으면 `geometry_type = "hanok"`. 대장 행이 같은 필지의 다른 건물로 판정돼 버려진 경우(4절)와 랜드마크는 제외. 랜드마크는 설정에서 `model: "hanok"`으로 지정한다(청와대 본관·관저·상춘재·춘추관).

유형은 기록만 한다(형상은 같은 엔진): 용도(주거 / 근린생활·숙박 등 상업 / 문화·종교 등), 크기(50 ㎡ 미만 소형, 150 ㎡ 초과 대형), 시대(사용승인 1945년 이전 근대 도시형, 2000년 이후 신축·재현, 그 사이 전후, 날짜 없음 unknown). 값은 `source_reference.hanok`.

### 3-2. 형상 (타일 단계)

유산 레이어의 목조 엔진(`shg/timber.py`)을 그대로 부른다. OSM·CLSM 외곽은 항공·위성영상에서 딴 것이라 **처마선**으로 본다.

| 요소 | 어떻게 |
|---|---|
| 평면 | 거의 직사각형이면 한 채. ㄱ·ㄷ·ㅁ·T자는 겹치는 직사각형 날개로 나누어 지붕끼리 실제 골을 만든다. 그 밖은 외곽에서의 거리로 만든 모임지붕 |
| 지붕 형식 | OSM `roof:shape`(gabled 맞배, hipped-and-gabled 팔작, hipped 우진각)이 있으면 그것, 없으면 본채 팔작 + 긴 날개 맞배 (**추정**, `roof_source = estimate`) |
| 치수 | 엔진의 크기 규칙(`config/heritage.json` `timber`): 처마 내밀기 0.8 m 이상, 기둥 2.4 m 이상, 기단 0.35 m 이상, 지붕 물매 0.62 × 반폭, 앙곡. 칸은 크기에서 |
| 재질 | 민가에는 단청·석간주를 쓰지 않으므로 `hk_*` 재질로 바꾼다: 회색 흙기와, 백목(무도장 목재), 창호지 띠살문, 회벽, 화강석 기단. 텍스처는 유산 레이어 생성기를 다시 칠해 만든다 |
| 지반 | 엔진의 지반 조회를 건물 레이어의 지형(도로 보정 반영)으로 바꿔 부른다. 기초는 가장 낮은 지면 아래 0.7 m까지 |
| 높이 | 대장 높이가 한옥답다면(3–9 m, 2층은 +3 m) 그 값에 맞춘다: 처마 아래(벽·기둥)가 먼저 늘거나 줄고, 그걸로 안 될 때만 지붕 물매가 바뀐다(2층 한옥은 2층 높이의 벽 위에 같은 지붕). 대장 높이가 없거나 맞지 않으면 모형 자신의 용마루 높이를 DB 높이로 쓴다(`height_source = hanok_model`) |

### 3-3. LOD

| 건물 LOD | 내용 | 한옥 1동 평균 삼각형 |
|---|---|---|
| lod0 (< 450 m) | 목조 LOD 1: 4단 곡면 지붕·앙곡, 용마루·내림마루·추녀마루, 서까래, 6각 기둥, 칸별 창호 반복 | 약 900 |
| lod1 (450–1,600 m) | 목조 LOD 2에서 마루 장식을 뺀 것: 2단 곡면 지붕, 창호 텍스처 벽, 기단 | 약 160 |
| far (> 1,600 m) | 회벽 각기둥 + 어두운 모임지붕 (꼭짓점 색) | 약 20 |

어느 단계에서나 어두운 기와지붕과 처마가 남아 한옥으로 식별된다.

## 4. 출처 사이의 교차 검사 (`sbg/consistency.py`, 설정 `consistency`)

| 규칙 | 내용 | 종로구 적용 |
|---|---|---|
| 필지 단위 대장 대조 vs OSM 층수 | 대장 행이 필지(여러 동이 있는 필지)나 보간으로만 붙었는데 OSM `building:levels`와 max(3층, 30 %) 넘게 다르면 그 행을 버리고 OSM 태그로 층수·높이·용도를 정한다. 버린 행은 `source_reference.register_rejected` | 12동 (예: 정부서울청사가 세종로 1-57 필지의 3층 전시시설 행을 받아 13.9 m였다 → 19층) |
| 지붕 구조물의 층수 | 독립 지붕(OSM `building=roof`)은 2018 조사 층수를 받지 않는다 | 8동 (예: 정부서울청사 앞 지붕이 옆 동의 20층을 받아 100.9 m 높이에 떠 있었다) |
| 추정 외곽에 붙은 큰 건물의 대장 행 | 2018 조사 사각형·CLSM 도형인데 대장 건축면적이 외곽의 8배를 넘으면 그 행의 층수를 쓰지 않는다(조사 층수, 없으면 2층) | 6동 (예: 인사동 64 ㎡ 사각형이 건축면적 6,011 ㎡·25층 건물의 행을 받아 104 m 바늘처럼 서 있었다) |
| 산림 안의 무자료 건물 | 어느 출처에도 층수가 없고 비슷한 이웃도 없어 유형 기본값(빌라·상가 4층 등)을 받은 건물이 ESA WorldCover '수목' 위에 있으면 1층(추정) | 94동: 북악산·인왕산·북한산 비탈의 쉼터·초소·암자 등 |

## 5. OSM 건물 관계 (`osm.building_relations`)

OSM의 `type=building` 관계(Simple 3D Buildings)는 외곽을 `outline` 역할로 둔다. 기존 파서는 `outer`만 읽어 이런 건물이 빠졌다. 종로구에서는 그랑서울이 빠지고 그 자리에 2018 조사의 추정 사각형이 서 있었다(포디움 부분 높이 30 m만 붙어 105 m 타워가 30 m). 설정을 켜면 `outline`을 외곽으로 읽고, 부분(`building:part`) 높이는 기존 규칙대로 붙는다.

## 6. 랜드마크

`landmarks[]`가 OSM ID나 이름으로 건물을 지목한다. 위치·외곽은 지도 도형 그대로다.

- 외관만 지정(실물 재현 아님): 정부서울청사, 교보생명빌딩, 세종문화회관 대극장, KT광화문빌딩 East, 그랑서울, 종로타워, D타워, 센트로폴리스, 포시즌스호텔, 대한민국역사박물관. 층수·높이는 대장·OSM 값 그대로.
- 낙원상가: 대장 17층에 높이가 없어 판매시설 층고(5.0 m)로 환산하면 87 m가 되므로, 일반 상가 층고 3.6 m로 다시 환산한 63.3 m(`landmark_estimate`). 1층 아래로 삼일대로가 지나는 구조는 만들지 않았다(도로가 건물 밑을 관통해 보인다).
- 한옥 엔진(`model: "hanok"`): 청와대 본관(OSM 높이 25 m, 층수 2와 청기와 색은 추정), 관저·상춘재(단층), 춘추관(2층). 대장 행이 없어 층수는 `landmark_estimate`, 근거 문구는 `source_reference.landmark_reference`.
- 종로타워 꼭대기의 링 구조, 세종문화회관의 기둥 열 같은 고유 형태는 만들지 않았다.

## 7. 도로와의 관계

공통 규칙 `road_clearance`(차도·보도에 걸친 건물을 3 m 안에서 평행이동)는 종로구에도 적용된다. 한옥 414동(12 %)이 평균 0.95 m 옮겨졌다. 원인은 도로 모형 쪽이다: 이면도로가 OSM 폭 태그 없이 등급 기본 폭(양방향 주거 도로 6.0 m)으로 만들어져 북촌·서촌의 3–4 m 골목보다 넓다. 골목 폭을 실제에 가깝게 하려면 도로 엔진(`srg/network.py`)이 OSM `width`와 한옥 지역의 좁은 기본 폭을 쓰도록 바꾸고 서울 전체 도로를 다시 만들어야 한다(약 97분, 모든 구의 건물 DB를 다시 돌려야 함). 이번 작업에서는 하지 않았다.
