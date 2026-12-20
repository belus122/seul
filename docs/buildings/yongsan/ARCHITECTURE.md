# 용산구 건물 — 설계 (강남·서초·종로·중구와 다른 점)

파이프라인·DB·타일·GLB·웹 모듈은 강남구([../ARCHITECTURE.md](../ARCHITECTURE.md)), 외곽 출처 넷(OSM·CLSM·2018 조사·대장 좌표)과 수목은 서초구([../seocho/ARCHITECTURE.md](../seocho/ARCHITECTURE.md)), 유산 레이어와의 중복 제외·한옥·출처 교차 검사는 종로구([../jongno/ARCHITECTURE.md](../jongno/ARCHITECTURE.md)), 선상역사 모델과 제외 목록은 중구([../junggu/ARCHITECTURE.md](../junggu/ARCHITECTURE.md))와 같다. 이 문서는 용산구를 위해 **추가한 것**만 적는다. 추가분은 모두 구 설정(`config/buildings_yongsan.json`)에 해당 키가 있을 때만 동작하므로 다른 구의 출력은 바뀌지 않는다.

```
python -I scripts/fetch_buildings.py    --district yongsan
python -I scripts/build_heritage.py                          # 유산 레이어가 먼저 있어야 한다 (H2)
python -I scripts/build_building_db.py  --district yongsan
python -I scripts/build_buildings.py    --district yongsan   [--site museum]
python -I scripts/validate_buildings.py --district yongsan   [--site museum]
python -I scripts/report_buildings.py   --district yongsan
blender -b --factory-startup --python blender/build_buildings.py -- --district yongsan [--site war]
```

| | 용산구 |
|---|---|
| DB | `data/buildings_yongsan/buildings.sqlite` |
| 출력 | `output/buildings_yongsan/` (타일 `tiles/lod0·lod1·far·info·collision·trees`, `manifest.json`, `reports/`) |
| 문서 | `docs/buildings/yongsan/` |
| 수동 수정 | 설정의 `landmarks[]`·`exclude`·`time_layers` |
| 건물 ID | `YS-…` (`W`/`R` OSM, `C` CLSM, `S` 2018 조사 사각형, `L` 대장 좌표 사각형) |
| 시험 구역 | `station`(한강로·용산역·전자상가), `museum`, `war`, `itaewon`, `hannam`, `huam`(해방촌 경사지), `ichon`, `cheongpa`(남영 포함), `hyochang`(용문·원효로) |

## 1. 요청서의 항목과 이 프로젝트의 대응

| 요청서 | 이 프로젝트 |
|---|---|
| 타일 | 500 m 건물 타일(`tile_id` = `E<km×10>_N<km×10>`, EPSG:5186 남서 모서리). 행정동과 타일은 건물마다 기록되고 타일별 현황은 `reports/tiles.json`, 행정동별 현황은 [INVENTORY.md](INVENTORY.md) |
| `administrative_dong` | DB 열 `district_id` (공식 행정동 명칭: OSM의 `원효로1동`을 `원효로제1동`으로 바꿔 적음, 설정 `dongs.rename`) |
| `legal_dong`, `building_usage`, `floor_count`, `construction_year` | `legal_dong`, `building_usage`, `above_ground_floors`, `approved_year` |
| `position`, `rotation`, `elevation` | `x`·`y`(EPSG:5186), `rotation`, `ground_elevation`·`ground_min`·`ground_max` |
| `model_type`, `material_type` | `model_type`(입면 양식 = 재질 묶음), `geometry_type`(일반/부분 볼륨/한옥/`landmark:<모델>`) |
| `data_confidence`, `source_reference`, `source_date` | `data_confidence`(A–D), `source_reference`(JSON: 대장 일련번호, OSM 기준 시각, 버린 값과 사유), `updated_utc` |
| 개발사업 필드 (`development_status`, `status_reference_date`, `planned_or_existing`, `construction_status`) | `source_reference.development` = {status, layer, zone, reference, status_reference_date} (공사 중 건물), 구역 단위는 `reports/time_layers.json` |
| 유산 필드 | 유산 레이어의 `output/heritage/registry.json` (지정·시대·보존 상태·모델 신뢰도). 건물 레이어는 그 건물을 갖지 않는다 |
| LOD0–3 | 파일 `far`(원거리 1 km 타일) = LOD0, `lod1` = LOD1, `lod0` = LOD2·LOD3 (랜드마크는 같은 파일 안의 전용 형상) |

## 2. 레이어의 역할 분담 (현재 도시)

| 무엇 | 어느 레이어 |
|---|---|
| 효창공원 의열사, 구 용산철도병원 본관(용산역사박물관), 해병대사령부 초대교회 | 역사유산 `shg/` — 건물 레이어는 이 3동을 내지 않는다 (`reports/heritage_excluded.json`) |
| 용산신학교, 원효로 예수성심성당, 서빙고동 부군당, 구 용산수위관측소, 한강철도교 | 유산 레이어의 **위치 핀**(OSM 도형을 찾지 못함). 건물 레이어에는 성심여중고 부지의 추정 사각형으로만 있다(§8) |
| 국립중앙박물관 본관 | **건물 레이어**(전용 모델). 유산 레이어가 관내 전시 유물(경천사지 십층석탑)의 좌표로 박물관 건물을 자기 건물로 잡던 것을 고쳤다(§3) |
| 서울역 복합역사, 남산서울타워 | **중구 레이어**가 이미 세움(`osm.include`). 용산구에서는 `exclude`로 뺐다(겹치는 추정 도형 포함 20동) |
| 그 밖의 모든 건물 | 건물 `sbg/` |
| 지형(남산 남사면, 한강)·도로·교량 | `stg/`, `srg/` 그대로 |

## 3. 유산 레이어 수정 한 건 (`config/heritage.json` `match.exhibit_buildings`, `shg/sites.py`)

국가유산청 기록에서 박물관 소장 유물의 좌표는 박물관 건물 안에 찍힌다. 유산 레이어의 자동 대응(좌표를 포함하는 OSM 건물)이 국립중앙박물관 본관(way/168364800)을 "개성 경천사지 십층석탑"의 건물로 잡아 일반형 근대 건물로 세우고 있었다. `match.exhibit_buildings`에 적은 건물은 좌표만으로는 유산의 건물이 되지 않는다. 유산 레이어를 다시 만든 결과(H2–H4): 건물 도형 672 → 671, 타일 254 → 253, 바뀐 항목은 그 석탑 하나(모델 → 위치 핀)뿐이다.

## 4. 포디엄 위의 타워와 건물이 아닌 외곽 (`osm.inner_volumes`, `sbg/podium.py`)

DB 구축은 큰 도형 안에 든 도형을 중복으로 버린다. 용산구에서는 그 가운데 셋이 중복이 아니다.

| 경우 | 처리 | 건수 |
|---|---|---|
| 저층부 외곽 안에 따로 그려진 타워 (래미안 용산 더 센트럴 A·B동 40층 / 저층부 4층, 한진중공업빌딩, 크라운해태 본사) | 안쪽 도형을 저층부의 부분 볼륨으로, 저층부 외곽도 자기 층수의 볼륨으로 | 5 |
| `min_height`가 있는 안쪽 도형 (용산역 위 신라면세점) | 부분 볼륨 | 1 |
| 바깥 도형이 `building=no` (온누리교회 부지 외곽) | 바깥을 버리고 안쪽 건물 3동을 살림 | 3 |

`osm.duplicate_parts`(잠실의 기존 키)도 켰다: `building:part`가 붙은 안쪽 도형(아이파크몰 디지털전문점·에어쉽).

## 5. 시간 레이어 (`time_layers`, `sbg/timeline.py`)

건물 레이어는 **현재 도시**(기준일 2026-12-19)다. 설정의 구역마다 OSM 외곽, 상태, 근거와 날짜, 구역 안 건물의 처리를 적는다. 결과는 `output/buildings_yongsan/reports/time_layers.json`(구역 외곽 경위도 포함)에 남는다.

| 구역 | 레이어 | 상태 (근거 날짜) | 건물 |
|---|---|---|---|
| 한남3구역 (디에이치 한남, 44.3 ha) | 공사 중 | 해체 99 %, 2026-11-26 착공 | 구역 안 옛 건물 **제거** |
| 나진상가 12·13동 터 (코르디아) | 공사 중 | 철거 완료, 2026-10 착공 발표 | 제거 |
| 더 파크사이드 서울 (유엔사 부지) | 공사 중 | 2027-02 완공 목표 | OSM에 그려진 10동을 **표시만** (`source_reference.development`) |
| 르엘 이촌, 용산역 서측 공사 구역 | 공사 중 | 2027-04 사용검사 예정 / 미확인 | 표시만 |
| 용산국제업무지구 (용산서울코어, 35.0 ha) | **미래** | 2025-11 기공, 부지조성 중, 건축물 미착공 | 없음 — 계획 건물은 만들지 않는다 |
| 캠프킴 부지 | 미래 | 반환, 미착공 | 없음 |
| 용산어린이정원(용산공원 부분 개방), 용산가족공원 | 현재 | 개방 | 없음 |

- 계획 단계 건물은 **하나도 만들지 않았다**. 건물 단위 자료(위치·외곽·높이)가 공개되어 있지 않기 때문이다.
- 용산공원은 계획 면적의 68.5 %가 미반환이다. 미반환 구역은 공원으로 표현하지 않았고, 그 안의 건물은 OSM·2018 조사에 있는 대로다(용도·층수 자료가 거의 없어 유형 기본값이 많다).
- 과거 레이어(철도 관사, 일본군 병영 등)는 만들지 않았다. 유산 레이어의 `historical`에도 용산구 항목은 없다.
- 구역 외곽을 웹 뷰어에 그리는 기능은 없다(자료만 있다).

## 6. 추정 외곽의 고층 오류 (`consistency.max_slenderness`, `sbg/consistency.py`)

추정 외곽(2018 조사 사각형, CLSM 조각)이 도로에 잘려 작아진 자리에 고층 대장 행이 붙으면 41 ㎡ 위에 71 m가 선다. 높이가 5 × √면적을 넘는 추정 외곽은 층수를 그 조각이 감당할 만큼으로 줄이고 원래 값을 `source_reference.slender_estimate`에 남긴다(5동). 타워 자체는 "외곽이 없는 고층"으로 남은 결함이다.

## 7. 랜드마크 (`sbg/landmarks_yongsan.py`, 설정 `landmarks[]`)

위치·외곽·부분 볼륨·높이·층수는 자료에서 오고 "가정" 열은 실측이 아니다. 모델이 자료를 찾지 못하면 일반 생성기로 돌아간다.

| 모델 | 대상 (등급) | 자료에서 오는 것 | 가정 |
|---|---|---|---|
| `museum` | 국립중앙박물관 (A) | 외곽 OSM way/168364800 (32,606 ㎡, 약 400 m), 부분 볼륨 6개: 서관·동관·북측 부속(0–43 m), **열린마당 지붕(35–43 m)**, 원형 홀 상부(43–45 m), 남측 부속(2층). 최고 43.08 m·6층·화강석은 박물관 공식 자료 | 열린마당의 대계단(6단, 6 m), 처마 띠, 석재 패널 무늬, 색. 거울못은 지형의 수면이고 청자정은 일반 건물로 서 있다 |
| `memorial` | 전쟁기념관 본관 (A) | 외곽 OSM way/229891120 (12,990 ㎡), 높이 45 m(OSM 태그, 문헌 미확인), 4층(1994 보도) | 기단부·후퇴한 상부·중앙 돔의 비율과 치수, 정면 열주, 색 |
| `colonnade` | 전쟁기념관 전사자명비 회랑 2동 (A) | 외곽 OSM | 높이 9 m, 열주 6 m 간격, 안쪽 검은 석벽 |
| `station` (중구 모델) | 용산역·아이파크몰 (B) | 외곽 OSM way/210309806 (45,008 ㎡), 9층(대장), 높이 50 m(OSM), 승강장 6면과 선로(OSM 원자료) | 선로 위 바닥 9 m, 기둥, 승강장 지붕, 입면. 한 덩어리로 단순화 |
| 부분 볼륨 (일반 생성기) | 아모레퍼시픽 본사 (B) | 외곽과 OSM 부분 볼륨 8개(세 개구부가 뚫린 큐브), 높이 110 m·22층(CTBUH) | 부분 높이(최고 90 m)를 110 m로 같은 비율로 늘림, 루버 대신 밝은 커튼월 |
| 부분 볼륨 | 래미안 용산 더 센트럴, LS용산타워(17개), 전자랜드(10개) (C) | OSM 볼륨 | 색 |
| `complex` (기존) | 그랜드 하얏트 서울 (C) | 저층부 포함 외곽(14,183 ㎡)과 객실동 부분 볼륨(2,062 ㎡, 71.6 m·17층 대장) | 저층부 높이 12 m, 브론즈 유리 입면 |
| `dome` (기존) | 형제의 상 기단 (C) | 외곽, 높이 약 11 m | 돔 비율. 청동상은 없음 |
| 외관만 | 서울드래곤시티 5동 (B), 하이브, 푸르지오 써밋, 래미안 첼리투스, 그랜드 하얏트, 전자상가 7동, 한글박물관, 서울중앙성원, 국방부·합참 청사, 용산구청, 블루스퀘어, 백범김구기념관, 효창운동장 (C) | 외곽·높이·층수 | 양식·색 |

**만들지 않은 것**(자료로 확정하지 못함): 서울드래곤시티 스카이브리지, 래미안 첼리투스·더 센트럴의 스카이브리지, 서울중앙성원의 미나렛과 돔, 6·25전쟁 조형물(높이 31.5 m 청동탑), 전쟁기념관 옥외 전시물(항공기·전차·참수리 357호정 — 함정 도형은 `exclude`), 리움미술관 세 동의 개별 형태. SBS 남산중계소의 격자 철탑(OSM 높이 60 m는 철탑의 것이어서 기단 건물만 6 m로 세움).

## 8. 철도

- 용산역 구내(상자 E 196420–197150, N 547450–548150)의 승강장과 선로만 역사 모델이 함께 그린다.
- 그 밖의 경부선·경의중앙선·경원선 지상 구간, 한강철도교, 지하철은 **어느 레이어에도 없다**. `data/raw/buildings/osm/yongsan_rail.json`(선로 345개 way, 승강장 34개)을 받아 두었고 건물을 선로 위에 세우지 않는지 검사하는 데 썼다([VALIDATION.md](VALIDATION.md)).

## 9. 웹·Blender

- `web/index.html`: `BUILDING_LAYERS`에 `['용산구', '../output/buildings_yongsan/']`, 시점 13개(용산구 전경, 용산역·아이파크몰, 용산역 선로, 용산전자상가, 한강로 주상복합, 국립중앙박물관, 전쟁기념관, 이태원, 한남동, 후암동·해방촌 경사지, 이촌동 한강변, 청파동·남영동, 효창동·용문동).
- `.claude/launch.json`: `yongsan-viewer` (포트 8770).
- Blender: `output/buildings_yongsan/blend/yongsan_buildings.blend`, 렌더 `output/buildings_yongsan/preview/blender_*.png` (설정 `blender_views`, 웹 시점과 같은 좌표).
