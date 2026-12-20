# 구로구 건물 레이어 — 설계

공통 설계는 [../ARCHITECTURE.md](../ARCHITECTURE.md)(강남)와 [../seocho/ARCHITECTURE.md](../seocho/ARCHITECTURE.md)(외곽 출처 넷), [../yongsan/ARCHITECTURE.md](../yongsan/ARCHITECTURE.md)(시간 레이어, 내부 볼륨)를 따른다. 여기는 구로구에서 더한 것만 적는다.

## 1. 실행 순서

```powershell
& $py -I scripts/fetch_buildings.py --district guro        # 원본 (있으면 건너뜀)
& $py -I scripts/prepare_guro_dongs.py                     # 행정동 16개 (SGIS 기반, 항동 포함)
& $py -I scripts/build_building_db.py --district guro      # B2 약 2분
& $py -I scripts/build_buildings.py --district guro        # B3 약 11분, 타일 101개
& $py -I scripts/validate_buildings.py --district guro     # B4 (오류가 남으면 종료 코드 1)
& $py -I scripts/report_buildings.py --district guro       # B5 INVENTORY.md
& $py -I scripts/report_guro_industrial.py                 # 산업 유산·개발 상태 표
& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" -b --factory-startup --python blender/build_buildings.py -- --district guro
```

B2를 다시 돌리면 B3 전체를 다시 돌린다(모든 행이 pending으로 돌아간다). 시험 구역: `--site gdigital`, `garibong`, `guro_station`, `sindorim`, `gocheok`, `guro_market`, `gaebong`, `oryu`, `hangdong`, `sugung`.

## 2. 행정동·타일

- 행정동: `data/buildings_guro/dongs_sgis.json`(OSM 모양으로 옮긴 SGIS 경계). 이름은 행정안전부 행정기관 명칭(구로제1동 … 오류제2동, 항동). 법정동은 건물마다 대장의 `legal_dong`.
- 타일: 500 m, `E1835_N5415` ~ `E1910_N5460`, 101개. 타일별 건물 수·행정동 분포·생성 상태·충돌 수·내보내기 상태는 DB `tiles` 표와 [INVENTORY.md](INVENTORY.md).

## 3. 분류 규칙 (`knowledge_industry`)

대장 주용도 '공장' 중 기타용도에 지식산업센터·아파트형공장이 있거나 지상 6층 이상이면 업무시설(12층 이상 고층 업무시설)로 분류한다(`sbg/classify.py`). 그러면 외관이 유리 커튼월·띠창·석재 격자 중 하나가 된다. 산업 유산 표는 대장 용도로 다시 읽으므로 분류가 바뀌어도 '공장' 기록은 남는다.

## 4. 랜드마크 (`sbg/landmarks_guro.py`, 설정 `landmarks`)

| 등급 | 건물 | 방식 | 자료 / 가정 |
|---|---|---|---|
| A | 고척스카이돔 | 전용 모델 `skydome` | 외곽(OSM)·높이 67.59 m·4층은 자료. 외피 단면(유리 기단, 벽이 지붕으로 휘는 곡선), 막 지붕 = 외곽의 50 % 타원, 동서 방향 트러스 7 m 간격은 항공사진에서 읽은 가정. 내부는 없음 |
| B | 디큐브시티 타워동 | 전용 모델 `podium_tower` | 외곽(OSM)·189.95 m·42층(대장)은 자료. 저층부 46 m(10개 층)와 타워 평면(타원 24 × 19 m, 외곽으로 자름)은 항공사진 옥상 윤곽을 건물 기울기만큼 되돌려 잡은 추정. 타워 옥상 헬기장 |
| B | 신도림 테크노마트 판매동·사무동, G-TOWER(넷마블) | 일반 생성 + 값·외관 보정 | 높이·층수 OSM 태그/대장, 외관 유형 지정 |
| C | 디큐브시티 아파트 A·B, 대륭포스트타워1차, 에이스아티스포럼, 구로구청, 신도림 성락교회, 롯데시티호텔 구로, NC백화점 구로점 | 이름·유형·색 보정 | 외곽·높이는 자료 |

`skydome`: 외곽 중심에서 방사선마다 외곽까지의 거리 R(θ)를 재고, 단면 (s, t) — s는 R의 비율, t는 높이 비율 — 을 회전시켜 외곽 모양 그대로의 곡면을 만든다. 같은 s의 고리가 같은 높이여서 막 지붕 경계도 외곽과 닮은 타원이 된다. LOD0 180방향 × 34단 + 트러스 띠, LOD1 96 × 18, 원거리 48방향 × 제어점 13단.

## 5. 공유 코드에 넣은 것 (모두 설정 키가 있을 때만 동작)

| 파일 | 수정 | 키 |
|---|---|---|
| `sbg/classify.py` | 지식산업센터 분류 | `knowledge_industry` |
| `sbg/sources.py` | 잘못 그린 OSM 도형을 대조 전에 뺌 | `osm.ignore {osm id: 사유}` |
| `sbg/landmarks.py` | `landmarks_guro.MODELS` 등록 한 줄 | — |
| `web/index.html` | 구로구 레이어 한 줄, 시점 11개 | — |

키가 없는 다른 구의 출력은 바뀌지 않는다.

## 6. 시간 레이어 (`time_layers`, `sbg/timeline.py`)

| 구역 | 레이어 | 건물 처리 |
|---|---|---|
| 한국수출산업공업단지 제1단지(구로공단 1단지, 현 G밸리 1단지) OSM way/302746692 | historical | 없음(기록만). 1967년 공장은 만들지 않는다 |
| 고척4구역 주택재개발(고척 푸르지오 힐스테이트) | under_construction | 옛 건물 제거(공사장) |
| 쌍용 더 플래티넘 온수역 공사장 | under_construction | 표시(사업 미확인) |
| 신안산선 구로디지털단지역 공사 | under_construction | 기록만 |

구역 외곽·출처·날짜는 `output/buildings_guro/reports/time_layers.json`. 계획 단계 건물은 만들지 않는다.

## 7. 산업 유산·개발 상태 표 (`scripts/report_guro_industrial.py`)

DB에 `industrial_heritage` 표를 따로 만든다(공통 `buildings` 표는 그대로): `industrial_heritage_id, historical_usage, current_usage, industrial_period, reuse_status, historical_reference, development_status, status_reference_date, planned_or_existing, construction_status`. 1단지 범위 안 건물과 대장 '공장·창고' 건물, 시간 레이어가 표시한 건물이 대상이다. 옛 용도는 1단지 범위라는 사실만 적고 건물별 옛 용도는 'unknown'으로 둔다. 문화유산 필드는 유산 레이어 레지스트리(`output/heritage/registry.json`)와 건물 레이어 제외 목록(`reports/heritage_excluded.json`)이 가진다.
