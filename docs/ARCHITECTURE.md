# SEOUL TERRAIN GENESIS — 시스템 아키텍처

## 1. 데이터 흐름

```
data/raw/            원본 (수정 금지, SHA-256 기록)
   │  scripts/build_dem.py
   │    stg/dem.py       Copernicus → 10 m 격자 (수면 높이·검증용)
   │    stg/contour.py   등고선 + 표고점 → 삼각망 → 10 m 맨땅 격자
   │    stg/compose.py   합성: 서울 안 = 등고선 지형, 수면·가상 강바닥, 토지피복
   ▼
data/processed/      master_dem.tif (EPSG:5186, 10 m, float32)   master_source.tif (격자점별 출처 ID)
                     master_water.tif / master_waterlevel.tif    master_landcover.tif
                     contour_dtm.tif   spot_holdout.npy (검증 전용 표고점)
   │  scripts/build_tiles.py
   │    stg/quality.py   품질 분석        stg/material.py  지표 색
   │    stg/tiling.py    2 km 타일 분할 + 수면 메시
   │    stg/clip.py      서울시 경계를 따라 메시 절단
   ▼
data/tiles/          타일별 .npz + index.json        output/glb/manifest.json, districts.json
   │  blender/build_terrain.py    stg/mesh.py, stg/glb.py
   ▼
output/blend/        seoul_terrain.blend (편집용 원본)
output/glb/          lod0~lod3 / water (웹용)
output/preview/      미리보기 렌더
   │  scripts/validate.py
   ▼
output/reports/      quality_report.json, blender.json, validation.json
```

GIS 라이브러리(rasterio, pyproj, shapely, scipy)는 전용 가상환경에서만 쓰고 Blender는 NumPy만 쓴다. 둘 사이는 `.npz`와 `index.json`으로만 주고받는다. `stg/mesh.py`, `stg/material.py`, `stg/glb.py`는 순수 NumPy라서 Blender 빌더와 검증기가 같은 함수를 쓴다.

## 2. 좌표 체계

| 프레임 | 정의 | 용도 |
|---|---|---|
| TM | EPSG:5186 (E, N, H), m | 모든 데이터의 기준 |
| Blender | (x, y, z) = (E−E0, N−N0, H) | Z 위, +Y 북 |
| World | (x, y, z) = (E−E0, H, −(N−N0)) | three.js/glTF, Y 위, −Z 북 |

원점 (E0, N0) = (198000, 552000). 서울시청에서 약 127 m 떨어진 타일 모서리다. 축척·회전 없이 평행이동만 한다.

**EPSG:5186을 고른 이유.** 중앙자오선이 127°E라서 서울 전역이 ±21 km 안에 들어오고 투영 축척 왜곡이 최대 7.6 ppm(1 km당 7.6 mm)이다. UTM 52N은 중앙자오선(129°E)에서 멀어 왜곡이 크고, Web Mercator는 위도 37.5°에서 거리가 약 26% 늘어난다.

**검증** (`python -m tests.test_coords`): 독립 구현한 Krüger 급수 횡단 메르카토르와 pyproj의 최대 차이 0.0018 mm, 왕복 오차 2.4×10⁻⁹ m. 위도·경도 뒤바뀜과 도·미터 혼동 4가지를 모두 예외로 거부한다.

**등고선 자료의 측지계 변환.** 원본은 옛 측지계(Bessel, EPSG:5174)라서 현행 측지계로 바꾸면 약 300 m 이상 움직인다. 변환이 맞는지는 무관한 자료(위성 지형)와의 어긋남으로 확인한다: 등고선 지형을 ±60 m 범위에서 10 m씩 옮겨 가며 위성 지형과의 차이 표준편차가 최소인 위치를 찾으면 (동 −0.2 m, 북 −1.6 m)이다. 변환 경로의 공표 정확도 1 m와 맞는다.

## 3. 등고선 → 지형 (stg/contour.py)

1. 등고선 정점과 표고점을 EPSG:5186으로 변환한다.
2. 5 m보다 긴 구간에 중간점을 넣는다(구간 30 m 이하만). 삼각망이 등고선을 가로지르지 않게 하기 위해서다.
3. 5 m 칸마다 같은 등고선 값의 점을 하나만 남긴다(약 380만 점).
4. 들로네 삼각망을 만들고, 각 격자점의 높이를 그 점을 둘러싼 세 측량점의 평면에서 구한다(선형 보간).
5. 변이 500 m를 넘는 삼각형은 쓰지 않는다(자료가 없는 곳을 지어내지 않음).

4 km 블록 + 1 km 여유로 나눠 처리해 메모리 사용이 범위와 무관하다. 블록끼리 공유하는 격자점의 최대 불일치는 0 m다.

**선형 보간을 고른 이유.** 측량점 사이에서 값이 자료 범위를 절대 벗어나지 않는다. C1 연속인 Clough–Tocher 보간도 시험했는데 등고선 자료에서 수 km의 오버슈트가 생겨 버렸다. 결과에 평활화·필터는 적용하지 않는다.

**격자 간격 10 m의 근거.** 1:5,000 지도의 5 m 등고선은 경사 27° 이상에서 수평 간격이 10 m 이하가 된다. 10 m 격자로 등고선 정점을 되짚으면 평균 오차 약 0.4 m다(`docs/VALIDATION.md`). 더 촘촘히 해도 등고선 사이에는 정보가 없다.

**검증용 표고점 분리.** 표고점의 20%(시드 고정)는 빌드에 전혀 쓰지 않고 `spot_holdout.npy`에 따로 둔다. 절대 정확도는 이 점들로만 잰다.

## 4. 합성 (stg/compose.py)

| 출처 ID | 뜻 | 서울 안 비율 |
|---|---|---|
| 1 `seoul_contour` | 등고선 지형 (측량 기반) | 약 94% |
| 2 `cop30` | Copernicus 그대로 | 0% |
| 3 `cop30_feathered` | Copernicus를 경계에서 등고선 지형에 이어 붙인 구간 | 약 0.4% |
| 4 `synthetic_bed` | 수면 아래 가상 강바닥 | 약 5.6% |

- **수면 윤곽**: OSM 수역 도형(+도형이 없는 곳의 WorldCover 수역 화소).
- **수면 높이**: Copernicus 수체 마스크 안쪽 30 m 이상 들어간 곳의 높이를 150 m 가우스 평균한 값(한강: 2.0→5.5 m). 위성이 물로 보지 못한 소하천·연못은 주변 지형의 최저점. 고인 물(범위 2 m 미만)은 평평하게, 하천은 흐름을 따라 기울게 한다.
- **강바닥**: 자료가 없다. 수면에서 기슭 거리에 비례해 0.5–3 m 깊어지는 가상 단면을 넣고 출처 ID 4로 표시한다. 실측처럼 쓰면 안 된다.
- **지표 색**: WorldCover 분류를 격자 1칸 폭으로 섞고, 경사 33–46°에서 암석색, 수면 아래는 하상색. 고도에는 영향이 없다.

## 5. 타일과 LOD

- 2 km 타일, 200셀, 201×201 정점. 서울에 걸치는 204개만 만든다(걸친 면적 합 606.3 km²).
- 타일 가장자리 정점은 이웃과 같은 마스터 격자점이라 경계 고도가 비트 단위로 같다.
- LOD: 정점을 1·2·4·8칸 간격으로 추림 → 10 / 20 / 40 / 80 m. 200이 8로 나누어떨어져 모서리 정점이 모든 LOD에 공통이다.
- LOD가 다른 이웃 사이의 틈은 스커트로 가린다. 깊이는 타일마다 실제 최악 편차 + 1 m.

## 6. 서울시 경계 절단 (stg/clip.py)

지형은 사각형이 아니라 서울시 행정구역 모양이다.

- 경계가 지나가는 삼각형만 경계선에서 정확히 자른다. 새 정점의 높이는 원래 삼각형의 평면 위에서 구하므로 절단으로 생기는 고도 오차는 없다.
- 모든 LOD에서 같은 경계선으로 자르므로 멀리서도 외곽선 모양이 유지된다.
- 잘린 가장자리에서 −40 m까지 수직 벽(`CITY_RIM`)을 내린다. 모형의 단면일 뿐 지형이 아니다. Blender에서는 별도 객체, GLB에서는 타일 메시의 마지막 부분이다.
- 25개 자치구 경계는 지형 위에 얹은 선(`TERRAIN_DISTRICTS` 컬렉션, `districts.json`)으로 따로 제공한다.

## 7. 메시와 GLB (stg/mesh.py, stg/glb.py)

- 격자 셀의 대각선은 높이 차가 작은 쪽을 고른다. 능선·계곡선이 삼각형 변을 따라간다.
- 노멀은 마스터 격자 전체에서 구해 타일 경계에서 음영이 이어진다.
- GLB는 `KHR_mesh_quantization`으로 저장한다. 전 타일 공통 격자(수평 0.05 m, 수직 0.02 m)에 양자화하므로 타일 경계 정점이 파일끼리 정수 단위로 같다. 수직 양자화 오차는 최대 1 cm.
- GLB 정점 순서: 격자 정점(북서 모서리부터 행 우선) → 경계 절단 정점 → 스커트 → 시 경계 벽. 격자 정점이 항상 앞에 있어 웹에서 높이 조회(`heightAt`)가 인덱스 계산만으로 된다.
- 재질은 정점 색 하나, 텍스처 0장.
- 수직 과장 없음.

## 8. Blender 파일 (output/blend/seoul_terrain.blend)

| 컬렉션 | 내용 |
|---|---|
| `TERRAIN_TILES` | 지형 타일 204개 전부 (10 m 메시) |
| `TERRAIN_MOUNTAINS` / `URBAN` / `LOWLANDS` / `RIVERS` | 같은 타일의 형상 기준 분류, RIVERS에는 수면 객체도 |
| `TERRAIN_RIM` | 시 경계 수직 벽 |
| `TERRAIN_DISTRICTS` | 자치구 경계선과 이름 (렌더에서는 숨김) |
| `TERRAIN_MATERIALS` | 재질 견본 |
| `TERRAIN_REFERENCE` | 원점, 주요 산 정상 위치 |

- 타일 객체의 사용자 속성(`stg_*`): 타일 ID, 좌표계, TM 범위, 정점 간격, 고도 범위, 수직 기준, 출처별 비율, 원본 파일명과 SHA-256, 처리 과정.
- 정점 속성: `Color`, `slope_deg`, `landcover`(WorldCover 분류값), `source_id`, `water_kind`.
- 텍스트 블록 `STG_PROVENANCE`에 전체 요약.
- `--lod 1`로 빌드하면 20 m 메시(약 300만 삼각형)의 가벼운 파일이 된다.

분류 기준(구성용): 수역 15% 이상 RIVERS, 기복 150 m 이상 MOUNTAINS, 평균 고도 20 m 미만 LOWLANDS, 나머지 URBAN.

## 9. 웹 통합 (web/seoul-terrain.js)

`SeoulTerrain` 클래스 하나다. `manifest.json`을 읽고, 매 프레임 `update(camera)`에서 타일마다 카메라 거리로 LOD를 고른다.

- 기본 전환 거리 2.5 / 6 / 14 km, ±12% 이력 구간으로 경계에서 깜빡이지 않는다.
- 원하는 LOD가 도착할 때까지 현재 LOD를 계속 보여 구멍이 생기지 않는다.
- 내려받기는 가까운 타일부터, 동시 6개.
- 화면에서 내려간 LOD는 48개까지 캐시하고 넘치면 GPU 메모리를 해제한다.
- 시야 밖 타일은 three.js의 메시별 절두체 컬링으로 그려지지 않는다.
- `heightAt(x, z)`로 지면 높이를 얻는다.

## 10. 처리 원칙

| 원칙 | 구현 |
|---|---|
| 원본 보존 | 받은 파일은 다시 쓰지 않음, 해시 기록, 압축 파일에서 직접 읽음 |
| 고도 왜곡 금지 | 측량점 사이 선형 보간만. 평활화·필터 없음 |
| 실측과 추정 구분 | 격자점별 출처 ID, 수면 높이 종류, 객체 속성과 문서에 명시 |
| 가짜 자료 금지 | 긴 삼각형 배제, 교량 위 표고점 제외, 강바닥은 "가상"으로 표시 |
| 대용량 대비 | 블록 단위 보간, 원본 래스터는 필요한 창만 읽음 |
| 재현성 | 모든 설정은 `config/project.json`, 무작위는 시드 고정, 실행은 스크립트 순서대로 |

## 11. 도로 맞춤

`data/roads/tiles/`에 도로 모형이 만든 `terrain_floor.tif`(지형 메시의 높이 하한)와 `terrain_holes.json`(절개 다각형)이 있으면 `scripts/build_tiles.py`가 타일을 만들 때 적용한다. 메시 높이만 바뀌고 마스터 격자와 정확도 검증은 그대로다. 두 파일을 지우고 다시 타일을 만들면 도로와 무관한 원래 지형이 된다. 설계는 `docs/roads/ARCHITECTURE.md` 6절.

## 12. 단계별 현황

| 단계 | 상태 |
|---|---|
| 1 조사 | 완료. 강바닥·제방·실측 수위는 공개 자료를 찾지 못함 |
| 2 기반 | 완료 |
| 3–4 시험 지형·Blender | 완료 (시험 영역은 전역 빌드로 대체) |
| 5 검증 | 완료. 독립 표고점 대비 절대 정확도 포함 |
| 6 최적화 | LOD 4단계, 양자화 GLB, 스커트 완료. 실제 태블릿 측정은 하지 않음 |
| 7 확장 | 서울 전역 완료 |
| 8 최종 내보내기 | 완료 |
| 9 품질 보증 | 자동 검사 완료. 현지 대조(사진·현장)는 하지 않음 |
