# 역사유산 레이어 검증 결과 (자동 생성)

`scripts/validate_heritage.py`의 `output/heritage/reports/validation.json`을 요약한다.

## 1. 위치

모델이 있는 유산 157건의 공식 좌표를 모델 도형(자기 건물 외곽선 또는 부지 경계)과 비교했다.

- 도형 안: 119건
- 10 m 이내: 137건
- 30 m 넘게 떨어짐: 5건

| ID | 명칭 | 비교 대상 | 거리 m |
|---|---|---|---:|
| KHS-11-224 | 경복궁 경회루 | own footprint | 45.7 |
| KHS-12-1761 | 경복궁 향원정 | own footprint | 41.4 |
| KHS-13-201 | 서울 태릉과 강릉 | site boundary | 295.6 |
| KHS-13-362 | 서울 연산군묘 | own footprint | 35.1 |
| KHS-13-330 | 서울 효창공원 | own footprint | 34.4 |

## 2. 부지 규모 (OSM 경계 ÷ 공식 면적)

공식 면적이 있는 18건 중 0.6–1.6배 안: 15건

| ID | 명칭 | OSM ㎡ | 공식 ㎡ | 비율 | 경계 출처 |
|---|---|---:|---:|---:|---|
| KHS-13-117 | 경복궁 | 412,061 | 432,703 | 0.952 | osm r5501517 |
| KHS-13-122 | 창덕궁 | 438,575 | 556,062 | 0.789 | osm w789965985 |
| KHS-13-123 | 창경궁 | 200,093 | 216,774 | 0.923 | osm w380863257 |
| KHS-13-124 | 덕수궁 | 60,952 | 93,843 | 0.65 | osm w26658458 |
| KHS-13-125 | 종묘 | 183,983 | 200,545 | 0.917 | osm r19286505 |
| KHS-13-257 | 서울 운현궁 | 10,298 | 16,646 | 0.619 | osm w771236312 |
| KHS-13-271 | 경희궁지 | 70,467 | 101,174 | 0.696 | osm w768471592 (경희궁공원) |
| KHS-13-194 | 서울 헌릉과 인릉 | 76,272 | 1,057,646 | 0.072 | osm w346902903 |
| KHS-13-199 | 서울 선릉과 정릉 | 241,464 | 240,589 | 1.004 | osm r5493161 (삼릉공원 / 서울 선릉과 정릉) |
| KHS-13-208 | 서울 정릉 | 50,342 | 297,798 | 0.169 | osm r8082900 |
| KHS-13-361 | 서울 영휘원과 숭인원 | 54,025 | 55,015 | 0.982 | osm w1214000357 |
| KHS-13-243 | 서울 석촌동 고분군 | 56,738 | 49,827 | 1.139 | osm w73067047 |
| KHS-13-267 | 서울 암사동 유적 | 94,004 | 98,354 | 0.956 | osm w419363587 |
| KHS-13-270 | 서울 방이동 고분군 | 41,466 | 30,293 | 1.369 | osm w77312222 |
| KHS-13-121 | 사직단 | 35,134 | 43,587 | 0.806 | osm w223433273 (사직공원) |
| KHS-13-143 | 서울 문묘와 성균관 | 14,342 | 40,089 | 0.358 | osm w430182901 |
| KHS-13-157 | 환구단 | 5,597 | 4,278 | 1.308 | osm w767869618 (환구단, name match) |
| KHS-13-438 | 안국동 윤보선가 | 4,197 | 4,664 | 0.9 | osm w237615586 (안국동윤보선가, name match) |

## 3. 유형 구분

| 부재 종류 | 개수 |
|---|---:|
| timber | 610 |
| city_wall | 270 |
| wall | 202 |
| ground | 90 |
| modern | 74 |
| context | 21 |
| earthwork | 17 |
| royal_tomb | 13 |
| ancient_tomb | 3 |
| arch | 1 |

분류별 지붕 형식 (목조 건축, 날개 단위):

- A: paljak 310, matbae 293, hipped (distance field) 39, ujingak 21, hexagonal 2
- B: matbae 25, paljak 17, hipped (distance field) 1
- C: ujingak 7, hipped (distance field) 1
- E: paljak 34, matbae 14, hipped (distance field) 3, octagonal 1
- F: paljak 5, matbae 2
- G: paljak 43, matbae 16, hipped (distance field) 5, octagonal 2

## 4. 지형 정합

부재 1265개 중 지면에 닿음 1265개, 떠 있음 0개 (lowest vertex of each feature at most 0.5 m above the master terrain).


## 5. 도로망 정합

모델 건물 651동 중 지상 차도 중심선이 지나가는 건물: 0동 (footprint (shrunk 0.5 m) intersected by a surface-level drivable OSM road centreline).


## 6. 파일

GLB 오류 0건, 없는 텍스처 0개, 원형(prop) 22개.

| LOD | 타일 | 최대 삼각형 | 평균 | 합계 |
|---|---:|---:|---:|---:|
| 0 | 244 | 215,629 | 11,565 | 2,822,001 |
| 1 | 244 | 54,827 | 3,033 | 740,078 |
| 2 | 213 | 11,347 | 768 | 163,728 |

## 7. 성능 예산

가장 붐비는 지점(world x,z = [1125.0, -1375.0])에서 웹 LOD 거리로 그려지는 유산 삼각형: **1,349,136** (태블릿 예산 1,500,000, 이내). Heritage geometry only, all tiles in range drawn (before frustum culling). Instanced trees/sculptures not included.

## 8. 현재 / 과거 레이어

- 현재: all modelled geometry (현재 보존·복원 상태, as mapped in OSM)
- 과거(위치 핀만, 형상 없음):
  - 돈의문(서대문) 터: 위치 확인 (osm n3905280768 (돈의문터))
  - 소의문(서소문) 터: 위치 확인 (osm n6550624713 (소의문터))
  - 환구단 본단 터: 위치 확인 (근처 등록 유산(KHS-13-157)의 공식 좌표: 정확한 위치 아님)

## 9. 추정값 집계

| 값 | 건수 |
|---|---:|
| ancient_tomb: estimate | 3 |
| city_wall: estimate | 270 |
| modern.height: estimated (style storeys) | 73 |
| modern.height: osm building:levels | 15 |
| modern.height: osm height | 7 |
| modern.roof: estimated (style) | 91 |
| modern.roof: official: 고딕풍의 건물로 평면은 장방형이며 중앙에 현관이 있고, 지붕은 옆모습이 사람인(人)자 모양인 맞배지붕이다. | 1 |
| modern.roof: official: 본관의 지붕은 앞면에서 봤을 때 사다리꼴 모양을 한 우진각 지붕이며, 중앙에 높이 솟은 시계탑은 바로크양식을 하고 있어 본격적인 서양식 건축물의 특징을 찾을 수  | 1 |
| modern.roof: official: 장방형의 평면에 맞배지붕을 하고 있으며 고딕양식의 건물이다. | 1 |
| modern.roof: osm roof:shape | 1 |
| timber.bays: config | 13 |
| timber.bays: official | 57 |
| timber.dapo: config | 22 |
| timber.dimensions (overhang, column height, platform): estimate | 610 |
| timber.gate: config | 10 |
| timber.gate_base: config | 9 |
| timber.gate_base_h: config | 6 |
| timber.pavilion: config | 2 |
| timber.roof: config | 32 |
| timber.roof: estimate | 405 |
| timber.roof: official | 59 |
| timber.roof: osm | 114 |
| timber.stone_pillars: config | 2 |
| timber.storeys: config | 21 |
| timber.storeys: official | 21 |
| timber.wolldae: config | 12 |
| wall: estimate | 202 |

## 빌드 요약

```
{
 "seconds": 162,
 "features": 1265,
 "instances": 17446,
 "tiles": 252,
 "sites": 167,
 "triangles_by_lod": {
  "0": 2822001,
  "1": 740078,
  "2": 163728
 },
 "registry_items": 403,
 "registry_by_status": {
  "modelled": 163,
  "marker_only": 191,
  "no_location": 49
 },
 "feature_kinds": {
  "ancient_tomb": 3,
  "arch": 1,
  "city_wall": 270,
  "context": 19,
  "earthwork": 17,
  "ground": 90,
  "modern": 73,
  "royal_tomb": 13,
  "timber": 577,
  "wall": 202
 }
}
```
