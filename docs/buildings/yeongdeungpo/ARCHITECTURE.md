# 영등포구 건물 — 설계 (다른 구와 다른 점)

파이프라인·DB·타일·GLB·웹 모듈은 강남구([../ARCHITECTURE.md](../ARCHITECTURE.md)), 외곽 출처 넷과 수목은 서초구, 출처 교차 검사는 종로구, 선상역사 모델은 중구, 포디엄 위 타워(`osm.inner_volumes`)는 용산구 문서와 같다. 이 문서는 영등포구를 위해 **추가한 것**만 적는다. 추가분은 모두 구 설정(`config/buildings_yeongdeungpo.json`)에 해당 키가 있을 때만 동작하므로 다른 구의 출력은 바뀌지 않는다.

```
python -I scripts/fetch_buildings.py    --district yeongdeungpo
python -I scripts/build_building_db.py  --district yeongdeungpo
python -I scripts/build_buildings.py    --district yeongdeungpo   [--site finance]
python -I scripts/validate_buildings.py --district yeongdeungpo   [--site finance]
python -I scripts/report_buildings.py   --district yeongdeungpo
blender -b --factory-startup --python blender/build_buildings.py  -- --district yeongdeungpo [--site assembly]
blender -b --factory-startup --python blender/render_landmark.py -- --district yeongdeungpo --key sixty_three ...   (랜드마크 검수 렌더)
```

| | 영등포구 |
|---|---|
| DB | `data/buildings_yeongdeungpo/buildings.sqlite` |
| 출력 | `output/buildings_yeongdeungpo/` (타일 `tiles/lod0·lod1·far·info·collision·trees`, `manifest.json`, `reports/`, `landmarks/`, `backup_before_redesign/`) |
| 건물 ID | `YD-…` (`W`/`R` OSM, `C` CLSM, `S` 2018 조사 사각형, `L` 대장 좌표 사각형) |
| 시험 구역 | `finance`, `assembly`, `kbs`, `sixtythree`, `station`, `mullae`, `dangsan`, `yangpyeong`, `seonyudo`, `singil`, `daerim`, `dorim` |

## 1. 요청서의 폴더 구조와 이 프로젝트의 대응

요청서의 `Yeongdeungpo_Root / Yeouido / Mullae / … / Landmarks` 구조는 지역별 폴더가 아니라 **타일 + 속성**으로 구현되어 있다(기존 구와 같은 방식, 스트리밍 단위가 타일이기 때문).

| 요청서 | 이 프로젝트 |
|---|---|
| Yeongdeungpo_Root | `output/buildings_yeongdeungpo/manifest.json` (타일 97개, 원거리 타일 32개) |
| Yeouido … Dorim | 건물마다 `district_id`(행정동)·`legal_dong`·`tile_id`. 지역별 묶음은 설정 `sites`(타일 범위)와 `reports/tiles.json` |
| Landmarks | `landmark` 열, 형상은 `geometry_type = landmark:<모델>`, 같은 타일 GLB 안의 전용 형상. 검수 렌더는 `landmarks/<key>/` |
| Parks_And_Rivers, Roads_And_Infrastructure | 지형 `stg/`(수면 포함)와 도로 `srg/` 레이어. 수목은 `tiles/trees/` 인스턴스 |
| LOD0/1/2 | 파일 `far`(1 km 병합) = 원거리, `lod1` = 중간(450–1,600 m), `lod0` = 근접(450 m 이내) |

## 2. 도시 유형의 구분

같은 생성기를 쓰되 자료와 규칙이 지역마다 다르게 작용한다.

| 지역 | 무엇이 다르게 만들어지는가 |
|---|---|
| 여의도 | 건물 675동이 거의 모두 OSM 실제 외곽 + 대장·OSM 높이. 랜드마크 전용 모델, 고층 유리·석재 양식 |
| 영등포역 일대 | 선상역사 모델(승강장 5면·선로) + 백화점 동, 타임스퀘어 복합 볼륨, 주변은 2–5층 상가(추정 외곽 포함)가 섞인다 |
| 문래동 | 양식 구역(§4): 1–3층 철공소 양식 582동이 지식산업센터·아파트와 섞여 선다 |
| 신길·대림·당산·양평·도림 | 대장의 연도·층수로 고른 아파트(연대별 3종)·빌라·주택·상가 양식. 신축 대단지 주변은 오래된 자료를 쓰지 않는다 |

## 3. 랜드마크 모델

1세대(`sbg/landmarks_yeongdeungpo.py`)는 실루엣 + 공유 입면 텍스처였다. 2세대(`sbg/landmarks_yeouido.py`)는 **입면 자체를 형상으로** 만든다(유리 패널, 스팬드럴 돌출, 멀리온 핀, 기둥·보, 간판·안테나). 원거리 LOD는 1세대 형상을 그대로 쓴다. 상세와 검수는 [LANDMARKS.md](LANDMARKS.md).

| 모델 | 대상 | 세대 |
|---|---|---|
| `sixty_three` | 63스퀘어 | 2 |
| `parc1` | 파크원 타워 1·2 | 2 |
| `ifc` | One·Two·Three IFC | 2 |
| `assembly_hall` | 국회의사당 | 2 |
| `kbs` | KBS 본관 | 2 |
| `fki` | FKI타워 | 2 |
| `crane_hall` | 더현대 서울 | 1 |
| `rail_hall` (+ 중구 `station`) | 영등포역·롯데백화점 | 1 |
| `complex` (기존) | 타임스퀘어 | 1 |
| `dome` (기존) | FKI타워 컨퍼런스센터 | 1 |
| `gold_tower`·`frame_tower`·`facet_tower`·`assembly`·`fold_tower` | 2세대의 원거리 LOD, 그리고 백업 | 1 |

### 재질 (`materials`, 2세대 전용)

설정의 `materials`가 텍스처 없는 PBR 재질을 정의하고 면마다 정점색으로 색을 준다: `glass`(거칠기 0.12·금속성 0.55), `metal`(0.35·0.85), `gloss`(0.35·0.05). `env` 값이 있으면 웹 뷰어가 하늘 환경 맵을 그 재질에만 건다(`web/index.html` `skyEnvMap`, `web/seoul-buildings.js`). 이 구의 매니페스트는 재질이 셋 더 많아서 다른 구와 재질 객체를 공유하지 않고 자기 것을 만든다(텍스처 파일은 같은 것).

### 파사드 도구 (`_facade`, `_grid`, `Faces`)

- `_grid`: 면 위의 칸마다 틈을 두고 선 패널(63스퀘어의 금색 패널 8,400장, 파크원 코어 동의 금속 패널). 줄눈은 패널 사이로 보이는 뒤판이다.
- `_facade`: 기울거나 사다리꼴인 평면 하나를 층별 유리 띠 + 돌출 스팬드럴(앞면·윗면·밑면) + 멀리온 핀으로 만든다(파크원, IFC, 국회의사당 창, KBS 띠창, FKI 로비).
- `_lettering`: 획을 두께만큼 부풀린 글자 다각형(63스퀘어 간판). 글꼴 파일을 쓰지 않는다.

## 4. 양식 구역 (`style_zones`, `sbg/zones.py`)

구역(행정동 + 법정동, 대장 행이 없는 건물은 경계 상자) 안의 건물이 규칙에 맞으면 입면 양식만 바꾼다. 위치·외곽·층수·높이는 그대로다. 선택 근거는 `source_reference.style_zone`에 남는다.

| 규칙 | 조건 | 양식 | 동 수 |
|---|---|---|---|
| 창작 공간 | 3층 이하·400 ㎡ 이하·2005년 이전, 건물 ID 해시로 14 % | `art_shed`(색 벽돌 + 유리 전면) | 61 |
| 벽돌 철공소 | 2–3층·800 ㎡ 이하·2005년 이전 | `ironworks_brick`(붉은 벽돌) | 155 |
| 단층 철공소 | 1층·800 ㎡ 이하·2005년 이전 | `ironworks`(금속 패널·시멘트 계열 6색) | 366 |

**어느 건물이 실제 작업실·갤러리인지의 자료는 없다.** 창작 공간 양식은 해시로 고른 것이며 실제 위치가 아니다. 철제 셔터·간판·벽화 그래픽은 만들지 않았다(전용 텍스처를 더하면 다른 구와 재질을 공유하지 못한다).

## 5. 영등포역 (`station`, `rail_hall`)

OSM 역사 외곽(27,328 ㎡, `min_height=6`)을 선로 위 6 m에 뜬 역사로 세우고(중구 `station` 모델), 북측 띠 부분 볼륨을 백화점 동(10층 환산 50 m)으로 올린다. 승강장 5면과 선로는 OSM 원자료이며 타일 밖 150 m 안쪽만 그린다.

## 6. 공유 코드에 넣은 것 (모두 선택형)

| 파일 | 변경 |
|---|---|
| `sbg/landmarks.py` | `landmarks_yeongdeungpo`, `landmarks_yeouido` 등록 4줄 |
| `sbg/style.py` | 양식 3개 추가(`ironworks`, `ironworks_brick`, `art_shed`): 양식 구역만 쓴다 |
| `scripts/build_building_db.py` | `style_zones`가 있을 때 `zones.apply` 호출 4줄 |
| `scripts/build_buildings.py` | `materials`가 있을 때 재질 표에 더하는 2줄 |
| `web/seoul-buildings.js` | `envMap` 옵션, 매니페스트 재질에 `env`가 있을 때만 사용(2줄) |
| `web/index.html` | 건물 레이어 한 줄, 시점 15개, `skyEnvMap()` |
| `.claude/launch.json` | `yeongdeungpo-viewer` (포트 8771) |

새 파일: `config/buildings_yeongdeungpo.json`, `sbg/landmarks_yeongdeungpo.py`, `sbg/landmarks_yeouido.py`, `sbg/zones.py`, `blender/render_landmark.py`, 이 폴더의 문서.
