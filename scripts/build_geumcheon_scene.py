"""금천구 장면 레이어: 철도 선로·승강장, 호암산성 한우물·석구상과 유적 표지, 등산로·안양천 자전거길·보행 교량,
운동시설, 정류장·지하철 출입구·송전탑, 호암산 산림 (sbg/scene_geumcheon.py).

Run: python -I scripts/build_geumcheon_scene.py                 the whole layer -> output/scene_geumcheon
     python -I scripts/build_geumcheon_scene.py --site hoapsa   one test area (config/buildings_geumcheon.json "sites";
                                                                tiles are written, the manifest is not)
Needs the district's raw downloads (scripts/fetch_buildings.py --district geumcheon) and, for the forest to keep
clear of buildings, its building database (scripts/build_building_db.py --district geumcheon).
The viewer loads the layer like a building layer (web/index.html BUILDING_LAYERS).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if not any(a.startswith("--district") for a in sys.argv):
    sys.argv += ["--district", "geumcheon"]

from sbg import scene_geumcheon  # noqa: E402
from sbg.config import B, add_district_argument  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    add_district_argument(ap)
    args = ap.parse_args()
    t0 = time.time()
    summary = scene_geumcheon.build(only=B["sites"][args.site]["bounds"] if args.site else None)
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
