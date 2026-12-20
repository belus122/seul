"""구로구 철도 레이어: 지상 선로(경인선·경부선·구로차량사업소·천왕차량사업소), 2호선 고가, 안양천철교·구로역 남쪽
입체 교차 교량, 승강장과 지붕, 전철주 (sbg/rail_guro.py).

Run: python -I scripts/build_guro_rail.py                       the whole layer -> output/rail_guro
     python -I scripts/build_guro_rail.py --site sindorim       one test area (config/buildings_guro.json "sites";
                                                                tiles are written, the manifest is not)
Needs data/raw/buildings/osm/guro_rail.json (scripts/fetch_buildings.py --district guro).
The viewer loads the layer like a building layer (web/index.html BUILDING_LAYERS); Blender renders it through
config blender_extra_layers. Validation: python -I scripts/validate_guro_rail.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if not any(a.startswith("--district") for a in sys.argv):
    sys.argv += ["--district", "guro"]

from sbg import rail_guro  # noqa: E402
from sbg.config import B, add_district_argument  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    add_district_argument(ap)
    args = ap.parse_args()
    t0 = time.time()
    summary = rail_guro.build(only=B["sites"][args.site]["bounds"] if args.site else None)
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
