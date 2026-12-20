"""Build the master terrain for the whole Seoul extent.

Run: python -I scripts/build_dem.py [--reuse-dtm]
  1. Copernicus GLO-30 + its water mask -> data/processed/cop30/   (context outside Seoul, water level)
  2. official contours + spot heights   -> contour_dtm.tif         (bare earth inside Seoul)
  3. compose: merge, feather, water, land cover -> master_*.tif + master_meta.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg import compose, dem  # noqa: E402
from stg.config import CFG, ROOT  # noqa: E402

OUT = ROOT / "data" / "processed"


def main():
    extent = CFG["master_extent"]
    started = time.time()
    for cfg, path, _ in dem.find_sources(extent):
        print(json.dumps(dem.inspect(path), ensure_ascii=False))
    cop = dem.build_master(extent, OUT / "cop30")
    print("cop30:", json.dumps(cop["stats"]))
    print("wbm:", json.dumps(dem.build_water_mask(extent, OUT / "cop30")))
    meta = compose.build(extent, OUT, reuse_dtm="--reuse-dtm" in sys.argv,
                         progress=lambda n: print(f"  contour block {n}", flush=True) if n % 10 == 0 else None)
    print(json.dumps({k: meta[k] for k in ("spacing_m", "width", "height", "contour", "registration_check",
                                             "median_dtm_minus_cop30_on_flat_ground_m", "water", "stats")},
                     indent=2, ensure_ascii=False))
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
