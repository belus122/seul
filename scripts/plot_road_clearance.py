"""Before/after picture of the road clearance: the road model's carriageway and sidewalk, each moved building at
its mapped position (red outline) and at its shifted position (filled), unmoved buildings in grey.

Run: python -I scripts/plot_road_clearance.py [--site station]      -> output/buildings/preview/road_clearance_<site>.png
The picture is 0.25 m per pixel over a 300 m square around the site's densest cluster of moved buildings.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import shapely
import shapely.affinity
from rasterio import features
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbg import db, roads  # noqa: E402
from sbg.config import B, OUT, add_district_argument  # noqa: E402

PX, SIZE = 0.25, 300.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="station")
    add_district_argument(ap)
    args = ap.parse_args()
    x0, y0, x1, y1 = B["sites"][args.site]["bounds"]
    con = db.connect()
    builds = [b for b in db.buildings(con) if x0 - 200 <= b["x"] < x1 + 200 and y0 - 200 <= b["y"] < y1 + 200]
    moved = [b for b in builds if b["ref"].get("displacement", {}).get("distance_m")]
    if not moved:
        raise SystemExit("no moved building in this site")
    pts = np.array([[b["x"], b["y"]] for b in moved])
    cell = np.floor(pts / 100.0)
    keys, counts = np.unique(cell, axis=0, return_counts=True)
    cx, cy = (keys[np.argmax(counts)] + 0.5) * 100.0
    e0, n1 = cx - SIZE / 2, cy + SIZE / 2
    n = int(SIZE / PX)
    tr = from_origin(e0, n1, PX, PX)
    occ = roads.Occupancy()
    c0, r0 = int(round(e0 / roads.CELL)), int(round(-n1 / roads.CELL))
    car, walk = occ.window(c0, r0, c0 + int(SIZE / roads.CELL), r0 + int(SIZE / roads.CELL))
    k = int(roads.CELL / PX)
    car, walk = np.kron(car, np.ones((k, k), bool)), np.kron(walk, np.ones((k, k), bool))
    img = np.zeros((3, n, n), np.uint8) + 238
    for c, m in (((70, 72, 76), car), ((176, 170, 160), walk)):
        for i in range(3):
            img[i][m] = c[i]

    def paint(polys, rgb, outline=False):
        polys = [p.boundary.buffer(0.3) if outline else p for p in polys]
        if not polys:
            return
        m = features.rasterize([(p, 1) for p in polys], out_shape=(n, n), transform=tr, fill=0, dtype="uint8")
        for i in range(3):
            img[i][m == 1] = rgb[i]

    box = shapely.box(e0, n1 - SIZE, e0 + SIZE, n1)
    near = [b for b in builds if b["poly"].intersects(box)]
    paint([b["poly"] for b in near if not b["ref"].get("displacement", {}).get("distance_m")], (150, 156, 164))
    mv = [b for b in near if b["ref"].get("displacement", {}).get("distance_m")]
    paint([b["poly"] for b in mv], (60, 150, 90))
    paint([shapely.affinity.translate(b["poly"], -b["ref"]["displacement"]["east_m"], -b["ref"]["displacement"]["north_m"])
           for b in mv], (215, 50, 50), outline=True)
    stuck = [b for b in near if b["ref"].get("displacement", {}).get("result") == "not_moved"]
    paint([b["poly"] for b in stuck], (230, 150, 40))
    out = OUT / "preview" / f"road_clearance_{args.site}.png"
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(out, "w", driver="PNG", width=n, height=n, count=3, dtype="uint8") as d:
            d.write(img)
    print(out, f"centre E {cx:.0f} N {cy:.0f}, moved buildings in view {len(mv)}, not moved {len(stuck)}")


if __name__ == "__main__":
    main()
