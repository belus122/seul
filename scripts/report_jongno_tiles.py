"""Per-tile and per-dong status of the 종로구 build, including what the general report does not count: hanok,
heritage items of the heritage layer, buildings left to the heritage layer.

Run: python -I scripts/report_jongno_tiles.py      (after build_buildings / validate_buildings --district jongno)
Writes output/buildings_jongno/reports/tiles_jongno.csv and dongs_jongno.csv.
"""
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.argv += ["--district", "jongno"] if "--district" not in sys.argv else []

from sbg.config import DB_PATH, OUT, TILE, tile_id, tile_of  # noqa: E402
from stg.config import ROOT  # noqa: E402


def main():
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    reg = json.loads((ROOT / "output" / "heritage" / "registry.json").read_text(encoding="utf-8"))
    heritage = Counter()
    for it in reg["items"]:
        if it["district"] == "종로구" and it.get("tm") and it["model"]["status"] == "modelled":
            heritage[tile_id(*tile_of(*it["tm"]))] += 1
    excluded = Counter()
    for b in json.loads((OUT / "reports" / "heritage_excluded.json").read_text(encoding="utf-8"))["buildings"]:
        excluded[tile_id(*tile_of(b["x"], b["y"]))] += 1
    per_tile = defaultdict(Counter)
    per_dong = defaultdict(Counter)
    dongs_of_tile = defaultdict(Counter)
    for b in con.execute("SELECT tile_id, district_id, geometry_type, generation_status, collision_status FROM buildings"):
        for c in (per_tile[b["tile_id"]], per_dong[b["district_id"]]):
            c["buildings"] += 1
            c["hanok"] += "hanok" in (b["geometry_type"] or "")
            c["generated"] += (b["generation_status"] or "").startswith("generated")
            c["road_overlap"] += b["collision_status"] == "road_overlap"
        dongs_of_tile[b["tile_id"]][b["district_id"]] += 1
    rows = []
    for t in con.execute("SELECT * FROM tiles ORDER BY tile_id"):
        tid = t["tile_id"]
        c = per_tile[tid]
        rows.append({"tile_id": tid, "dongs": " / ".join(d for d, _ in dongs_of_tile[tid].most_common()),
                     "e_min": t["e_min"], "n_min": t["n_min"], "e_max": t["e_min"] + TILE, "n_max": t["n_min"] + TILE,
                     "buildings": c["buildings"], "hanok": c["hanok"], "heritage_items_modelled": heritage[tid],
                     "left_to_heritage_layer": excluded[tid], "generated": c["generated"],
                     "validation_road_overlap": c["road_overlap"], "export_status": t["export_status"],
                     "bytes": t["bytes"]})
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    with open(OUT / "reports" / "tiles_jongno.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "reports" / "dongs_jongno.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dong", "buildings", "hanok", "generated", "validation_road_overlap"])
        for d, c in sorted(per_dong.items(), key=lambda kv: -kv[1]["buildings"]):
            w.writerow([d, c["buildings"], c["hanok"], c["generated"], c["road_overlap"]])
    print(json.dumps({"tiles": len(rows), "buildings": sum(r["buildings"] for r in rows),
                      "hanok": sum(r["hanok"] for r in rows), "generated": sum(r["generated"] for r in rows),
                      "exported_tiles": sum(r["export_status"] == "exported" for r in rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
