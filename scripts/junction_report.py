"""Junction reconstruction records (docs/roads/JUNCTION_RECONSTRUCTION_PLAN.md).

    python -I -X utf8 scripts/junction_report.py baseline [dir]   current junctions.json -> data/roads/junction_baseline.json
    python -I -X utf8 scripts/junction_report.py changes  [dir]   new junctions.json vs the baseline -> data/roads/junction_changes.json

dir: data/roads/tiles (default) or data/roads/site_<name>. Junctions of the baseline (built before junction ids were
fixed to the smallest OSM node id of the zone) are matched to the new build by their exact position: the zones
themselves did not change, so the same zone has the same representative point.
Defect types that only report (slivers, steep faces, creases) are kept but do not count as a failure.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILING = {"junction_surface_missing", "junction_seam_gap", "junction_folded_faces", "junction_new_marking_off"}


def _load(folder):
    d = json.loads((folder / "junctions.json").read_text(encoding="utf-8"))
    by_j = defaultdict(list)
    for it in d["issues"]:
        if it.get("junction") is not None:
            by_j[it["junction"]].append(it)
    return d, by_j


def baseline(folder):
    d, by_j = _load(folder)
    out = []
    for j in d["junctions"]:
        defects = sorted({it["type"] for it in by_j.get(j["id"], [])})
        out.append(dict(j, defects=defects, failing=sorted(set(defects) & FAILING)))
    summary = {"count": len(out), "by_type": dict(Counter(j["type"] for j in out)),
               "with_failing_defect": sum(bool(j["failing"]) for j in out),
               "defects": dict(Counter(t for j in out for t in j["defects"]))}
    return {"source": str(folder.relative_to(ROOT)), "id_note": "build ids (union-find representative node); matched to the "
            "fixed ids by position in junction_changes.json", "summary": summary, "junctions": out}


def changes(folder, base_path):
    base = json.loads(base_path.read_text(encoding="utf-8"))
    old = {(j["easting"], j["northing"]): j for j in base["junctions"]}
    d, by_j = _load(folder)
    out, failed = [], []
    for j in d["junctions"]:
        o = old.get((j["easting"], j["northing"]))
        now = sorted({it["type"] for it in by_j.get(j["id"], [])})
        before = o["defects"] if o else None
        new_fail = sorted((set(now) & FAILING) - set(before or []))
        rec = {"id": f"J{j['id']}", "type": j["type"], "legacy_type": o["type"] if o else None,
               "generator": j.get("generator", "legacy"), "changed": j.get("changed", []),
               "under_structure": j.get("under_structure", False),
               "easting": j["easting"], "northing": j["northing"], "checks_before": before, "checks_after": now,
               "new_failures": new_fail}
        if j.get("generator") == "new" or new_fail or rec["changed"]:
            out.append(rec)
        if new_fail and j.get("generator") == "new":
            objs = sorted({it["object"] for it in by_j.get(j["id"], []) if it["type"] in new_fail})
            failed.append({"id": f"J{j['id']}", "objects": objs, "easting": j["easting"], "northing": j["northing"],
                           "failures": new_fail})
    summary = {"junctions": len(d["junctions"]), "matched_to_baseline": sum(1 for r in out if r["checks_before"] is not None),
               "by_type": dict(Counter(j["type"] for j in d["junctions"])),
               "new_generator": sum(r["generator"] == "new" for r in out),
               "new_generator_passed": sum(r["generator"] == "new" and not r["new_failures"] for r in out),
               "new_generator_failed": len(failed),
               "changed_elements": dict(Counter(c for r in out for c in r["changed"]))}
    return {"source": str(folder.relative_to(ROOT)), "summary": summary, "failed": failed, "junctions": out}


if __name__ == "__main__":
    mode = sys.argv[1]
    folder = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "data/roads/tiles")
    if mode == "baseline":
        res, name = baseline(folder), "junction_baseline.json"
    else:
        base = ROOT / "data" / "roads" / ("junction_baseline.json" if folder.name == "tiles" else f"junction_baseline_{folder.name}.json")
        res, name = changes(folder, base), "junction_changes.json" if folder.name == "tiles" else f"junction_changes_{folder.name}.json"
    if mode == "baseline" and folder.name != "tiles":
        name = f"junction_baseline_{folder.name}.json"
    (ROOT / "data" / "roads" / name).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(name, json.dumps(res["summary"], ensure_ascii=False))
