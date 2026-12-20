"""Build the road model: network -> alignment -> heights -> meshes -> tiles.

Run: python -I scripts/build_roads.py                 whole of Seoul  -> data/roads/tiles/
     python -I scripts/build_roads.py --site ramp     one test site   -> data/roads/site_ramp/
Test sites are listed in config/roads.json (ramp, tunnel, elevated).
Also writes what the terrain needs in order to fit the roads (data/roads[/site_x]/terrain_fit.tif,
terrain_holes.json), runs the geometric checks (srg.checks) and writes a build report and junctions.json
(every junction with its type and mesh measures, and every defect found: type, junction id, Blender object,
position). The exit code is 1 if a check fails; the outputs are still written so the failure can be inspected.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg import dem, tiling  # noqa: E402
from stg.compose import _write  # noqa: E402
from stg.config import CFG, EPSG, ROOT, SPACING  # noqa: E402
from srg import alignment, assemble, checks, export, network, observe, profile, surface  # noqa: E402
from srg.config import R  # noqa: E402
from pyproj import Transformer  # noqa: E402


def noise_lines():
    data = json.loads((ROOT / R["noise_barriers"]["file"]).read_text(encoding="utf-8"))
    to_tm = Transformer.from_crs(4326, EPSG, always_xy=True)
    out = []
    for el in data["elements"]:
        if el["type"] == "way" and len(el.get("geometry", [])) >= 2:
            e, n = to_tm.transform([p["lon"] for p in el["geometry"]], [p["lat"] for p in el["geometry"]])
            out.append(shapely.LineString(np.column_stack([e, n])))
    return out


def main():
    site = sys.argv[sys.argv.index("--site") + 1] if "--site" in sys.argv else None
    window = R["test_sites"][site]["window"] if site else None
    out = ROOT / "data" / "roads" / (f"site_{site}" if site else "tiles")
    started = time.time()
    log = lambda msg: print(f"[{time.time() - started:6.0f} s] {msg}", flush=True)

    net = network.load(window)
    log(f"network: {json.dumps(network.summary(net), ensure_ascii=False)}")
    st = alignment.build(net)
    deviation = alignment.vertex_deviation(net, st)
    log(f"alignment: {len(st['xy'])} stations, original vertices within {deviation['max_m']} m (mean {deviation['mean_m']} m)")
    terrain = profile.Terrain()
    spots = observe.road_spots(net, st, terrain)
    use = spots["deck"] & ~spots["held"]
    z, info = profile.solve(net, st, terrain, {"station": spots["station"][use], "z": spots["z"][use]})
    log(f"profile: {info['unknowns']} unknowns, rounds {info['history']}")
    m = surface.prepare(net, st, z, info)
    sink = export.TileWriter(Path(tempfile.mkdtemp(prefix="srg_tiles_")))        # outside the synced project folder
    asm = assemble.build(m, terrain, noise_lines(), sink)
    log(f"assembled: {dict(asm.stats)}")
    result = checks.run(asm)
    log("checks: " + ", ".join(f"{k} {'ok' if v['pass'] else 'FAILED'}" for k, v in result.items() if isinstance(v, dict) and "pass" in v))
    index = sink.finish(out, {"name": R["name"], "version": R["version"], "site": site, "crs_epsg": EPSG,
                              "world_origin": CFG["world_origin"]})
    transform = dem.master_grid(terrain.extent, SPACING)[0]
    fitted = np.where(np.abs(asm.work.height - terrain.dem) > 1e-4, asm.work.height, np.nan).astype(np.float32)
    _write(out / "terrain_fit.tif", fitted, transform, np.nan)
    (out / "terrain_floor.tif").unlink(missing_ok=True)           # replaced by terrain_fit.tif
    (out / "terrain_holes.json").write_text(json.dumps([shapely.to_wkt(p, rounding_precision=2) for p in asm.holes]), encoding="utf-8")
    issues = checks.records(asm)
    (out / "junctions.json").write_text(json.dumps({"junctions": asm.junctions, "issues": issues}, ensure_ascii=False),
                                        encoding="utf-8")
    summary = {}
    for rec in issues:
        level = summary.setdefault(rec["severity"], {})
        level[rec["type"]] = level.get(rec["type"], 0) + 1
    np.savez_compressed(out / "model.npz", xy=m.xy, z=m.z, s=m.s, ptr=m.ptr, wl=m.wl, wr=m.wr, cross=m.cross, tan=m.tan,
                        slope=info["slope"], ground=info["ground"], env=info["env"], trench=info["trench"],
                        eff=np.select([asm.eff == "tunnel", asm.eff == "bridge"], [2, 1], 0).astype(np.int8),
                        d_abut=info["d_abut"],
                        cross_upper=info["crossings"]["upper"], cross_lower=info["crossings"]["lower"],
                        cross_need=info["crossings"]["need"], spot_station=spots["station"], spot_z=spots["z"],
                        spot_deck=spots["deck"], spot_held=spots["held"],
                        k0=asm.k0, k1=asm.k1,
                        portal_st=np.array([p["st"] for p in asm.work.portals], np.int64),
                        portal_out=np.array([p["out"] for p in asm.work.portals], np.int8),
                        portal_bored=np.array([p["bored"] for p in asm.work.portals], bool))
    if site:      # terrain tiles of the site, fitted to its roads (the full build does this in build_tiles.py)
        tiling.export_tiles(ROOT / "data" / "processed", out / "terrain", {"height": fitted, "holes": asm.holes},
                            [t["id"] for t in index["tiles"]])
        log("site terrain fitted")
    tris = {f"lod{k}": sum(t.get(f"triangles_lod{k}", 0) for t in index["tiles"]) for k in export.LODS}
    report = {"site": site, "seconds": round(time.time() - started), "network": network.summary(net),
              "vertex_deviation": deviation, "profile_rounds": info["history"],
              "unordered_crossings": info["unordered_crossings"], "assembly": dict(asm.stats),
              "faces_removed_on_export": dict(sink.removed), "checks": result,
              "issue_records": {"file": "junctions.json", "count": len(issues), "by_severity": summary,
                                "fixed": 0, "repaired_by_the_build": {"faces_dropped_on_export": dict(sink.removed),
                                                                     "footprint_overlaps_absorbed_per_round": [int(v) for v in getattr(m, "footprint_overlaps", [])]}},
              "tiles": len(index["tiles"]), "triangles": tris}
    (out / "build_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    log(f"tiles: {len(index['tiles'])}, triangles {tris}")
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
