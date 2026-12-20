"""Quality-check the master grid and cut it into tiles.

Run: python -I scripts/build_tiles.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg import coords, dem, quality, tiling  # noqa: E402
from stg.config import CFG, E0, N0, ROOT, SPACING  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
TILES = ROOT / "data" / "tiles"
REPORTS = ROOT / "output" / "reports"
GLB = ROOT / "output" / "glb"


def write_manifest(index):
    """Small tile list for the web loader (web/seoul-terrain.js). World frame: x east, y up, z south."""
    lon, lat = coords.tm_to_lonlat(E0, N0)
    ext = index["extent"]
    manifest = {
        "name": CFG["name"], "version": CFG["version"],
        "origin": {"epsg": index["crs_epsg"], "easting": E0, "northing": N0,
                   "lon": round(float(lon), 7), "lat": round(float(lat), 7)},
        "world_frame": "x = easting - origin, y = height (m), z = -(northing - origin)",
        "tile_size_m": index["tile_size_m"], "grid": index["grid"],
        "grid_origin": {"x": ext["e_min"] - E0, "z": -(ext["n_max"] - N0)},
        "lods": [{"path": f"lod{i}/", "vertex_spacing_m": SPACING * s} for i, s in enumerate(index["lod_steps"])],
        "water_path": "water/", "districts": "districts.json",
        "outline": "Tiles are cut on the Seoul city boundary; a wall drops from the cut edge to rim_base_m.",
        "rim_base_m": CFG["city_rim"]["base_m"],
        "tiles": [{"id": t["id"], "tx": t["tx"], "ty": t["ty"], "x": t["e_min"] - E0, "z": -(t["n_max"] - N0),
                   "h_min": round(t["h_min"], 1), "h_max": round(t["h_max"], 1), "lods": t["lods"],
                   "water": t["has_water_mesh"], "inside": t["inside_city_fraction"]}
                  for t in index["tiles"]],
    }
    GLB.mkdir(parents=True, exist_ok=True)
    (GLB / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PROCESSED / "master_meta.json").read_text(encoding="utf-8"))
    report = quality.analyse(dem.read_master(PROCESSED), dem.read_master(PROCESSED, "master_water.tif"),
                             meta["extent"], CFG["dem_sources"][0]["native_spacing_note"])
    report["peaks_note"] = CFG["reference_peaks_note"]
    report["peaks"] = quality.peaks(dem.read_master(PROCESSED), meta["extent"], CFG["reference_peaks"])
    fit = None
    roads = ROOT / "data" / "roads" / "tiles"
    if (roads / "terrain_fit.tif").exists():          # the road model asks the terrain mesh to make room for it
        import shapely
        fit = {"height": dem.read_master(roads, "terrain_fit.tif"),
               "holes": [shapely.from_wkt(w) for w in json.loads((roads / "terrain_holes.json").read_text(encoding="utf-8"))]}
        print(f"fitting the terrain mesh to the roads: {len(fit['holes'])} holes")
    index = tiling.export_tiles(PROCESSED, TILES, fit)
    index["reference_points"] = report["peaks"]
    (TILES / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    write_manifest(index)
    districts = tiling.district_lines(PROCESSED)
    (GLB / "districts.json").write_text(json.dumps(districts, separators=(",", ":"), ensure_ascii=False),
                                        encoding="utf-8")
    report["districts"] = [{"name": d["name"], "area_km2": d["area_km2"]} for d in districts]
    report["tile_edges"] = tiling.verify_edges(TILES)
    classes = {}
    for t in index["tiles"]:
        classes[t["class"]] = classes.get(t["class"], 0) + 1
    report["tiles"] = {"count": len(index["tiles"]), "grid": index["grid"], "by_class": classes}
    (REPORTS / "quality_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    brief = {k: report[k] for k in ("missing_fraction", "height_min_m", "height_max_m", "slope_deg",
                                    "max_adjacent_step_m", "water_surface_roughness_m", "tile_edges", "tiles")}
    brief["steep_cells"] = report["steep_cells"]["count"]
    brief["spikes"] = report["spikes"]["count"]
    print(json.dumps(brief, indent=2))
    for p in report["peaks"]:
        print(f"{p['name']:28s} DEM {p['dem_peak_m']:6.1f}  cited {p['cited_m_unverified']:6.1f}  "
              f"diff {p['dem_minus_cited_m']:+6.1f}  seed offset {p['offset_from_seed_m']:4.0f} m  "
              f"relief {p['relief_within_3km_m']:6.1f}  boundary={p['on_search_boundary']}")


if __name__ == "__main__":
    main()
