"""Build the heritage layer: registry, models, web tiles, per-site files, manifest.

Run:  python -I scripts/build_heritage.py [--only code1,code2]
Needs data/raw/heritage/ (scripts/fetch_heritage.py) and the terrain master grids (data/processed/).
Writes output/heritage/: textures/, props/, tiles/lod0..2/, tiles/instances/, sites/, registry.json, manifest.json,
reports/build_report.json.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import shapely  # noqa: E402

from stg.config import CFG, E0, N0  # noqa: E402
from stg.coords import tm_to_lonlat  # noqa: E402
from shg import sites, textures  # noqa: E402
from shg.config import H, OUT  # noqa: E402
from shg.sites import jsonable, site_kind  # noqa: E402
from shg.materials import MATERIALS  # noqa: E402


def official_area_m2(text):
    m = re.search(r"([\d,]+(?:\.\d+)?)\s*㎡", text or "")
    return float(m.group(1).replace(",", "")) if m else None


def registry_records(reg, plan, owner, C, status, sites_out):
    site_files = {s["id"]: s for s in sites_out}
    owned = {}
    for key, meta in C.features.items():
        if meta.get("kind") != "ground":              # a lawn alone does not make an item 'modelled'
            owned.setdefault(meta.get("item"), []).append(key)
    out = []
    for item in reg:
        iid = item["id"]
        pl = plan.get(iid, {})
        keys = owned.get(iid, [])
        in_site = [s for s, ks in C.site_keys.items() if any(k in ks for k in keys) and s != iid]
        rec = dict(item)
        if item["world"]:
            from shg import terrain
            gz = float(terrain.ground(item["tm"][0] - E0, item["tm"][1] - N0))
            rec["world"] = [item["world"][0], round(gz, 2) if np.isfinite(gz) else None, item["world"][1]]
        boundary = pl.get("boundary")
        # the official area is a site area only for site-type records; '건물 1동, 토지 ..' is the land of one building
        area = None if ("건물" in item["area_text"] or pl.get("synthetic")) else official_area_m2(item["area_text"])
        rec["boundary"] = None
        if boundary is not None:
            ring = np.asarray(sites.largest(boundary).exterior.coords)
            lon, lat = tm_to_lonlat(ring[:, 0] + E0, ring[:, 1] + N0)
            rec["boundary"] = dict(source=pl.get("boundary_source"), synthetic=bool(pl.get("synthetic")), area_m2=round(boundary.area, 1),
                                   official_area_m2=area,
                                   area_ratio=round(boundary.area / area, 3) if area else None,
                                   lonlat=[[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)][::max(1, len(ring) // 400)])
        own = pl.get("own")
        rec["match"] = dict(method=pl.get("method"), osm=own.ref if own is not None else None,
                            osm_name=own.name if own is not None else None, curated=bool(pl.get("cfg")))
        if pl.get("rejected"):
            rec["match"]["rejected"] = list(pl["rejected"].values())   # config match.era_check
        modelled = bool(keys)
        if modelled:
            status_ = "modelled"
        elif item["tm"]:
            status_ = "marker_only"
        else:
            status_ = "no_location"
        rec["model"] = dict(status=status_, features=len(keys), site_file=site_files.get(iid, {}).get("glb"),
                            part_of=in_site, counts=jsonable(status.get(iid, {})),
                            tiles=site_files.get(iid, {}).get("tiles", []))
        if status_ == "marker_only":
            rec["model"]["reason"] = ("공개 형상 자료(OSM 도형 등)를 찾지 못했거나 유물·터처럼 형상을 만들 근거가 없음"
                                      if item["class"][0] != "자연유산" else "자연유산: 위치만 표시")
        if pl.get("cfg"):
            conf = "high" if (own is not None or boundary is not None or keys) else "medium"
        elif modelled:
            conf = "medium (auto match)"
        else:
            conf = "location only"
        rec["confidence"] = conf
        rec["state_note"] = pl.get("cfg", {}).get("note") or "현재 OSM에 그려진 모습(복원·재건 포함)을 기준으로 함"
        rec["verification"] = "pending (scripts/validate_heritage.py)"
        out.append(rec)
    return out


def historical(world, plan):
    out = []
    for h in H["historical_layer"]["items"]:
        loc, src = None, None
        if h.get("osm_name"):
            cands = [f for f in world.f.values() if h["osm_name"] in f.name and ("터" in f.name or f.type == "node")]
            if cands:
                f = cands[0]
                p = f.geom.representative_point() if f.geom.geom_type != "Point" else f.geom
                loc, src = (p.x, p.y), f"osm {f.ref} ({f.name})"
        if loc is None and h.get("near") in plan:
            loc, src = tuple(plan[h["near"]]["xy"]), f"근처 등록 유산({h['near']})의 공식 좌표: 정확한 위치 아님"
        rec = dict(h, world=None, location_source=src or "위치 자료를 찾지 못함", reconstructed=False)
        if loc is not None:
            from shg import terrain
            rec["world"] = [round(loc[0], 2), round(float(terrain.ground(*loc)), 2), round(-loc[1], 2)]
        out.append(rec)
    return out


def main():
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tex_info = textures.write_all(OUT / "textures")
    print(f"textures: {len(tex_info)} ({time.time() - t0:.0f}s)")
    reg, plan, owner, C, status, world = sites.build(only)
    tiles, sites_out, prop_files, tris = sites.export(reg, plan, owner, C, status, world, tex_info)
    records = registry_records(reg, plan, owner, C, status, sites_out)
    hist = historical(world, plan)
    (OUT / "registry.json").write_text(json.dumps(dict(
        name="SEOUL HERITAGE GENESIS registry", generated=time.strftime("%Y-%m-%d %H:%M"),
        source="국가유산청 open API (data/raw/heritage/khs_*), OpenStreetMap (osm_*)",
        categories=H["registry"]["categories"], fields_doc="shg/registry.py",
        items=records, historical=hist), ensure_ascii=False, indent=1), encoding="utf-8")
    lon0, lat0 = tm_to_lonlat(E0, N0)
    manifest = dict(
        name="SEOUL HERITAGE GENESIS", version=H["version"],
        origin=dict(epsg=CFG["horizontal_crs_epsg"], easting=E0, northing=N0, lon=round(float(lon0), 7), lat=round(float(lat0), 7)),
        world_frame="x = easting - origin, y = height (m), z = -(northing - origin). Same frame and origin as the terrain.",
        tile_size_m=sites.TILE, lod_distances_m=sites.LOD_DISTANCES, tiles_path="tiles/", instances_path="tiles/instances/",
        textures_path="textures/", props_path="props/", props=prop_files, registry="registry.json",
        materials={k: dict(texture=v["texture"], factor=list(v.get("factor", (1, 1, 1))), color=list(v.get("color", (1, 1, 1))),
                           roughness=v["rough"], metalness=v.get("metal", 0.0), transparent=v.get("alpha") == "BLEND",
                           opacity=v.get("opacity", 1.0), panel=bool(v.get("panel")),
                           texture_size_m=tex_info[v["texture"]].get("size_m") if v["texture"] else None)
                   for k, v in MATERIALS.items()},
        instance_format="[kind, x, y, z, rotation_y, scale, site id] in the world frame",
        tiles=sorted(tiles, key=lambda t: t["id"]), sites=sites_out, historical=hist)
    (OUT / "manifest.json").write_text(json.dumps(jsonable(manifest), ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "reports").mkdir(exist_ok=True)
    by_status = {}
    for r in records:
        by_status[r["model"]["status"]] = by_status.get(r["model"]["status"], 0) + 1
    report = dict(seconds=round(time.time() - t0), features=len(C.features), instances=len(C.instances),
                  tiles=len(tiles), sites=len(sites_out), triangles_by_lod=tris, registry_items=len(records),
                  registry_by_status=by_status,
                  feature_kinds={k: sum(1 for m in C.features.values() if m.get("kind") == k)
                                 for k in sorted({m.get("kind") for m in C.features.values()})},
                  site_status=jsonable(status))
    (OUT / "reports" / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "site_status"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
