"""Raw building sources -> Python records in EPSG:5186. Nothing here writes to data/raw.

    osm_buildings()   OpenStreetMap footprints (and building:part volumes) inside the district
    ledger()          Seoul building register title sheets (건축물대장 표제부): floors, height, use, year
    shops()           Small-business store list: address -> coordinate pairs and the floors shops occupy
    clsm_footprints() CLSM footprints (imagery-derived, no attributes) inside the district      [optional source]
    survey_points()   Seoul 2018 building inventory: centroid, footprint area, floors, name      [optional source]
    elevators()       Lift register list: road address -> coordinate of buildings with lifts     [optional source]

Optional sources are used only when the district configuration names them (keys "clsm", "survey2018", "elevators").
Their district extracts are cached under the district's data folder and rebuilt when the raw file is newer.
"""
import csv
import io
import json
import re
import zipfile

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from stg import vector
from stg.config import EPSG, ROOT

from .config import B

_to_tm = Transformer.from_crs(4326, EPSG, always_xy=True)


def dong_polygons():
    """[(name, polygon)] of the administrative dongs (OSM admin_level=8) in the configured dong file."""
    data = json.loads((ROOT / B["dongs"]["file"]).read_text(encoding="utf-8"))
    out = []
    for el in data["elements"]:
        lines = [LineString(_ring(m["geometry"])) for m in el["members"]
                 if m["type"] == "way" and m.get("role") == "outer" and len(m.get("geometry", [])) > 1]
        name = el["tags"]["name"]
        out.append((B["dongs"].get("rename", {}).get(name, name), unary_union(list(polygonize(unary_union(lines))))))
    return out


def district_polygon():
    """Outline of the area being built: the whole district, or, when the configuration lists
    district.admin_dongs, the union of those administrative dongs clipped to the district."""
    name = B["district"]["name"]
    whole = next((poly for poly, nm, _ in vector.districts() if nm == name), None)
    if whole is None:
        raise ValueError(f"district {name} not found in the terrain project's district file")
    wanted = B["district"].get("admin_dongs")
    if not wanted:
        return whole
    dongs = dict(dong_polygons())
    missing = [d for d in wanted if d not in dongs]
    if missing:
        raise ValueError(f"administrative dongs not found in {B['dongs']['file']}: {missing}")
    # closing by 2 m joins the slivers left between separately mapped dong outlines
    return unary_union([dongs[d] for d in wanted]).buffer(2.0).buffer(-2.0).intersection(whole)


def _ring(geometry):
    lon = [p["lon"] for p in geometry]
    lat = [p["lat"] for p in geometry]
    e, n = _to_tm.transform(lon, lat)
    return np.column_stack([e, n])


def _way_polygon(el):
    g = el.get("geometry") or []
    if len(g) < 4:
        return None
    xy = _ring(g)
    if not np.allclose(xy[0], xy[-1], atol=1e-6):
        return None
    return Polygon(xy)


def _relation_polygon(el):
    def area(role):
        lines = [LineString(_ring(m["geometry"])) for m in el.get("members", [])
                 if m["type"] == "way" and m.get("role", "") == role and len(m.get("geometry", [])) > 1]
        return unary_union(list(polygonize(unary_union(lines)))) if lines else Polygon()
    outer = area("outer")
    if outer.is_empty and B["osm"].get("building_relations") and el.get("tags", {}).get("type") == "building":
        outer = area("outline")        # Simple 3D Buildings relation (optional, config osm.building_relations)
    return outer.difference(area("inner")) if not outer.is_empty else None


def _largest_polygon(geom):
    """Valid single Polygon (the largest piece) or None."""
    if geom is None or geom.is_empty:
        return None
    geom = shapely.make_valid(geom)
    polys = [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > 0]
    if not polys:
        return None
    return shapely.geometry.polygon.orient(max(polys, key=lambda g: g.area))


def osm_buildings():
    """[{osm, tags, poly, part}] for every OSM building or building:part whose inside point lies in the district.

    'osm' is 'way/123' or 'relation/45'. 'part' is True for building:part volumes (Simple 3D Buildings).
    Underground structures are skipped. Geometry is repaired (make_valid) and the largest piece is kept."""
    data = json.loads((ROOT / B["osm"]["file"]).read_text(encoding="utf-8"))
    district = district_polygon()
    shapely.prepare(district)
    out, skipped = [], {"no_geometry": 0, "outside": 0, "underground": 0, "tiny": 0}
    # optional (config osm.include): buildings just across the district line that belong to this district's
    # townscape (중구: 남산서울타워 stands 30 m inside 용산구). Their building:part volumes come with them.
    include = set(B["osm"].get("include") or ())
    # optional (config osm.split): a multipolygon whose outer rings are separate volumes (서울역: three blocks of
    # one complex) becomes one footprint per ring, 'relation/<id>-<k>', k counted from south to north
    split = set(B["osm"].get("split") or ())
    # optional (config osm.ignore {osm id: reason}): a mapped outline shown to be wrong (구로구: a 447 m strip tagged
    # as one cafe building). It is dropped before matching, so the other footprint sources can fill its place.
    ignore = B["osm"].get("ignore") or {}

    def pieces(el):
        key = f"{el['type']}/{el['id']}"
        if key in split and el["type"] == "relation":
            geom = _relation_polygon(el)
            parts = [] if geom is None else [g for g in shapely.get_parts(shapely.make_valid(geom))
                                             if g.geom_type == "Polygon" and g.area > 0]
            parts.sort(key=lambda g: g.centroid.y)
            return [(f"{key}-{k}", shapely.geometry.polygon.orient(g)) for k, g in enumerate(parts, 1)]
        return [(key, _largest_polygon(_way_polygon(el) if el["type"] == "way" else _relation_polygon(el)))]

    included = []
    if include:
        for el in data["elements"]:
            if f"{el['type']}/{el['id']}" in include:
                included += [poly.buffer(1.0) for _, poly in pieces(el) if poly is not None]
    for el in data["elements"]:
        tags = el.get("tags", {})
        if f"{el['type']}/{el['id']}" in ignore:
            skipped["ignored"] = skipped.get("ignored", 0) + 1
            continue
        for osm_id, poly in pieces(el):
            if poly is None:
                skipped["no_geometry"] += 1
                continue
            pt = poly.representative_point()
            if district.contains(pt):
                pass
            elif f"{el['type']}/{el['id']}" in include or ("building:part" in tags and any(g.contains(pt) for g in included)):
                pass
            else:
                skipped["outside"] += 1
                continue
            if tags.get("location") == "underground" or tags.get("layer", "0").lstrip("-").isdigit() and int(tags.get("layer", "0")) < 0:
                skipped["underground"] += 1
                continue
            if poly.area < B["osm"]["min_area_m2"]:
                skipped["tiny"] += 1
                continue
            out.append({"osm": osm_id, "tags": tags, "poly": poly,
                        "part": "building:part" in tags and "building" not in tags})
    return out, skipped, data.get("osm3s", {}).get("timestamp_osm_base")


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def _int(text):
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return 0


def ledger():
    """Register title sheets as dicts with normalised keys. One row = one building (동)."""
    rows = []
    wanted = set(B["ledger"].get("legal_dongs") or ())      # optional: an area that is part of a district
    with open(ROOT / B["ledger"]["file"], encoding=B["ledger"]["encoding"], newline="",
              errors=B["ledger"].get("errors", "strict")) as f:     # optional: a stray byte in a free-text field
        for r in csv.DictReader(f):
            if wanted and r["법정동코드명"].strip() not in wanted:
                continue
            rows.append({
                "serial": r["건축물대장일련번호"],
                "dong": r["법정동코드명"].strip(),
                "lot": (_int(r["주지번"]), _int(r["부지번"])),
                "lot_kind": r["대지구분코드명"].strip(),
                "road": r["새주소도로코드명"].strip(),
                "road_no": (_int(r["새주소주지번"]), _int(r["새주소부지번"])),
                "address": r["대지위치"].strip(),
                "name": r["동명"].strip(),
                "main": r["주부속구분코드명"].strip() != "부속건축물",
                "kind": r["대장구분코드명"].strip(),
                "usage": r["주용도코드명"].strip(),
                "usage_detail": r["기타용도내용"].strip(),
                "structure": r["구조코드명"].strip(),
                "roof": r["지붕코드명"].strip(),
                "roof_detail": r["기타지붕명"].strip(),
                "footprint_m2": _num(r["건축면적"]),
                "site_m2": _num(r["대지면적"]),
                "gfa_m2": _num(r["연면적"]),
                "floors": _int(r["지상층수"]),
                "basements": _int(r["지하층수"]),
                "height_m": _num(r["높이"]),
                "households": _int(r["세대수"]) + _int(r["가구수"]),
                "approved": r["사용승인일자"].strip()[:10],
                "collected": r["데이터수집일"].strip()[:10],
            })
    return rows


def shops():
    """Store rows of the district: address keys, building name, floor text, EPSG:5186 position."""
    cfg = B["shops"]
    z = zipfile.ZipFile(ROOT / cfg["zip"])
    info = next(i for i in z.infolist() if cfg["member_contains"] in i.filename)
    out = []
    with z.open(info) as raw:
        for r in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")):
            if r["시군구코드"] != B["district"]["sigungu_code"]:
                continue
            lon, lat = _num(r["경도"]), _num(r["위도"])
            if not (lon and lat):
                continue
            out.append({
                "dong": r["법정동명"].strip(),
                "admin_dong": r["행정동명"].strip(),
                "lot": (_int(r["지번본번지"]), _int(r["지번부번지"])),
                "road": r["도로명"].strip().split(" ")[-1],
                "road_no": (_int(r["건물본번지"]), _int(r["건물부번지"])),
                "bldg_mgmt_no": r["건물관리번호"].strip(),
                "name": r["건물명"].strip(),
                "floor": r["층정보"].strip(),
                "category": r["상권업종대분류명"].strip(),
                "lonlat": (lon, lat),
            })
    e, n = _to_tm.transform([s["lonlat"][0] for s in out], [s["lonlat"][1] for s in out])
    for s, x, y in zip(out, e, n):
        s["xy"] = (float(x), float(y))
    return out


_ROAD_NO = re.compile(r"^\s*(\d+)(?:-(\d+))?")


def osm_road_key(tags):
    """(road name, (main, sub)) from addr:street / addr:housenumber, or None."""
    street, number = tags.get("addr:street"), tags.get("addr:housenumber")
    if not street or not number:
        return None
    m = _ROAD_NO.match(number)
    if not m:
        return None
    return street.strip().split(" ")[-1], (int(m.group(1)), int(m.group(2) or 0))


# ---------------------------------------------------------------------------------------------- optional sources
def _cached(name, raw_path, build):
    """District extract of a large raw file: data/<district>/<name>.json, rebuilt when the raw file is newer."""
    from .config import DATA
    out = DATA / f"{name}.json"
    if out.exists() and out.stat().st_mtime >= raw_path.stat().st_mtime:
        return json.loads(out.read_text(encoding="utf-8"))
    data = build()
    DATA.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return data


def _clsm_extract(shp_path, district):
    """Rings (lon/lat) of the CLSM polygons whose bounding box meets the district's: [[record number, [ring, ...]]]."""
    import struct
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
    x0, y0, x1, y1 = district.buffer(50.0).bounds
    lon0, lat0 = to_ll.transform(x0, y0)
    lon1, lat1 = to_ll.transform(x1, y1)
    shx = np.fromfile(shp_path.with_suffix(".shx"), dtype=">i4", offset=100).reshape(-1, 2)
    start = shx[:, 0].astype(np.int64) * 2                       # byte offset of each record header
    shp = np.memmap(shp_path, dtype=np.uint8, mode="r")
    keep = []
    for a in range(0, len(start), 400000):                       # record bounding boxes, in blocks
        st = start[a:a + 400000]
        box = np.ascontiguousarray(shp[st[:, None] + 12 + np.arange(32)]).view("<f8")
        hit = (box[:, 0] <= lon1) & (box[:, 2] >= lon0) & (box[:, 1] <= lat1) & (box[:, 3] >= lat0)
        keep.extend((a + np.flatnonzero(hit)).tolist())
    out = []
    for k in keep:
        o = int(start[k])
        if struct.unpack_from("<i", shp, o + 8)[0] != 5:          # polygons only
            continue
        n_parts, n_points = struct.unpack_from("<2i", shp, o + 44)
        parts = list(struct.unpack_from(f"<{n_parts}i", shp, o + 52)) + [n_points]
        xy = np.frombuffer(shp, "<f8", n_points * 2, o + 52 + 4 * n_parts).reshape(-1, 2)
        out.append([k + 1, [np.round(xy[i:j], 7).tolist() for i, j in zip(parts[:-1], parts[1:])]])
    return out


def clsm_footprints():
    """[{clsm: record number, poly}] for CLSM polygons whose inside point lies in the district (EPSG:5186).

    CLSM (Shi et al. 2024, Zenodo 10.5281/zenodo.8174931) outlines come from very-high-resolution imagery and
    existing maps; they carry no height, use or name. The largest ring of a record is the outline."""
    cfg = B["clsm"]
    path = ROOT / cfg["shp"]
    district = district_polygon()
    raw = _cached("clsm_extract", path, lambda: _clsm_extract(path, district))
    shapely.prepare(district)
    out = []
    for rec, ring_list in raw:
        polys = []
        for ring in ring_list:
            if len(ring) < 4:
                continue
            ll = np.asarray(ring)
            e, n = _to_tm.transform(ll[:, 0], ll[:, 1])
            polys.append(_largest_polygon(Polygon(np.column_stack([e, n]))))
        polys = [g for g in polys if g is not None]
        if not polys:
            continue
        poly = max(polys, key=lambda g: g.area)
        if poly.area < cfg["min_area_m2"] or not district.contains(poly.representative_point()):
            continue
        out.append({"clsm": int(rec), "poly": poly})
    return out


def _survey_extract(cfg):
    code = B["district"]["sigungu_code"]
    z = zipfile.ZipFile(ROOT / cfg["zip"])
    rows = []
    with z.open(z.infolist()[0]) as raw:
        reader = csv.reader(io.TextIOWrapper(raw, encoding="cp949", newline=""), delimiter=";")
        head = next(reader)
        col = {h: i for i, h in enumerate(head)}
        name, floors, area = col["건물명"], col["층수"], col["건물면적"]
        gu, x, y = col["음영도"], col["x좌표"], col["y좌표"]      # the column labelled 음영도 holds the sigungu code
        for r in reader:
            if len(r) > y and r[gu].strip() == code:
                rows.append([r[name].strip(), _int(r[floors]), round(_num(r[area]), 1), _num(r[x]), _num(r[y])])
    return rows


def survey_points():
    """Seoul 2018 building inventory (OA-15944) rows of the district: name, floors, footprint area, position.

    One row per building (centroid). 'floors' 0 means not recorded. The height column of the source is
    3.5 m x floors on every row (not a measurement) and is not read."""
    cfg = B["survey2018"]
    raw = _cached("survey2018_extract", ROOT / cfg["zip"], lambda: _survey_extract(cfg))
    tr = Transformer.from_crs(cfg["epsg"], EPSG, always_xy=True)
    e, n = tr.transform([r[3] for r in raw], [r[4] for r in raw])
    district = district_polygon()
    shapely.prepare(district)
    inside = shapely.contains_xy(district, np.asarray(e), np.asarray(n))
    return [{"name": r[0], "floors": r[1], "area": r[2], "xy": (float(x), float(y))}
            for r, x, y, ok in zip(raw, e, n, inside) if ok and r[3] and r[4]]


_ELEV_ADDR = re.compile(r"\s(\S+?(?:로|길))\s+(?:지하\s*)?(\d+)(?:-(\d+))?")


def elevators():
    """Buildings with lifts in the district: [{name, road, road_no, xy}] from the lift register's coordinate list."""
    gu = B["district"]["name"]
    out = []
    with open(ROOT / B["elevators"]["file"], encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            addr = r["건물주소"]
            if f"서울특별시 {gu} " not in addr:
                continue
            m = _ELEV_ADDR.search(addr.split(gu, 1)[1])
            lon, lat = _num(r["경도"]), _num(r["위도"])
            if not m or not (lon and lat):
                continue
            out.append({"name": r["건물명"].strip(), "road": m.group(1), "road_no": (int(m.group(2)), int(m.group(3) or 0)),
                        "lonlat": (lon, lat)})
    e, n = _to_tm.transform([s["lonlat"][0] for s in out], [s["lonlat"][1] for s in out])
    for s, x, y in zip(out, e, n):
        s["xy"] = (float(x), float(y))
    return out
