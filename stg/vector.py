"""Vector layers from OpenStreetMap (Overpass JSON, `out geom`) as Shapely geometry in EPSG:5186.

OSM is community-mapped, not an official survey. It is used for two things only:
the Seoul city boundary (extent of the official contour data) and water outlines.
"""
import json

import numpy as np
import shapely
from pyproj import Transformer
from rasterio import features
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from .config import CFG, EPSG, ROOT

_to_tm = Transformer.from_crs(4326, EPSG, always_xy=True)


def _line(geometry):
    lon = [p["lon"] for p in geometry]
    lat = [p["lat"] for p in geometry]
    e, n = _to_tm.transform(lon, lat)
    return np.column_stack([e, n])


def _rings_to_area(members):
    """Multipolygon relation -> area: stitch outer ways into rings, subtract inner rings."""
    def area(role):
        lines = [LineString(_line(m["geometry"])) for m in members
                 if m["type"] == "way" and m.get("role", "") == role and len(m.get("geometry", [])) > 1]
        return unary_union(list(polygonize(unary_union(lines)))) if lines else Polygon()
    return area("outer").difference(area("inner"))


def seoul_boundary():
    data = json.loads((ROOT / CFG["vector_sources"]["boundary"]["file"]).read_text(encoding="utf-8"))
    rel = next(e for e in data["elements"] if e["type"] == "relation")
    if rel["tags"].get("name") != CFG["vector_sources"]["boundary"]["expect_name"]:
        raise ValueError("boundary file is not the expected relation")
    return _rings_to_area(rel["members"])


def districts():
    """[(polygon, name, english name)] of the 25 districts (gu) of Seoul."""
    data = json.loads((ROOT / CFG["vector_sources"]["districts"]["file"]).read_text(encoding="utf-8"))
    out = [(_rings_to_area(el["members"]), el["tags"].get("name", ""), el["tags"].get("name:en", ""))
           for el in data["elements"] if el["type"] == "relation"]
    if len(out) != CFG["vector_sources"]["districts"]["expect_count"]:
        raise ValueError(f"expected {CFG['vector_sources']['districts']['expect_count']} districts, got {len(out)}")
    return out


def water_polygons(min_area_m2):
    """[(polygon, name, osm_id)] of mapped water areas at least min_area_m2 large."""
    data = json.loads((ROOT / CFG["vector_sources"]["water"]["file"]).read_text(encoding="utf-8"))
    out = []
    for el in data["elements"]:
        if el["type"] == "way" and len(el.get("geometry", [])) >= 4:
            xy = _line(el["geometry"])
            if not np.allclose(xy[0], xy[-1]):
                continue
            geom = Polygon(xy)
        elif el["type"] == "relation":
            geom = _rings_to_area(el["members"])
        else:
            continue
        geom = shapely.make_valid(geom)
        if geom.is_empty or geom.area < min_area_m2:
            continue
        tags = el.get("tags", {})
        out.append((geom, tags.get("name", ""), f"{el['type']}/{el['id']}"))
    return out


def rasterize(geoms, transform, shape, all_touched=False):
    """uint8 mask (1 inside) of geometries on a raster grid."""
    geoms = [g for g in geoms if not g.is_empty]
    if not geoms:
        return np.zeros(shape, np.uint8)
    return features.rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform,
                              fill=0, all_touched=all_touched, dtype="uint8")
