"""OpenStreetMap Overpass JSON ('out geom') -> shapely geometries in EPSG:5186 metres."""
import json
import re

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from stg.coords import lonlat_to_tm
from .khs import RAW

AREA_KEYS = ("building", "building:part", "landuse", "leisure", "amenity", "natural", "historic", "tourism", "area",
             "castle_type", "man_made", "place")
LINE_ONLY = {("barrier", "city_wall"), ("barrier", "wall"), ("barrier", "retaining_wall"), ("barrier", "fence"),
             ("historic", "citywalls"), ("man_made", "embankment"), ("highway", None), ("waterway", None)}


def _tm(points):
    lon = np.array([p["lon"] for p in points])
    lat = np.array([p["lat"] for p in points])
    e, n = lonlat_to_tm(lon, lat)
    return np.column_stack([e, n])


def _is_line(tags, closed):
    for k, v in LINE_ONLY:
        if k in tags and (v is None or tags[k] == v) and not any(a in tags for a in ("building", "building:part")):
            if k == "historic" or k == "barrier" or k == "man_made" or not closed or tags.get("area") != "yes":
                return True
    return not closed or not any(k in tags for k in AREA_KEYS)


class Feature:
    __slots__ = ("type", "id", "tags", "geom", "name")

    def __init__(self, typ, oid, tags, geom):
        self.type, self.id, self.tags, self.geom = typ, oid, tags, geom
        self.name = tags.get("name") or tags.get("name:ko") or ""

    @property
    def ref(self):
        return f"{self.type[0]}{self.id}"

    def __repr__(self):
        return f"<{self.ref} {self.name or '-'} {self.geom.geom_type}>"


def parse(elements):
    out = []
    for e in elements:
        tags = e.get("tags", {})
        if e["type"] == "node":
            if tags:
                out.append(Feature("node", e["id"], tags, shapely.Point(*_tm([e])[0])))
        elif e["type"] == "way" and len(e.get("geometry", [])) >= 2:
            xy = _tm(e["geometry"])
            closed = len(xy) >= 4 and np.allclose(xy[0], xy[-1])
            if _is_line(tags, closed):
                out.append(Feature("way", e["id"], tags, LineString(xy)))
            else:
                poly = Polygon(xy).buffer(0)
                if not poly.is_empty:
                    out.append(Feature("way", e["id"], tags, poly))
        elif e["type"] == "relation":
            outer, inner, lines = [], [], []
            for m in e.get("members", []):
                if m["type"] != "way" or len(m.get("geometry") or []) < 2:
                    continue
                ls = LineString(_tm(m["geometry"]))
                lines.append(ls)
                (inner if m.get("role") == "inner" else outer).append(ls)
            if tags.get("type") in ("multipolygon", "boundary") or "building" in tags or tags.get("historic"):
                o = unary_union(list(polygonize(unary_union(outer)))) if outer else None
                if o is not None and not o.is_empty:
                    if inner:
                        o = o.difference(unary_union(list(polygonize(unary_union(inner)))))
                    out.append(Feature("relation", e["id"], tags, o.buffer(0)))
                    continue
            if lines:
                out.append(Feature("relation", e["id"], tags, unary_union(lines)))
    return out


def load(name):
    """Features of data/raw/heritage/osm_<name>.json (deduplicated by type+id)."""
    elements = json.loads((RAW / f"osm_{name}.json").read_bytes())["elements"]
    seen, uniq = set(), []
    for e in elements:
        if (e["type"], e["id"]) not in seen:
            seen.add((e["type"], e["id"]))
            uniq.append(e)
    return parse(uniq)


def norm(name):
    """Comparable form of a heritage name: no '서울'/'구'/spaces/punctuation/brackets."""
    name = re.sub(r"\(.*?\)|<.*?>|\[.*?\]", "", name or "")
    name = re.sub(r"^서울\s*|^구\s+|\s+구\s+", "", name)
    return re.sub(r"[\s·,.\-_\"'()]", "", name)


def similarity(a, b):
    """Character-bigram overlap of two normalised names (0..1); containment counts as a full match."""
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    ga = {a[i:i + 2] for i in range(len(a) - 1)} or {a}
    gb = {b[i:i + 2] for i in range(len(b) - 1)} or {b}
    return len(ga & gb) / len(ga | gb)
