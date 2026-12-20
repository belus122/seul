"""Heritage registry: every immovable heritage item registered in Seoul, one record each.

Source of identity, name, kind, period and location: the official Korea Heritage Service records (shg.khs).
The model-related fields (geometry match, model files, status) are filled by the site builder and written back
to output/heritage/registry.json. Record fields:

    id                official number, 'KHS-<kind code>-<number>[-<sub>]'
    name, name_hanja  official names
    designation       official kind (국보, 보물, 사적, ...)
    category          A..G, N (config 'registry.categories'); categories lists primary first, then secondary
    class             official classification (gcode / bcode / mcode / scode)
    period            normalised period id + the official era text ('era_text')
    year              first 4-digit (or 3-digit) year found in the official era text, else null
    lonlat, tm, world official point in WGS84, EPSG:5186 and the world frame (null when the record has none)
    district          자치구
    area_text         official quantity ('ccbaQuan'): site area, number of buildings, ...
    source            official detail URL
    relocated_from    for objects whose official name starts with a place outside Seoul (e.g. '개성 …탑' standing in a
                      museum garden): that place name. They stand in Seoul now, but were made elsewhere.
"""
import re

from stg.coords import lonlat_to_tm, tm_to_world
from .config import H
from . import khs

R = H["registry"]


def included(rec):
    inc = R["include"]
    g, m = rec["gcodeName"], rec["mcodeName"]
    if g in inc["gcode"]:
        return True
    if g == "등록문화유산":
        return m not in inc["registered_exclude_mcode"]
    if g == "유물" and m in inc["artefact_in_situ_mcode"]:
        holder = rec["ccbaPoss"] + rec["ccbaAdmin"] + rec["ccbaLcad"]
        return not any(w in holder for w in inc["artefact_exclude_holders"])
    return False


_YEAR = re.compile(r"(?<!\d)(\d{3,4})(?:년|\))")


def period(era, name):
    """Normalised period from the official era text. Explicit year wins over words."""
    text = era or ""
    m = _YEAR.search(text)
    year = int(m.group(1)) if m else None
    if year:
        for p in R["periods"]:
            if year < p["until"]:
                return p["id"], year
    for p in R["periods"]:
        if any(w in text for w in p["words"]):
            return p["id"], None
    for p in R["periods"]:          # no era text at all: words in the name (e.g. '백제', '선사')
        if p["id"] in ("prehistoric", "three_kingdoms") and any(w in name for w in p["words"]):
            return p["id"], None
    return "unknown", None


def categories(rec, per):
    g, b, m, name = rec["gcodeName"], rec["bcodeName"], rec["mcodeName"], rec["ccbaMnm1"]
    cats = []
    ancient = per in ("prehistoric", "three_kingdoms") or re.search(r"토성|선사|고분|보루", name)
    modern = g == "등록문화유산" or m.startswith("근대") or per in ("korean_empire", "colonial", "modern")
    if g == "자연유산":
        cats.append("N")
    elif ancient and (b in ("무덤", "정치국방", "주거생활", "유물산포지유적산포지") or "토성" in name):
        cats.append("D")
    if b == "무덤":
        cats.append("B")
    if m == "성" or "보루" in name:
        cats.append("C")
    if m == "궁궐·관아":
        cats.append("A")
    if b == "종교신앙" or m in ("제사유적", "교육기관") and re.search(r"문묘|성균관|향교", name):
        cats.append("E")
    if modern:
        cats.append("F")
    if not cats:
        cats.append("G")
    seen = []
    for c in cats:
        if c not in seen:
            seen.append(c)
    return seen


# Place names outside Seoul that start the official name of objects standing in Seoul today (checked against the
# first words of every registry name; '전주 이씨 …묘역' is a clan name, not a place, and is not listed).
OUTSIDE_SEOUL = {"개성", "원주", "충주", "김천", "여주", "양평", "창원", "괴산", "문경", "남양주", "경주"}


def relocated(rec):
    first = rec["ccbaMnm1"].replace("전 ", "", 1).split(" ")[0]
    return first if first in OUTSIDE_SEOUL else None


def build():
    """Registry records (list), sorted by category then id."""
    out = []
    for rec in khs.load().values():
        if not included(rec):
            continue
        per, year = period(rec["ccceName"], rec["ccbaMnm1"])
        cats = categories(rec, per)
        item = {
            "id": rec["id"], "name": rec["ccbaMnm1"], "name_hanja": rec["ccbaMnm2"], "designation": rec["ccmaName"],
            "category": cats[0], "categories": cats,
            "class": [rec["gcodeName"], rec["bcodeName"], rec["mcodeName"], rec["scodeName"]],
            "period": per, "era_text": rec["ccceName"], "year": year,
            "district": rec["ccsiName"], "address": rec["ccbaLcad"], "area_text": rec["ccbaQuan"],
            "designated": rec["ccbaAsdt"], "admin": rec["ccbaAdmin"], "source": rec["url"],
            "lonlat": None, "tm": None, "world": None, "relocated_from": relocated(rec),
        }
        if rec["lonlat"]:
            lon, lat = rec["lonlat"]
            try:
                e, n = lonlat_to_tm(lon, lat)
            except ValueError:
                e = None
            if e is not None:
                x, _, z = tm_to_world(e, n, 0.0)
                item.update(lonlat=[round(lon, 7), round(lat, 7)], tm=[round(float(e), 2), round(float(n), 2)],
                            world=[round(float(x), 2), round(float(z), 2)])
        out.append(item)
    order = list(R["categories"])
    out.sort(key=lambda i: (order.index(i["category"]), i["id"]))
    return out


def facts(item_id):
    """Building / tomb facts stated in the official description of one item (see shg.khs)."""
    recs = khs.load()
    rec = recs.get(item_id)
    if not rec:
        return {}
    return {"building": khs.building_facts(rec["content"]), "tomb": khs.tomb_facts(rec["content"]),
            "area_text": rec["ccbaQuan"]}
