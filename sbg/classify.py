"""Building category, height and roof from the register (official) or, failing that, OSM tags, or an estimate.

Every derived value carries its source so real and estimated data stay apart:

    floors_source / height_source:  register | osm_tag | from_floors | from_height | neighbours | default
    usage_source:                   register | osm_tag | inferred
"""
import re

# storey heights (m) used ONLY to turn a floor count into a height when no height is recorded, and back
FLOOR_H = {"apartment": 2.9, "officetel": 3.1, "villa": 2.9, "house": 3.0, "office_tower": 4.1, "office": 3.7,
           "commercial": 3.6, "retail": 5.0, "hotel": 3.4, "school": 3.8, "hospital": 4.0, "religious": 4.5,
           "cultural": 5.0, "public": 3.9, "industrial": 5.0, "parking": 3.0, "gas_station": 5.5,
           "greenhouse": 3.0, "canopy": 5.0, "shed": 2.8}

CATEGORY_KO = {"apartment": "아파트", "officetel": "오피스텔", "villa": "다세대·연립·다가구", "house": "단독주택",
               "office_tower": "고층 업무시설", "office": "업무시설", "commercial": "근린생활시설", "retail": "판매시설",
               "hotel": "숙박시설", "school": "교육시설", "hospital": "의료시설", "religious": "종교시설",
               "cultural": "문화·집회·운동시설", "public": "공공·노유자시설", "industrial": "공장·창고", "parking": "주차·자동차시설",
               "gas_station": "주유소·위험물", "greenhouse": "비닐하우스·온실", "canopy": "캐노피·지붕 구조물", "shed": "소형 부속건물"}

# urban morphology group of each category (prompt section 04: A office, B apartments, C commercial, D low-rise, E special)
GROUP = {"office_tower": "A", "office": "A", "officetel": "A", "apartment": "B", "commercial": "C", "retail": "C",
         "hotel": "E", "villa": "D", "house": "D", "shed": "D", "school": "E", "hospital": "E", "religious": "E",
         "cultural": "E", "public": "E", "industrial": "E", "parking": "E", "gas_station": "E", "greenhouse": "E",
         "canopy": "E"}

_OSM = {"apartments": "apartment", "residential": "villa", "house": "house", "detached": "house", "dormitory": "villa",
        "commercial": "commercial", "retail": "commercial", "office": "office", "officetel": "officetel",
        "school": "school", "university": "school", "kindergarten": "school", "college": "school",
        "church": "religious", "cathedral": "religious", "temple": "religious", "chapel": "religious",
        "hospital": "hospital", "hotel": "hotel", "public": "public", "civic": "public", "government": "public",
        "industrial": "industrial", "warehouse": "industrial", "parking": "parking", "garage": "parking",
        "greenhouse": "greenhouse", "roof": "canopy", "carport": "canopy", "shed": "shed", "hut": "shed",
        "container": "shed", "service": "shed", "train_station": "public", "sports_centre": "cultural",
        "stadium": "cultural", "supermarket": "retail", "kiosk": "shed", "fire_station": "public"}


def _knowledge_industry():
    from .config import B
    return B.get("knowledge_industry")


def from_register(row):
    """Category from the register's main use, its free-text detail and the floor count."""
    use, detail, floors = row["usage"], row["usage_detail"], row["floors"]
    ki = _knowledge_industry()
    if ki and use == "공장" and (any(k in detail for k in ki["detail_contains"]) or floors >= ki["min_floors"]):
        # optional (config: knowledge_industry, 구로구): a 지식산업센터 / 아파트형공장 is registered as a factory but
        # is a multi-storey office building; the register usage text is kept, only the category changes
        return "office_tower" if floors >= 12 else "office"
    if use == "공동주택":
        if "아파트" in detail or floors >= 6:
            return "apartment"
        return "villa"
    if use == "단독주택":
        return "villa" if floors >= 3 or "다가구" in detail or "다중" in detail else "house"
    if use == "업무시설":
        if "오피스텔" in detail:
            return "officetel"
        return "office_tower" if floors >= 12 else "office"
    if "근린생활시설" in use:
        return "commercial"
    return {"판매시설": "retail", "숙박시설": "hotel", "교육연구시설": "school", "의료시설": "hospital",
            "종교시설": "religious", "문화및집회시설": "cultural", "운동시설": "cultural", "노유자시설": "public",
            "자동차관련시설": "parking", "위험물저장및처리시설": "gas_station", "창고시설": "industrial",
            "공장": "industrial", "위락시설": "commercial", "방송통신시설": "office", "운수시설": "public",
            "관광휴게시설": "cultural", "분뇨.쓰레기처리시설": "public", "자원순환관련시설": "public",
            "동물및식물관련시설": "greenhouse", "수련시설": "school", "공공업무시설": "public"}.get(use, "commercial")


def from_osm(tags, area):
    """(category, source). 'osm_tag' when a specific building=* / amenity value says what it is, else 'inferred'."""
    b = tags.get("building", tags.get("building:part", "yes"))
    if b in _OSM:
        return _OSM[b], "osm_tag"
    amenity = tags.get("amenity", "")
    if amenity in ("school", "university", "kindergarten", "college"):
        return "school", "osm_tag"
    if amenity in ("hospital", "clinic"):
        return "hospital", "osm_tag"
    if amenity == "place_of_worship":
        return "religious", "osm_tag"
    if amenity in ("townhall", "police", "fire_station", "community_centre", "library", "post_office"):
        return "public", "osm_tag"
    if amenity == "fuel":
        return "gas_station", "osm_tag"
    if tags.get("tourism") == "hotel":
        return "hotel", "osm_tag"
    if tags.get("shop") or tags.get("office"):
        return "commercial", "osm_tag"
    return ("shed" if area < 40 else "villa" if area < 260 else "commercial"), "inferred"


def _f(text):
    m = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", text or "")
    return float(m.group(1)) if m else 0.0


def osm_levels(tags):
    v = _f(tags.get("building:levels"))
    return int(round(v)) if 0 < v < 130 else 0


def osm_height(tags):
    v = _f(tags.get("height"))
    return v if 2.0 <= v < 600 else 0.0


def roof_from_register(row):
    """(roof_type, colour family) from the register's roof code and free text: pitched tile roofs are recorded."""
    text = row["roof"] + " " + row["roof_detail"]
    if "기와" in text:
        return "pitched_tile"
    if "슬레이트" in text or "슬래이트" in text:
        return "pitched_slate"
    if "경사" in text or "박공" in text or "모임" in text:
        return "pitched"
    if "아스팔트슁글" in text or "슁글" in text or "싱글" in text:
        return "pitched_shingle"
    if "판넬" in text or "패널" in text or "샌드위치" in text or "강판" in text or "칼라" in text:
        return "metal_deck"
    if "돔" in text:
        return "dome"
    return "flat"


def era(year):
    if not year:
        return "unknown"
    return "pre1990" if year < 1990 else "1990s" if year < 2005 else "2005plus"


def storey_height(category):
    return FLOOR_H.get(category, 3.3)


def height_from(category, floors):
    """Height estimate from a floor count: storeys plus a taller ground floor for non-residential and a parapet."""
    h = storey_height(category)
    extra = 1.2 if category in ("office_tower", "office", "commercial", "retail", "hotel") else 0.0
    return round(floors * h + extra + 0.9, 1)


def plausible(height, floors):
    """Is a recorded height compatible with the floor count? (rejects 0, typing slips such as 320 for 32.0)"""
    if height <= 2.0 or floors <= 0:
        return height > 2.0 and floors <= 0
    return 2.3 * floors <= height <= 7.0 * floors + 12.0
