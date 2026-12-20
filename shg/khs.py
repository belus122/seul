"""Korea Heritage Service (국가유산청) open-API records -> plain dicts. Reads the raw files only, never rewrites them.

Facts that the pipeline takes from the official description text (roof form, bay counts, storeys, tomb stone
elements) are extracted here with simple patterns; every extracted value keeps the sentence it came from.
"""
import functools
import re
import zipfile
import xml.etree.ElementTree as ET

from stg.config import ROOT

RAW = ROOT / "data" / "raw" / "heritage"
DETAIL_URL = "https://www.khs.go.kr/cha/SearchKindOpenapiDt.do?ccbaKdcd={kd}&ccbaAsno={asno}&ccbaCtcd={ct}"
FIELDS = ["ccmaName", "ccbaMnm1", "ccbaMnm2", "gcodeName", "bcodeName", "mcodeName", "scodeName", "ccbaQuan",
          "ccbaAsdt", "ccsiName", "ccbaLcad", "ccceName", "ccbaPoss", "ccbaAdmin", "imageUrl"]


def official_id(kd, asno):
    """'13', '0001170000000' -> 'KHS-13-117' (sub-number appended when it is not 0)."""
    main, sub = int(asno[:6]), int(asno[6:])
    return f"KHS-{kd}-{main}" + (f"-{sub}" if sub else "")


@functools.cache
def load():
    """All non-cancelled items with a detail record: {official id: record}."""
    lst = ET.fromstring((RAW / "khs_list_seoul.xml").read_bytes())
    listed = {}
    for i in lst.findall("item"):
        key = (i.findtext("ccbaKdcd"), i.findtext("ccbaAsno"), i.findtext("ccbaCtcd"))
        listed[key] = {"lon": i.findtext("longitude"), "lat": i.findtext("latitude"), "cancelled": i.findtext("ccbaCncl") == "Y"}
    out = {}
    with zipfile.ZipFile(RAW / "khs_detail.zip") as z:
        for name in z.namelist():
            kd, asno, ct = name[:-4].split("_")
            root = ET.fromstring(z.read(name))
            item = root.find("item")
            rec = {f: re.sub(r"\s+", " ", (item.findtext(f) or "")).strip() for f in FIELDS}
            rec["content"] = re.sub(r"\s+", " ", item.findtext("content") or "").strip()
            lon, lat = root.findtext("longitude") or listed.get((kd, asno, ct), {}).get("lon"), root.findtext("latitude")
            lat = lat or listed.get((kd, asno, ct), {}).get("lat")
            try:
                lon, lat = float(lon), float(lat)
                rec["lonlat"] = (lon, lat) if lon > 120 and lat > 30 else None
            except (TypeError, ValueError):
                rec["lonlat"] = None
            rec.update(kd=kd, asno=asno, ct=ct, id=official_id(kd, asno),
                       url=DETAIL_URL.format(kd=kd, asno=asno, ct=ct))
            out[rec["id"]] = rec
    return out


# ---------------------------------------------------------------- facts from the description text

_SENT = re.compile(r"(?<=다\.)\s+")
_ROOF = [("paljak", r"팔작"), ("ujingak", r"우진각"), ("matbae", r"맞배"), ("hexagonal", r"육모|6모"),
         ("octagonal", r"팔모|8각|팔각"), ("pyramid", r"사모|모임지붕")]
_BAYS = re.compile(r"(?:앞면|정면)\s*(\d+)\s*칸\D{0,14}?(?:옆면|측면)\s*(\d+)\s*칸")
_STOREY = re.compile(r"(\d)\s*층|([이삼])층|중층")


def sentences(text):
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def building_facts(text):
    """Roof form, bays and storeys stated in an official description, each with its source sentence."""
    facts = {}
    for s in sentences(text):
        if "roof" not in facts:
            for form, pat in _ROOF:
                if re.search(pat, s) and "지붕" in s or re.search(pat + r"\S*\s*(?:지붕|건물)", s):
                    facts["roof"] = {"value": form, "source": s[:200]}
                    break
        if "bays" not in facts and (m := _BAYS.search(s)):
            facts["bays"] = {"value": [int(m.group(1)), int(m.group(2))], "source": s[:200]}
        if "storeys" not in facts and (m := _STOREY.search(s)) and ("건물" in s or "누각" in s or "문루" in s):
            n = 2 if m.group(0) == "중층" else int(m.group(1)) if m.group(1) else {"이": 2, "삼": 3}[m.group(2)]
            if 1 <= n <= 3:
                facts["storeys"] = {"value": n, "source": s[:200]}
    return facts


TOMB_TERMS = {"byeongpung": "병풍석", "nangan": "난간석", "seokyang": r"석양|양석", "seokho": r"석호|호석",
              "munin": r"문석인|문인석|문석", "muin": r"무석인|무인석|무석", "seokma": r"석마|마석",
              "jangmyeong": "장명등", "mangju": "망주석", "honyu": r"혼유석|상석", "jeongjagak": "정자각",
              "bigak": "비각", "hongsal": "홍살문"}
_NEG = re.compile(r"않|생략|없|대신")


def tomb_facts(text):
    """{term: True/False} for the tomb elements an official description mentions. A sentence with a negation
    ('세우지 않고', '생략하고') marks the terms it names as absent. Terms never mentioned are left out."""
    out = {}
    for s in sentences(text):
        for key, pat in TOMB_TERMS.items():
            if re.search(pat, s):
                absent = bool(_NEG.search(s)) and re.search(r"(?:" + pat + r")\S{0,8}(?:을|를|과|와|,|·)?\s*(?:세우지|두지|생략|대신|없)", s)
                if key not in out or absent:
                    out[key] = {"present": not absent, "source": s[:200]}
    return out
