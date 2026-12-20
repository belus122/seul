"""Download the heritage source data -> data/raw/heritage/.

Run: python -I scripts/fetch_heritage.py [--osm-only | --khs-only]

1. Korea Heritage Service (국가유산청) open API, no key needed:
     list   https://www.khs.go.kr/cha/SearchKindOpenapiList.do?ccbaCtcd=11      (every item registered in Seoul)
     detail https://www.khs.go.kr/cha/SearchKindOpenapiDt.do?ccbaKdcd=..&ccbaAsno=..&ccbaCtcd=11
   The list is kept as returned (khs_list_seoul.xml). Detail responses are stored unmodified, one entry per
   item, in khs_detail.zip. Cancelled (지정해제) and intangible (무형) items are not asked for in detail.
2. OpenStreetMap (Overpass): heritage site areas, the buildings, walls, gates and tombs inside them, and the
   city / fortress walls. Queries are in config/heritage.json ("osm_queries").

Existing files are never overwritten (delete one to fetch it again). Every file is hashed into
data/raw/MANIFEST.json, like the terrain sources.
"""
import functools
import json
import sys
from hashlib import sha1
import time
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg.config import ROOT  # noqa: E402
from stg.dem import sha256  # noqa: E402

RAW = ROOT / "data" / "raw" / "heritage"
MANIFEST = ROOT / "data" / "raw" / "MANIFEST.json"
HCFG = json.loads((ROOT / "config" / "heritage.json").read_text(encoding="utf-8"))
AGENT = {"User-Agent": "heritage-pipeline"}
KHS = "https://www.khs.go.kr/cha/"
SKIP_KINDS = {"국가무형유산", "시도무형유산"}


def get(url, data=None, tries=4):
    body = urllib.parse.urlencode(data).encode() if data else None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=AGENT), timeout=600) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(30 * (k + 1))


def record(manifest, path, source, url):
    rel = path.relative_to(ROOT).as_posix()
    digest = sha256(path)
    if manifest.get(rel, {}).get("sha256") != digest:
        manifest[rel] = {"source": source, "url": url, "bytes": path.stat().st_size, "sha256": digest,
                         "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def fetch_khs(manifest):
    lst = RAW / "khs_list_seoul.xml"
    url = KHS + "SearchKindOpenapiList.do?pageUnit=5000&pageIndex=1&ccbaCtcd=11"
    if not lst.exists():
        lst.write_bytes(get(url))
    record(manifest, lst, "khs_list", url)
    items = ET.fromstring(lst.read_bytes()).findall("item")
    wanted = [(i.findtext("ccbaKdcd"), i.findtext("ccbaAsno"), i.findtext("ccbaCtcd")) for i in items
              if i.findtext("ccbaCncl") != "Y" and i.findtext("ccmaName") not in SKIP_KINDS]
    out = RAW / "khs_detail.zip"
    if out.exists():
        print(f"exists, kept as is: {out.name}")
    else:
        def one(key):
            kd, asno, ct = key
            u = KHS + f"SearchKindOpenapiDt.do?ccbaKdcd={kd}&ccbaAsno={asno}&ccbaCtcd={ct}"
            return key, get(u)
        part = out.with_suffix(".zip.part")
        with ThreadPoolExecutor(6) as pool, zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
            for n, ((kd, asno, ct), raw) in enumerate(pool.map(one, wanted), 1):
                z.writestr(f"{kd}_{asno}_{ct}.xml", raw)
                if n % 200 == 0:
                    print(f"  detail {n}/{len(wanted)}")
        part.rename(out)
    record(manifest, out, "khs_detail", KHS + "SearchKindOpenapiDt.do")
    print(f"KHS: {len(items)} listed, {len(wanted)} detail records")


def fetch_osm(manifest):
    for name, q in HCFG["osm_queries"].items():
        dest = RAW / f"osm_{name}.json"
        if not dest.exists():
            print(f"overpass: {name}")
            dest.write_bytes(get(HCFG["overpass_url"], {"data": q["query"]}))
            time.sleep(5)
        record(manifest, dest, f"osm_{name}", HCFG["overpass_url"])
        print(f"  {dest.name}: {len(json.loads(dest.read_bytes())['elements'])} elements")


def feature_query_boxes():
    """One bounding box (south, west, north, east) per registry item with a point, padded by its site radius."""
    from stg.coords import tm_to_lonlat
    from shg.registry import build
    from shg.config import SITES
    fq = HCFG["features_query"]
    boxes = []
    for item in build():
        if not item["tm"]:
            continue
        r = SITES.get(item["id"], {}).get("radius_m", fq["default_radius_m"]) or fq["default_radius_m"]
        e, n = item["tm"]
        (w, s), (east, north) = [tm_to_lonlat(e + dx, n + dy) for dx, dy in ((-r, -r), (r, r))]
        boxes.append((round(s, 6), round(w, 6), round(north, 6), round(east, 6)))
    # drop boxes that lie entirely inside another one (palace buildings inside the palace box)
    boxes = sorted(set(boxes), key=lambda x: -(x[2] - x[0]) * (x[3] - x[1]))
    kept = []
    for x in boxes:
        if not any(o[0] <= x[0] and o[1] <= x[1] and o[2] >= x[2] and o[3] >= x[3] for o in kept):
            kept.append(x)
    return sorted(kept)


def fetch_features(manifest):
    """Buildings, walls, water, paths and green areas around every registry item (several Overpass requests)."""
    fq = HCFG["features_query"]
    dest = RAW / "osm_features.json"
    if dest.exists():
        print(f"exists, kept as is: {dest.name}")
    else:
        boxes = feature_query_boxes()
        cache = RAW / "osm_features_parts"          # one file per request, so a failed run resumes
        missing = []
        cache.mkdir(exist_ok=True)

        def ask(group):
            key = cache / (sha1("|".join(map(str, group)).encode()).hexdigest()[:16] + ".json")
            if key.exists():
                return json.loads(key.read_bytes())["elements"]
            body = "".join(f"{st}({s},{w},{n},{e});" for s, w, n, e in group for st in fq["statements"])
            raw = None
            for url in [HCFG["overpass_url"]] + HCFG.get("overpass_fallback", []):
                try:
                    raw = get(url, {"data": f"[out:json][timeout:900];({body});out geom;"}, tries=2)
                    doc = json.loads(raw)                  # servers under load answer 200 with an HTML error page
                    if "elements" not in doc or "remark" in doc and "error" in str(doc["remark"]).lower():
                        raise ValueError(doc.get("remark", "no elements"))
                    break
                except Exception:
                    raw = None
                    continue
            if raw is None:
                if len(group) == 1:                   # one box too heavy: ask for its four quarters
                    s_, w_, n_, e_ = group[0]
                    if (n_ - s_) < 0.004:
                        print(f"  box refused by every server, left out (recorded): {group[0]}")
                        missing.append(group[0])
                        return []
                    ms, mw = (s_ + n_) / 2, (w_ + e_) / 2
                    quads = [(s_, w_, ms, mw), (s_, mw, ms, e_), (ms, w_, n_, mw), (ms, mw, n_, e_)]
                    return sum((ask([q]) for q in quads), [])
                half = len(group) // 2                # too heavy for the server: ask in two halves
                return ask(group[:half]) + ask(group[half:])
            key.write_bytes(raw)
            time.sleep(6)
            return json.loads(raw)["elements"]

        elements, step = [], fq["boxes_per_request"]
        for k in range(0, len(boxes), step):
            print(f"overpass: features {k // step + 1}/{-(-len(boxes) // step)}")
            elements += ask(boxes[k:k + step])
        dest.write_text(json.dumps({"boxes": boxes, "missing_boxes": missing, "elements": elements}, ensure_ascii=False),
                        encoding="utf-8")
        for f in cache.glob("*.json"):
            f.unlink()
        cache.rmdir()
    record(manifest, dest, "osm_features", HCFG["overpass_url"])
    print(f"  {dest.name}: {len(json.loads(dest.read_bytes())['elements'])} elements")


print = functools.partial(print, flush=True)  # noqa: A001 - progress lines while redirected to a log


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    if "--osm-only" not in sys.argv:
        fetch_khs(manifest)
    if "--khs-only" not in sys.argv:
        fetch_osm(manifest)
        fetch_features(manifest)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
