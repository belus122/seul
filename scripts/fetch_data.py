"""Download the raw datasets listed in config/project.json -> data/raw/.

Run: python -I scripts/fetch_data.py
Existing files are never overwritten. Each file is hashed and recorded in
data/raw/MANIFEST.json (files already present but not yet listed are added too).

Download kinds:  get (default)   plain HTTP GET, size-checked when "bytes" is given
                 post            HTTP form POST (Seoul Open Data file download)
                 overpass        OpenStreetMap Overpass query (content changes as the map is edited)
                 cog_window      pixel-exact window of a remote Cloud Optimized GeoTIFF (range requests)
"""
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stg.config import CFG, ROOT  # noqa: E402
from stg.dem import sha256  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "MANIFEST.json"
AGENT = {"User-Agent": "terrain-pipeline"}


def http(url, data=None, referer=None):
    headers = dict(AGENT, **({"Referer": referer} if referer else {}))
    body = urllib.parse.urlencode(data).encode() if data else None
    return urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers), timeout=600)


def cog_window(item, dest):
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open(item["url"]) as ds:
            win = from_bounds(*item["bounds_lonlat"], ds.transform).round_offsets().round_lengths()
            data = ds.read(1, window=win)
            profile = dict(driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype=data.dtype.name,
                           crs=ds.crs, transform=ds.window_transform(win), compress="deflate", nodata=ds.nodata)
    with rasterio.open(dest, "w", **profile) as dst:
        dst.write(data, 1)


def fetch(item, dest):
    kind = item.get("kind", "get")
    if kind == "cog_window":
        return cog_window(item, dest)
    if kind == "overpass":
        resp = http(item["url"], {"data": item["query"]})
    elif kind == "post":
        resp = http(item["url"], item["form"], item.get("referer"))
    else:
        resp = http(item["url"])
    part = dest.with_suffix(dest.suffix + ".part")
    with resp, open(part, "wb") as f:
        while block := resp.read(1 << 20):
            f.write(block)
    if "bytes" in item and part.stat().st_size != item["bytes"]:
        part.unlink()
        raise IOError(f"size mismatch for {item['file']}")
    part.rename(dest)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    for item in CFG["downloads"]:
        dest = ROOT / item["file"]
        if dest.exists():
            print(f"exists, kept as is: {item['file']}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {item['url']}")
            fetch(item, dest)
        if item["file"] not in manifest or manifest[item["file"]].get("sha256") != sha256(dest):
            manifest[item["file"]] = {
                "source": item["source"], "url": item["url"], "kind": item.get("kind", "get"),
                "bytes": dest.stat().st_size, "sha256": sha256(dest),
                "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            print(f"  recorded, {dest.stat().st_size:,} bytes")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
