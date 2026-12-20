"""Download the raw building datasets listed in config/buildings.json -> data/raw/buildings/.

Run: python -I scripts/fetch_buildings.py [--district seocho] [--only source_id]
Existing files are never overwritten. Each file is hashed and recorded in data/raw/MANIFEST.json, like the
terrain downloads (scripts/fetch_data.py). Form values are sent as UTF-8.

Kinds: overpass (query), get, post (form), zip_member (one member of a large remote zip, read with HTTP Range so
the archive itself is not downloaded), datago_file (공공데이터포털 file data: page -> file id -> file).
"""
import argparse
import http.cookiejar
import json
import struct
import sys
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sbg.config import B as CONFIG, add_district_argument  # noqa: E402
from stg.config import ROOT  # noqa: E402
from stg.dem import sha256  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "MANIFEST.json"
AGENT = {"User-Agent": "terrain-pipeline"}


def _range(url, start, length):
    req = urllib.request.Request(url, headers=dict(AGENT, Range=f"bytes={start}-{start + length - 1}"))
    resp = urllib.request.urlopen(req, timeout=1800)
    if resp.status != 206:
        raise IOError(f"server ignored the Range request (HTTP {resp.status}): {url}")
    return resp


def _zip_member(item, part):
    """Write one member of a remote zip (zip64 aware) to 'part' without downloading the archive."""
    url = item["url"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT, method="HEAD"), timeout=300) as head:
        size = int(head.headers["Content-Length"])
    tail = _range(url, size - 65536, 65536).read()
    i = tail.rfind(b"PK\x05\x06")
    _, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    j = tail.rfind(b"PK\x06\x07")
    if j >= 0:                                           # zip64 end-of-central-directory locator
        rec = _range(url, struct.unpack("<Q", tail[j + 8:j + 16])[0], 56).read()
        _, cd_size, cd_off = struct.unpack("<QQQ", rec[32:56])
    cd, pos = _range(url, cd_off, cd_size).read(), 0
    while pos < len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
        flag, method = struct.unpack("<HH", cd[pos + 8:pos + 12])
        csize, usize, nl, el, cl = struct.unpack("<IIHHH", cd[pos + 20:pos + 34])
        offset = struct.unpack("<I", cd[pos + 42:pos + 46])[0]
        name = cd[pos + 46:pos + 46 + nl].decode("utf-8" if flag & 0x800 else "cp437", "replace")
        extra, q = cd[pos + 46 + nl:pos + 46 + nl + el], 0
        while q + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            body, k = extra[q + 4:q + 4 + hl], 0
            if hid == 1:                                  # zip64 sizes and offset
                if usize == 0xFFFFFFFF:
                    usize, k = struct.unpack("<Q", body[k:k + 8])[0], k + 8
                if csize == 0xFFFFFFFF:
                    csize, k = struct.unpack("<Q", body[k:k + 8])[0], k + 8
                if offset == 0xFFFFFFFF:
                    offset = struct.unpack("<Q", body[k:k + 8])[0]
            q += 4 + hl
        if name == item["member"]:
            local = _range(url, offset, 30).read()
            nl2, el2 = struct.unpack("<HH", local[26:30])
            inflate = zlib.decompressobj(-15) if method == 8 else None
            with open(part, "wb") as f:
                if csize:
                    resp = _range(url, offset + 30 + nl2 + el2, csize)
                    while block := resp.read(1 << 20):
                        f.write(inflate.decompress(block) if inflate else block)
                if inflate:
                    f.write(inflate.flush())
            if part.stat().st_size != usize:
                raise IOError(f"{item['member']}: {part.stat().st_size} bytes written, {usize} expected")
            return
        pos += 46 + nl + el + cl
    raise IOError(f"{item['member']} not found in {url}")


def _datago_file(item, part):
    """공공데이터포털 file data: load the dataset page (session cookie), ask for the file id, download the file."""
    pk = item["public_data_pk"]
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    headers = dict(AGENT, Referer=f"https://www.data.go.kr/data/{pk}/fileData.do", **{"X-Requested-With": "XMLHttpRequest"})
    opener.open(urllib.request.Request(headers["Referer"], headers=headers), timeout=120).read()
    body = urllib.parse.urlencode({"publicDataDetailPk": item["public_data_detail_pk"], "publicDataPk": pk, "atchFileId": "",
                                   "fileDetailSn": "1", "publicDataTyCode": "PR0051",
                                   "url": "/tcs/dss/selectFileDataDownload.do"}).encode()
    reply = json.loads(opener.open(urllib.request.Request("https://www.data.go.kr/tcs/dss/selectFileDataDownload.do",
                                                          data=body, headers=headers), timeout=120).read().decode())
    reply = json.loads(reply) if isinstance(reply, str) else reply
    query = urllib.parse.urlencode({"atchFileId": reply["atchFileId"], "fileDetailSn": reply["fileDetailSn"],
                                    "dataNm": reply["dataSetFileDetailInfo"]["dataNm"]})
    with opener.open(urllib.request.Request("https://www.data.go.kr/cmm/cmm/fileDownload.do?" + query, headers=headers),
                     timeout=1800) as resp, open(part, "wb") as f:
        while block := resp.read(1 << 20):
            f.write(block)


def fetch(item, dest):
    headers = dict(AGENT, **({"Referer": item["referer"]} if item.get("referer") else {}))
    part = dest.with_suffix(dest.suffix + ".part")
    if item["kind"] in ("zip_member", "datago_file"):
        (_zip_member if item["kind"] == "zip_member" else _datago_file)(item, part)
        if part.stat().st_size < item.get("min_bytes", 5000):
            raise IOError(f"{item['source']}: response is only {part.stat().st_size} bytes -> {part}")
        part.rename(dest)
        return
    if item["kind"] == "overpass":
        body = urllib.parse.urlencode({"data": item["query"]}).encode()
    elif item["kind"] == "get":
        body = None
    else:
        body = urllib.parse.urlencode(item["form"], encoding="utf-8").encode()
    with urllib.request.urlopen(urllib.request.Request(item["url"], data=body, headers=headers), timeout=1800) as resp, \
            open(part, "wb") as f:
        while block := resp.read(1 << 20):
            f.write(block)
    if part.stat().st_size < 5000:
        raise IOError(f"{item['source']}: response is only {part.stat().st_size} bytes (empty result?) -> {part}")
    part.rename(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    add_district_argument(ap)
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    for item in CONFIG["downloads"]:
        if args.only and item["source"] != args.only:
            continue
        dest = ROOT / item["file"]
        if dest.exists():
            print(f"exists, kept as is: {item['file']}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {item['source']} <- {item.get('url', item['kind'])}", flush=True)
            fetch(item, dest)
        if item["file"] not in manifest or manifest[item["file"]].get("sha256") != sha256(dest):
            manifest[item["file"]] = {
                "source": item["source"], "url": item.get("url", ""), "kind": item["kind"], "title": item["title"],
                "license": item["license"], "bytes": dest.stat().st_size, "sha256": sha256(dest),
                "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            print(f"  recorded, {dest.stat().st_size:,} bytes", flush=True)
            MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
