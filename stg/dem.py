"""DEM Processor.

Reads raw DEM files of any GDAL-readable format, samples them onto the project
master grid (EPSG:5186, vertex-registered) and merges them by source priority.

Rules enforced here:
  * Raw files are opened read-only and never rewritten.
  * Missing data stays missing (NaN). Nothing is filled with invented heights.
  * Heights are never rescaled or "corrected". The only change is resampling,
    done as plain point bilinear interpolation between the four surrounding
    source samples (GDAL's warper is not used: when the target is coarser than
    the source it widens its kernel and smooths heights by an amount that is
    hard to audit - measured here at up to 1.5-3.4 m on Seoul terrain).
  * Work is done in row blocks so a 5 m national DEM does not need to fit in RAM.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from scipy.ndimage import map_coordinates

from .config import CFG, EPSG, ROOT, SPACING

# Heights outside this range cannot be real terrain in the Seoul area
# (highest point Bukhansan ~836 m). They are treated as missing and counted.
PLAUSIBLE_MIN, PLAUSIBLE_MAX = -50.0, 1500.0

_VRT_TYPES = {"float32": "Float32", "uint8": "Byte", "int16": "Int16", "uint16": "UInt16", "float64": "Float64"}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def inspect(path):
    """Format / CRS / resolution / nodata report for one raw file."""
    with rasterio.open(path) as src:
        return {
            "file": Path(path).resolve().relative_to(ROOT).as_posix(),
            "driver": src.driver,
            "crs": src.crs.to_string() if src.crs else None,
            "is_geographic": bool(src.crs.is_geographic) if src.crs else None,
            "width": src.width, "height": src.height, "bands": src.count,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "pixel_size": [abs(src.transform.a), abs(src.transform.e)],
            "bounds": list(src.bounds),
            "bytes": Path(path).stat().st_size,
        }


def master_grid(extent, spacing=SPACING):
    """Vertex-registered grid: pixel centres sit exactly on mesh vertices.

    Returns (transform, width, height). Sample [0, 0] is the NW corner vertex
    (e_min, n_max); tile edges fall on samples, so neighbours share them.
    """
    cols = (extent["e_max"] - extent["e_min"]) / spacing
    rows = (extent["n_max"] - extent["n_min"]) / spacing
    if abs(cols - round(cols)) > 1e-9 or abs(rows - round(rows)) > 1e-9:
        raise ValueError("extent is not a whole number of grid cells")
    transform = from_origin(extent["e_min"] - spacing / 2, extent["n_max"] + spacing / 2, spacing, spacing)
    return transform, int(round(cols)) + 1, int(round(rows)) + 1


def find_sources(extent):
    """Raw files that exist and overlap the extent, best priority first."""
    found = []
    for src_cfg in sorted(CFG["dem_sources"], key=lambda s: s["priority"]):
        if src_cfg.get("role") == "validation":  # kept out of the build, see validate.py
            continue
        for path in sorted((ROOT / src_cfg["dir"]).glob(src_cfg["pattern"])):
            with rasterio.open(path) as ds:
                crs = ds.crs or (CRS.from_epsg(src_cfg["assume_epsg_if_missing"])
                                 if "assume_epsg_if_missing" in src_cfg else None)
                if crs is None:
                    raise ValueError(f"{path.name}: no CRS in file and none configured")
                w, s, e, n = transform_bounds(crs, CRS.from_epsg(EPSG), *ds.bounds, densify_pts=21)
            if e < extent["e_min"] or w > extent["e_max"] or n < extent["n_min"] or s > extent["n_max"]:
                continue
            found.append((src_cfg, path, crs))
    return found


def mosaic_vrt(paths, crs, out_path):
    """Virtual mosaic of same-grid raw tiles, so interpolation works across
    tile seams instead of stopping at each file's edge. Returns out_path, or
    None when the files do not share one pixel grid (they are then read singly).
    """
    infos = []
    for p in paths:
        with rasterio.open(p) as ds:
            infos.append((p, ds.transform, ds.width, ds.height, ds.dtypes[0], ds.nodata))
    rx, ry = infos[0][1].a, -infos[0][1].e
    x0 = min(t.c for _, t, *_ in infos)
    y0 = max(t.f for _, t, *_ in infos)
    rects = []
    for p, t, w, h, dtype, _ in infos:
        xoff, yoff = (t.c - x0) / rx, (y0 - t.f) / ry
        same_grid = (abs(t.a - rx) < 1e-12 and abs(-t.e - ry) < 1e-12 and dtype == infos[0][4]
                     and abs(xoff - round(xoff)) < 1e-6 and abs(yoff - round(yoff)) < 1e-6)
        if not same_grid:
            return None
        rects.append((p, int(round(xoff)), int(round(yoff)), w, h))
    width = max(x + w for _, x, _, w, _ in rects)
    height = max(y + h for _, _, y, _, h in rects)
    nodata = infos[0][5]
    lines = [f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">',
             f"  <SRS>{crs.to_wkt()}</SRS>",
             f"  <GeoTransform>{x0!r}, {rx!r}, 0.0, {y0!r}, 0.0, {-ry!r}</GeoTransform>",
             f'  <VRTRasterBand dataType="{_VRT_TYPES[infos[0][4]]}" band="1">']
    if nodata is not None:
        lines.append(f"    <NoDataValue>{nodata!r}</NoDataValue>")
    for p, x, y, w, h in rects:
        lines += ["    <SimpleSource>",
                  f'      <SourceFilename relativeToVRT="0">{Path(p).resolve().as_posix()}</SourceFilename>',
                  "      <SourceBand>1</SourceBand>",
                  f'      <SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>',
                  f'      <DstRect xOff="{x}" yOff="{y}" xSize="{w}" ySize="{h}"/>',
                  "    </SimpleSource>"]
    lines += ["  </VRTRasterBand>", "</VRTDataset>"]
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _group(sources, out_dir):
    """[(cfg, path, crs)] -> [(cfg, path_to_open, crs)], mosaicking each source's tiles."""
    groups = {}
    for cfg, path, crs in sources:
        groups.setdefault(cfg["id"], (cfg, [], crs))[1].append(path)
    opened = []
    for cfg, paths, crs in groups.values():
        vrt = mosaic_vrt(paths, crs, Path(out_dir) / f"mosaic_{cfg['id']}.vrt") if len(paths) > 1 else None
        opened += [(cfg, vrt, crs)] if vrt else [(cfg, p, crs) for p in paths]
    return opened


def sample(ds, crs, easting, northing, order=1):
    """Sample an open raster at EPSG:5186 points. order 1 = bilinear, 0 = nearest.

    Only the source window covering the points is read. Points outside the
    raster, or whose interpolation touches nodata, come back as NaN.
    """
    t = ds.transform
    if t.b != 0 or t.d != 0:
        raise ValueError("rotated rasters are not supported")
    x, y = Transformer.from_crs(EPSG, crs, always_xy=True).transform(easting, northing)
    px = (x - t.c) / t.a - 0.5  # fractional column index of pixel centres
    py = (y - t.f) / t.e - 0.5
    c0, c1 = max(int(np.floor(px.min())) - 1, 0), min(int(np.ceil(px.max())) + 2, ds.width)
    r0, r1 = max(int(np.floor(py.min())) - 1, 0), min(int(np.ceil(py.max())) + 2, ds.height)
    out = np.full(px.shape, np.nan, np.float32)
    if c0 >= c1 or r0 >= r1:
        return out
    data = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
    if ds.nodata is not None:
        data[data == ds.nodata] = np.nan
    return map_coordinates(data, [py - r0, px - c0], order=order, mode="constant", cval=np.nan,
                           output=np.float32, prefilter=False)


def _block_coords(extent, spacing, width, row, rows):
    e = extent["e_min"] + np.arange(width) * spacing
    n = extent["n_max"] - (row + np.arange(rows)) * spacing
    return np.meshgrid(e, n)


def build_master(extent, out_dir, spacing=SPACING, block_rows=256):
    """Sample + merge all sources into master_dem.tif (float32, NaN = missing)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_sources = find_sources(extent)
    if not raw_sources:
        raise FileNotFoundError("no raw DEM overlaps the requested extent (see config dem_sources)")
    sources = _group(raw_sources, out_dir)
    transform, width, height = master_grid(extent, spacing)
    dst_crs = CRS.from_epsg(EPSG)
    source_ids = {cfg["id"]: i + 1 for i, cfg in enumerate(sorted(CFG["dem_sources"], key=lambda s: s["priority"]))}

    profile = dict(driver="GTiff", width=width, height=height, count=1, crs=dst_crs, transform=transform,
                   tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    stats = {"samples": width * height, "missing": 0, "implausible_rejected": 0,
             "min": float("inf"), "max": float("-inf"), "per_source": {}}

    opened = [(cfg, rasterio.open(path), crs) for cfg, path, crs in sources]
    try:
        with rasterio.open(out_dir / "master_dem.tif", "w", dtype="float32", nodata=np.nan, predictor=3,
                           **profile) as dst, \
             rasterio.open(out_dir / "master_source.tif", "w", dtype="uint8", nodata=0, **profile) as dst_id:
            for row in range(0, height, block_rows):
                rows = min(block_rows, height - row)
                ee, nn = _block_coords(extent, spacing, width, row, rows)
                out = np.full((rows, width), np.nan, np.float32)
                ids = np.zeros(out.shape, np.uint8)
                for cfg, ds, crs in opened:
                    data = sample(ds, crs, ee, nn)
                    bad = np.isfinite(data) & ((data < PLAUSIBLE_MIN) | (data > PLAUSIBLE_MAX))
                    stats["implausible_rejected"] += int(bad.sum())
                    data[bad] = np.nan
                    take = np.isnan(out) & np.isfinite(data)
                    out[take] = data[take]
                    ids[take] = source_ids[cfg["id"]]
                    stats["per_source"][cfg["id"]] = stats["per_source"].get(cfg["id"], 0) + int(take.sum())
                win = Window(0, row, width, rows)
                dst.write(out, 1, window=win)
                dst_id.write(ids, 1, window=win)
                stats["missing"] += int(np.isnan(out).sum())
                if np.isfinite(out).any():
                    stats["min"] = min(stats["min"], float(np.nanmin(out)))
                    stats["max"] = max(stats["max"], float(np.nanmax(out)))
    finally:
        for _, ds, _ in opened:
            ds.close()

    used = {k for k, v in stats["per_source"].items() if v}
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "crs_epsg": EPSG,
        "extent": extent,
        "spacing_m": spacing,
        "registration": "vertex (pixel centre = mesh vertex); sample [0,0] = (e_min, n_max)",
        "width": width, "height": height,
        "resampling": "point bilinear (scipy map_coordinates order=1), no smoothing",
        "source_ids": source_ids,
        "vertical_references_in_use": sorted({cfg["vertical"] for cfg, _, _ in raw_sources if cfg["id"] in used}),
        "sources": [dict(id=cfg["id"], kind=cfg["kind"], vertical=cfg["vertical"], sha256=sha256(path),
                         **inspect(path)) for cfg, path, _ in raw_sources],
        "stats": {**stats, "missing_fraction": stats["missing"] / stats["samples"]},
    }
    if len(meta["vertical_references_in_use"]) > 1:
        meta["warning"] = "sources with different vertical datums were merged; expect a step at the seam"
    with open(out_dir / "master_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def build_water_mask(extent, out_dir, spacing=SPACING):
    """Sample the Copernicus Water Body Mask onto the master grid (nearest neighbour).

    Classes as delivered: 0 = no water, 1 = ocean, 2 = lake, 3 = river.
    """
    out_dir = Path(out_dir)
    transform, width, height = master_grid(extent, spacing)
    paths = sorted((ROOT / "data" / "raw" / "cop30_wbm").glob("*.tif"))
    with rasterio.open(paths[0]) as first:
        crs = first.crs
    vrt_path = mosaic_vrt(paths, crs, out_dir / "mosaic_cop30_wbm.vrt") if len(paths) > 1 else None
    ee, nn = _block_coords(extent, spacing, width, 0, height)
    out = np.zeros((height, width), np.uint8)
    for path in ([vrt_path] if vrt_path else paths):
        with rasterio.open(path) as ds:
            data = sample(ds, crs, ee, nn, order=0)
        take = np.isfinite(data) & (out == 0)
        out[take] = data[take].astype(np.uint8)
    with rasterio.open(out_dir / "master_water.tif", "w", driver="GTiff", width=width, height=height, count=1,
                       dtype="uint8", crs=CRS.from_epsg(EPSG), transform=transform, compress="deflate") as dst:
        dst.write(out, 1)
    return {"files": [p.name for p in paths], "water_fraction": float((out > 0).mean()),
            "class_counts": {int(k): int(v) for k, v in zip(*np.unique(out, return_counts=True))}}


def read_master(out_dir, name="master_dem.tif", window=None):
    with rasterio.open(Path(out_dir) / name) as src:
        return src.read(1, window=window)
