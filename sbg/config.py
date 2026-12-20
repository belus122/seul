"""Building configuration (config/buildings.json). Terrain settings stay in config/project.json.

One district per run. The default is the base file's district (강남구) with its original paths. Another district
is chosen with `--district <key>` on the command line or the SBG_DISTRICT environment variable: its file
config/buildings_<key>.json is laid over the base file (district, downloads, source files, sites, landmarks,
id prefix, paths), everything else (tile size, LOD distances, road clearance) is shared. Districts keep separate
databases and output folders, so building one never rewrites another.
"""
import json
import os
import sys

from stg.config import ROOT

DEFAULT_DISTRICT = "gangnam"


def district_key(argv=None):
    """District key of this run: --district <key> / --district=<key>, else SBG_DISTRICT, else the default."""
    argv = sys.argv if argv is None else argv
    for i, a in enumerate(argv):
        if a == "--district" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--district="):
            return a.split("=", 1)[1]
    return os.environ.get("SBG_DISTRICT", DEFAULT_DISTRICT)


def load(key):
    """The base configuration with the district file (if any) laid over it. Top-level keys are replaced whole."""
    cfg = json.loads((ROOT / "config" / "buildings.json").read_text(encoding="utf-8"))
    if key != DEFAULT_DISTRICT:
        path = ROOT / "config" / f"buildings_{key}.json"
        if not path.exists():
            raise SystemExit(f"unknown district '{key}': {path} not found")
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    return cfg


DISTRICT = district_key()
B = load(DISTRICT)
TILE = float(B["tile_size_m"])
ID_PREFIX = B.get("id_prefix", "GN")
_paths = B.get("paths", {})
DATA = ROOT / _paths.get("data", "data/buildings")
OUT = ROOT / _paths.get("out", "output/buildings")
DOCS = ROOT / _paths.get("docs", "docs/buildings")
OVERRIDES = ROOT / _paths.get("overrides", "config/building_overrides.json")
DB_PATH = DATA / "buildings.sqlite"
ROAD_MASKS = ROOT / "data" / "buildings" / "road_masks"       # road rasters are the same for every district


def add_district_argument(parser):
    """Let a script's argparse accept --district (the value was already read when this module was imported)."""
    parser.add_argument("--district", default=DISTRICT, help="district key: config/buildings_<key>.json")


def tile_id(e, n):
    """Tile id of the 500 m tile whose south-west corner is (e, n) (EPSG:5186 metres)."""
    return f"E{int(round(e / 100.0)):04d}_N{int(round(n / 100.0)):04d}"


def tile_of(e, n):
    """South-west corner of the tile containing point (e, n)."""
    return (e // TILE) * TILE, (n // TILE) * TILE
