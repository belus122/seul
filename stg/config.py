"""Project configuration loader. Every script reads the same config/project.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "project.json"


def load():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


CFG = load()
EPSG = CFG["horizontal_crs_epsg"]
E0 = CFG["world_origin"]["easting"]
N0 = CFG["world_origin"]["northing"]
TILE_SIZE = CFG["tile_size_m"]
CELLS = CFG["cells_per_tile"]
SPACING = TILE_SIZE / CELLS  # metres between LOD0 vertices
