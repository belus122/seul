"""Heritage configuration (config/heritage.json). Terrain settings stay in config/project.json."""
import json

from stg.config import ROOT

H = json.loads((ROOT / "config" / "heritage.json").read_text(encoding="utf-8"))
SITES = {s["id"]: s for s in H["sites"]}
OUT = ROOT / "output" / "heritage"
DATA = ROOT / "data" / "heritage"
