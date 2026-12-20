"""Road configuration loader (config/roads.json). Terrain settings stay in config/project.json."""
import json

from stg.config import ROOT

R = json.loads((ROOT / "config" / "roads.json").read_text(encoding="utf-8"))
CLASSES = R["classes"]
