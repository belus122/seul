"""Building database (SQLite, data/buildings/buildings.sqlite).

    buildings            one row per building, keyed by building_id (stable: derived from the source id)
    parts                building:part volumes of a building (Simple 3D Buildings), optional
    history              every change of a tracked field between database builds or manual edits
    register_unmatched   register rows that found no footprint (real buildings without geometry)
    tiles                500 m tile bookkeeping: counts, export state, files
    qa_issues            findings of the validators, each with an id and a position
    meta                 key/value: data versions, source timestamps

Raw data stays in data/raw and is never written here; this file holds processed data only.
Footprints are WKB in EPSG:5186.
"""
import json
import sqlite3
from datetime import datetime, timezone

import shapely

from .config import DB_PATH

FIELDS = [
    ("building_id", "TEXT PRIMARY KEY"), ("source_id", "TEXT"), ("source_type", "TEXT"),
    ("district_id", "TEXT"), ("legal_dong", "TEXT"), ("tile_id", "TEXT"),
    ("building_name", "TEXT"), ("building_category", "TEXT"), ("building_usage", "TEXT"), ("usage_source", "TEXT"),
    ("footprint", "BLOB"), ("footprint_area", "REAL"), ("x", "REAL"), ("y", "REAL"), ("rotation", "REAL"),
    ("ground_elevation", "REAL"), ("ground_min", "REAL"), ("ground_max", "REAL"),
    ("building_height", "REAL"), ("height_source", "TEXT"),
    ("above_ground_floors", "INTEGER"), ("floors_source", "TEXT"), ("underground_floors", "INTEGER"),
    ("roof_type", "TEXT"), ("roof_source", "TEXT"),
    ("geometry_type", "TEXT"), ("model_type", "TEXT"), ("lod_level", "TEXT"),
    ("data_confidence", "TEXT"), ("source_reference", "TEXT"),
    ("approved_year", "INTEGER"), ("structure", "TEXT"), ("gfa_m2", "REAL"), ("households", "INTEGER"),
    ("retail_floors", "TEXT"), ("landmark", "TEXT"),
    ("generation_status", "TEXT"), ("collision_status", "TEXT"), ("collision_detail", "TEXT"),
    ("revision", "INTEGER"), ("updated_utc", "TEXT"),
]
NAMES = [f[0] for f in FIELDS]
# fields whose changes are written to 'history' (bookkeeping fields are not)
TRACKED = [n for n in NAMES if n not in ("revision", "updated_utc", "generation_status", "collision_status",
                                         "collision_detail", "footprint")]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS buildings ({", ".join(f"{n} {t}" for n, t in FIELDS)});
CREATE INDEX IF NOT EXISTS buildings_tile ON buildings(tile_id);
CREATE TABLE IF NOT EXISTS parts (building_id TEXT, part_index INTEGER, source_id TEXT, footprint BLOB,
    height REAL, min_height REAL, height_source TEXT, PRIMARY KEY (building_id, part_index));
CREATE TABLE IF NOT EXISTS history (building_id TEXT, revision INTEGER, changed_utc TEXT, field TEXT,
    old_value TEXT, new_value TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS register_unmatched (serial TEXT PRIMARY KEY, legal_dong TEXT, address TEXT, name TEXT,
    usage TEXT, floors INTEGER, height REAL, footprint_m2 REAL, approved TEXT, reason TEXT, x REAL, y REAL);
CREATE TABLE IF NOT EXISTS tiles (tile_id TEXT PRIMARY KEY, e_min REAL, n_min REAL, districts TEXT,
    building_count INTEGER, generated_count INTEGER, verified_count INTEGER, missing_count INTEGER,
    collision_count INTEGER, export_status TEXT, files TEXT, bytes INTEGER, data_version TEXT, morphology TEXT);
CREATE TABLE IF NOT EXISTS qa_issues (issue_id TEXT PRIMARY KEY, building_id TEXT, tile_id TEXT, kind TEXT,
    severity TEXT, x REAL, y REAL, detail TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def upsert(con, records, reason):
    """Insert or update building records (dicts keyed like FIELDS; 'footprint' is a shapely polygon).

    Existing rows keep their revision unless a tracked field or the footprint changed; each changed field gets a
    history row. Returns (inserted, changed, unchanged)."""
    old = {r["building_id"]: r for r in con.execute("SELECT * FROM buildings")}
    stamp = now()
    ins = chg = same = 0
    for rec in records:
        row = dict(rec)
        row["footprint"] = shapely.to_wkb(rec["footprint"])
        prev = old.get(row["building_id"])
        if prev is None:
            row["revision"], row["updated_utc"] = 1, stamp
            ins += 1
        else:
            diffs = [(f, prev[f], row.get(f)) for f in TRACKED if _differs(prev[f], row.get(f))]
            if bytes(prev["footprint"]) != row["footprint"]:
                diffs.append(("footprint", "(geometry)", "(geometry)"))
            if not diffs:
                row["revision"], row["updated_utc"] = prev["revision"], prev["updated_utc"]
                same += 1
            else:
                row["revision"], row["updated_utc"] = prev["revision"] + 1, stamp
                con.executemany("INSERT INTO history VALUES (?,?,?,?,?,?,?)",
                                [(row["building_id"], row["revision"], stamp, f, _txt(a), _txt(b), reason)
                                 for f, a, b in diffs])
                chg += 1
        con.execute(f"INSERT OR REPLACE INTO buildings ({', '.join(NAMES)}) VALUES ({', '.join('?' * len(NAMES))})",
                    [row.get(n) for n in NAMES])
    return ins, chg, same


def _differs(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return (a is None) != (b is None) or (a is not None and abs(float(a) - float(b)) > 1e-3)
    return a != b


def _txt(v):
    return None if v is None else str(v)


def buildings(con, tile=None, ids=None):
    """Building rows as dicts with 'poly' (shapely) added. Filter by tile id or by building ids."""
    sql, args = "SELECT * FROM buildings", []
    if tile is not None:
        sql, args = sql + " WHERE tile_id = ?", [tile]
    elif ids is not None:
        ids = list(ids)
        sql, args = sql + f" WHERE building_id IN ({', '.join('?' * len(ids))})", ids
    out = []
    for r in con.execute(sql + " ORDER BY building_id", args):
        d = dict(r)
        d["poly"] = shapely.from_wkb(bytes(d.pop("footprint")))
        d["ref"] = json.loads(d["source_reference"]) if d["source_reference"] else {}
        out.append(d)
    return out


def parts(con, building_id):
    return [dict(r, poly=shapely.from_wkb(bytes(r["footprint"])))
            for r in con.execute("SELECT * FROM parts WHERE building_id = ? ORDER BY part_index", [building_id])]


def set_meta(con, **kv):
    con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(k, json.dumps(v, ensure_ascii=False)) for k, v in kv.items()])


def get_meta(con, key, default=None):
    r = con.execute("SELECT value FROM meta WHERE key = ?", [key]).fetchone()
    return json.loads(r[0]) if r else default
