"""Buddhist temple halls (사찰 전각) of the building layer, on their real footprints (금천구 호압사).

Optional: only a district whose configuration lists this module under 'extra_textures' and has landmarks with the
model 'temple' (sbg/landmarks_geumcheon.py) uses it. Nothing else calls it.

Geometry: the heritage layer's timber engine (shg/timber.py) at full detail, with the heritage layer's painted
materials: clay roof tiles, 단청 (painted bracket band = 공포대), red-brown painted columns (석간주), lattice doors,
plastered panels, granite platform. This is what tells a temple hall from a house: sbg/hanok.py maps the same
engine to bare timber for private hanok.

What is data and what is not:
    position, outline                                       -> OSM footprint (database)
    roof form, bracket type (다포/익공), open pavilion,
    front direction                                         -> the landmark entry's 'spec' (from photographs where
                                                               cited in its 'reference', otherwise an estimate)
    bays, column height, roof curve, platform               -> the engine's size rules (config/heritage.json 'timber')
    height                                                  -> the model's own ridge height (the register and OSM
                                                               have none for these halls)

LOD: building lod0 <- timber LOD 0 (rafters, brackets band, columns, doors), lod1 <- timber LOD 1,
     far <- plastered walls under a dark hipped roof.
"""
import warnings
import zlib

import numpy as np
import shapely
import shapely.affinity

from stg.config import E0, N0

from .hanok import _hip, _ground_stats
from .mesh import lin, rings

# heritage material -> temple material of the building layer
MATERIAL = {
    "roof_tile": "tp_roof_tile", "ridge_cap": "tp_roof_tile", "ridge": "tp_plaster", "plaster": "tp_plaster",
    "wood": "tp_wood", "wood_dark": "tp_wood", "dancheong": "tp_dancheong", "gate_door": "tp_gate_door",
    "rafters": "tp_rafters", "door": "tp_door", "wall_panel": "tp_wall_panel", "granite": "tp_stone",
    "flagstone": "tp_flagstone", "ashlar": "tp_ashlar", "concrete": "tp_stone",
}
FAR_WALL, FAR_ROOF = (0.80, 0.70, 0.58), (0.27, 0.28, 0.30)
LOD_MAP = {0: 0, 1: 1}          # building soup index -> timber LOD


def _generators():
    from shg import textures as ht
    return {"tp_roof_tile": ht.t_roof_tile, "tp_plaster": ht.t_plaster, "tp_wood": ht.t_wood, "tp_dancheong": ht.t_dancheong,
            "tp_rafters": ht.t_rafters, "tp_door": ht.t_door_lattice, "tp_wall_panel": ht.t_wall_panel,
            "tp_gate_door": ht.t_gate_door, "tp_stone": ht.t_granite, "tp_ashlar": ht.t_ashlar, "tp_flagstone": ht.t_flagstone}


def write_textures(out_dir, quality=88):
    """Write tp_*.jpg next to the facade textures. Returns tex_info entries like sbg.facade.write_all."""
    import rasterio
    info = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn in _generators().items():
            img, _, meta = fn()
            data = np.clip(np.round(np.transpose(img, (2, 0, 1)) * 255), 0, 255).astype(np.uint8)
            with rasterio.open(out_dir / f"{name}.jpg", "w", driver="JPEG", width=img.shape[1], height=img.shape[0],
                               count=3, dtype="uint8", QUALITY=quality) as dst:
                dst.write(data)
            entry = {"rough": meta.get("roughness", 0.8), "mean": [round(float(v), 4) for v in (img ** 2.2).mean(axis=(0, 1))]}
            if meta.get("panel"):
                entry["panel"] = True
            else:
                entry["size_m"] = meta["size_m"]
            info[name] = entry
    return info


def chunks(poly_blender, spec, lods):
    """The timber engine's pieces for one hall on the building layer's ground. (chunks, meta)."""
    from shg import timber
    from shg.mesh import Builder
    B = Builder(feature=0, lods=lods)
    saved = timber.terrain.ground_stats
    timber.terrain.ground_stats = _ground_stats            # this process only; restored below
    try:
        with np.errstate(all="ignore"):
            meta = timber.building(B, poly_blender, spec, detail_lods=lods)
    finally:
        timber.terrain.ground_stats = saved
    return B.chunks, meta


def spec_of(cfg):
    s = dict(cfg.get("spec") or {})
    s.setdefault("roof", "paljak")
    s.setdefault("role", "hall")
    s.setdefault("floors", 1)
    s.setdefault("roofs", 1)
    return s


def model_height(footprint, cfg, ground_elevation):
    """Ridge height of the hall's model above the mean ground, or None (used to fill the database height)."""
    bl = shapely.affinity.translate(footprint, -E0, -N0)
    try:
        ch, meta = chunks(bl, spec_of(cfg), (2,))
    except (ValueError, IndexError, ZeroDivisionError, shapely.errors.GEOSException):
        return None
    z = [c.v[:, 2] for c in ch if c.material == "roof_tile"]
    return None if not (meta and z) else float(np.concatenate(z).max()) - float(ground_elevation)


def build(rec, cfg, ctx, soups, fid, origin, far_only=False):
    """Add one temple hall to the three soups. True when built, False when the engine cannot build the outline."""
    tex = ctx.tex
    poly = rec["poly"]
    bl = shapely.affinity.translate(poly, -E0, -N0)
    if bl.geom_type != "Polygon" or not bl.is_valid or bl.area < 8.0 or "tp_roof_tile" not in tex:
        return False
    lods = (2,) if far_only else (0, 1, 2)
    try:
        ch, meta = chunks(bl, spec_of(cfg), lods)
    except (ValueError, IndexError, ZeroDivisionError, shapely.errors.GEOSException):
        return False
    roof = [c.v[:, 2] for c in ch if c.material == "roof_tile"]
    if not meta or not roof:
        return False
    roof_z = np.concatenate(roof)
    zb = min(float(c.v[:, 2].min()) for c in ch)
    foot = min(zb, float(rec["ground_min"]) - 0.7)
    shift = np.array([E0 - origin[0], N0 - origin[1], 0.0])
    rng = np.random.default_rng(zlib.crc32(rec["building_id"].encode()))
    tone = 0.94 + 0.08 * rng.random()
    roof_tint = np.asarray(rec.get("tint") or (tone, tone, tone), float)
    if not far_only:
        for c in ch:
            mat = MATERIAL.get(c.material, "tp_plaster")
            v = c.v.copy()
            v[v[:, 2] <= zb + 1e-6, 2] = foot
            pos = (v + shift)[c.t]
            area2 = np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1)
            keep = area2 > 1e-5
            if not keep.any():
                continue
            pos, uv = pos[keep], c.uv[c.t][keep]
            info = tex.get(mat, {})
            if not info.get("panel"):
                size = info.get("size_m", 1.0)
                uv = uv / np.array(size if isinstance(size, list) else [size, size])
            col = lin(roof_tint if mat == "tp_roof_tile" else np.ones(3))
            for k, timber_lod in LOD_MAP.items():
                if timber_lod in c.lods:
                    soups[k].tris(mat, pos, uv, col, fid)
    eave, ridge = float(np.percentile(roof_z, 2)), float(roof_z.max())
    local = shapely.affinity.translate(poly, -origin[0], -origin[1])
    core = local.buffer(-0.8, join_style="mitre")
    core = core if core.geom_type == "Polygon" and core.area > 4.0 else local
    for ring in rings(shapely.simplify(core, 0.8)):
        soups[2].walls("far", ring, foot, eave, lin(FAR_WALL), fid)
    _hip("far", soups[2], local, eave, ridge - eave, lin(np.asarray(FAR_ROOF) * roof_tint), fid)
    return True
