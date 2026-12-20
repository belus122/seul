"""Hanok (한옥): traditional timber houses of the building layer, on their real footprints.

Optional: only a district whose configuration has a 'hanok' key uses this module (종로구).

Which buildings (mark): the register (건축물대장 표제부) records each building's structure and roof. A footprint
whose primary register row says a timber structure (구조코드 '목구조', '목조') AND a clay-tile roof ('기와',
'와즙', '한식기와'; cement tiles '세멘와' are not counted) with at most hanok.max_floors floors is a hanok. Nothing
else makes a hanok: OSM has almost no hanok tags in 종로구 and a building is never turned into a hanok because of
where it stands. The rule and the register values it used are kept in source_reference.hanok.

Type (recorded, used for colour only): use (주거 / 상업·숙박 / 문화·종교·기타), size (소형 < 50 m², 대형 > 150 m²)
and era (사용승인 before 1945: 근대 도시형 한옥, 2000 or later: 신축·재현 한옥, unknown when the register has no date).

Geometry (build): the heritage layer's timber engine (shg/timber.py) at house scale: the footprint is the eave
outline, L/T/U/courtyard plans are split into overlapping wings whose roofs meet in real valleys, Korean roof curve
with corner lift, stone platform, round columns, lattice doors (창호) and plastered walls. Dimensions come from the
engine's size rules (config/heritage.json 'timber'). Roof form: OSM roof:shape where a mapper tagged it (gabled =
맞배, hipped-and-gabled = 팔작, hipped = 우진각), otherwise 팔작 for the main wing and 맞배 for long side wings
(the engine's rule): an ESTIMATE typical of urban hanok, not a record of the building. Private houses are not
painted: the palace materials (단청, 석간주 red) are replaced by plain timber, white paper and lime plaster.

LOD: building lod0 <- timber LOD 1 (4-step roof with corner lift, ridge sweeps, rafters, hexagonal columns, one
     lattice panel per wall run; about 900 triangles), building lod1 <- timber LOD 2 without the ridge sweeps (2-step
     curved roof over textured walls; about 160), far <- plastered walls under a dark hipped roof (about 20).
     The roof (dark tile, eave overhang, gables) stays recognisable at every level.
"""
import warnings
import zlib

import numpy as np
import shapely
import shapely.affinity

from stg.config import E0, N0

from .mesh import lin

TIMBER_ROOF = {"gabled": "matbae", "hipped-and-gabled": "paljak", "hipped": "ujingak"}
TILE_WORDS = ("기와", "와즙", "한식기와", "한와")
NOT_CLAY = ("세멘", "시멘", "시맨", "기와형강판", "강판", "슁글", "싱글")
WOOD_WORDS = ("목구조", "목조")

# heritage material -> hanok material
MATERIAL = {
    "roof_tile": "hk_roof_tile", "ridge_cap": "hk_roof_tile", "ridge": "hk_plaster", "plaster": "hk_plaster",
    "wood": "hk_wood", "wood_dark": "hk_wood", "dancheong": "hk_wood", "gate_door": "hk_wood", "rafters": "hk_rafters",
    "door": "hk_door", "wall_panel": "hk_wall_panel", "granite": "hk_stone", "flagstone": "hk_stone",
    "ashlar": "hk_stone", "concrete": "hk_stone",
}
# colour of each hanok material in the far LOD (sRGB) and the vertex colour multiplier near by
FAR = {"hk_roof_tile": (0.30, 0.31, 0.33), "hk_plaster": (0.90, 0.88, 0.83), "hk_wood": (0.55, 0.42, 0.29),
       "hk_rafters": (0.55, 0.42, 0.29), "hk_door": (0.86, 0.82, 0.72), "hk_wall_panel": (0.84, 0.80, 0.72),
       "hk_stone": (0.70, 0.69, 0.66)}
LOD_MAP = {0: 1, 1: 2}          # building soup index -> timber LOD
SKIP = {1: {"ridge_cap"}}       # pieces left out of a building LOD (the mid LOD keeps the roof planes, not the ridge sweeps)


# ---------------------------------------------------------------------------------------------- which buildings
def _clay_tile(row):
    text = f"{row['roof']} {row['roof_detail']}"
    return any(w in text for w in TILE_WORDS) and not any(w in row["roof_detail"] for w in NOT_CLAY)


def _type(row, area, year):
    usage = row["usage"]
    if "주택" in usage or "주거" in usage:
        use = "residential"
    elif any(w in usage for w in ("근린생활", "판매", "숙박", "업무", "위락")):
        use = "commercial"
    else:
        use = "cultural_other"
    size = "small" if area < 50 else "large" if area > 150 else "medium"
    era = "unknown" if not year else "modern_urban" if year < 1945 else "new_or_rebuilt" if year >= 2000 else "postwar"
    return use, size, era


def mark(records, rows_by_serial, cfg):
    """Mark hanok records in place (geometry_type 'hanok'). Returns a summary dict."""
    max_floors = int(cfg.get("max_floors", 2))
    max_area_ratio = float(cfg.get("max_area_ratio", 3.0))
    n, why_not = 0, {"not_timber": 0, "not_clay_tile": 0, "too_many_floors": 0, "footprint_much_larger": 0}
    types = {}
    for rec in records:
        serial = rec["_ref"].get("register_primary")
        row = rows_by_serial.get(serial) if serial else None
        if row is None or rec.get("landmark") or "register_rejected" in rec["_ref"]:
            continue
        if not any(w in row["structure"] for w in WOOD_WORDS):
            continue
        if not _clay_tile(row):
            why_not["not_clay_tile"] += 1
            continue
        floors = int(rec["above_ground_floors"] or 1)
        if floors > max_floors:
            why_not["too_many_floors"] += 1
            continue
        reg_area = row["footprint_m2"] or 0.0
        if reg_area > 0 and rec["footprint_area"] > max_area_ratio * reg_area * max(1, len(rec["_ref"].get("register", [1]))):
            why_not["footprint_much_larger"] += 1
            continue
        tags = rec.get("_tags") or {}
        osm_roof = TIMBER_ROOF.get(tags.get("roof:shape", ""))
        use, size, era = _type(row, rec["footprint_area"], rec["approved_year"])
        if cfg.get("uses") and use not in cfg["uses"]:      # optional (중구): only these uses get the timber model
            why_not["use_not_listed"] = why_not.get("use_not_listed", 0) + 1
            continue
        rec["geometry_type"] = "hanok"
        rec["model_type"] = "hanok"
        rec["roof_type"] = "hanok_" + (osm_roof or "paljak")
        rec["roof_source"] = "osm_tag" if osm_roof else "estimate"
        rec["_ref"]["hanok"] = {
            "rule": "register: timber structure + clay tile roof, <= %d floors" % max_floors,
            "structure": row["structure"], "roof": row["roof"], "roof_detail": row["roof_detail"],
            "register_footprint_m2": reg_area, "use": use, "size": size, "era": era,
            "roof_form": osm_roof or "paljak", "roof_form_source": "osm roof:shape" if osm_roof else
            "estimate: 팔작 main wing, 맞배 long side wings (urban hanok norm)",
            "time_layer": "current",
        }
        key = f"{use}/{size}/{era}"
        types[key] = types.get(key, 0) + 1
        n += 1
    return {"hanok": n, "timber_but_not_hanok": why_not, "types": dict(sorted(types.items(), key=lambda kv: -kv[1]))}


# ---------------------------------------------------------------------------------------------- textures
def _wood_palette(lum, light="#b8946a", dark="#86653f"):
    from shg.textures import srgb
    t = (lum - lum.min()) / max(float(lum.max() - lum.min()), 1e-6)
    return srgb(light)[None, None] * (1 - t[..., None]) + srgb(dark)[None, None] * t[..., None]


def _textures():
    """{name: (albedo (N, N, 3) sRGB 0..1, meta)} of the hanok materials, built from the heritage generators."""
    from shg import textures as ht
    out = {}
    alb, _, meta = ht.t_roof_tile()
    out["hk_roof_tile"] = (alb, dict(size_m=meta["size_m"], rough=0.8))
    alb, _, meta = ht.t_plaster()
    out["hk_plaster"] = (np.clip(alb * 1.03, 0, 1), dict(size_m=meta["size_m"], rough=0.92))
    wood, _, meta = ht.t_wood()
    nat = _wood_palette(wood.mean(axis=2))
    out["hk_wood"] = (nat, dict(size_m=meta["size_m"], rough=0.75))
    u, v = ht.grid()
    rng = ht._rng("hk_rafters")
    cu = (u * 4) % 1.0
    x = (cu - 0.5) / 0.32
    raf = np.sqrt(np.clip(1 - x ** 2, 0, 1))
    board = ht.mix(np.ones(nat.shape) * ht.srgb("#a7845c"), ht.srgb("#8a6a46"), ht.noise(rng, beta=1.5) * 0.6)
    raf_col = ht.mix(np.ones(nat.shape) * ht.srgb("#c19f74"), ht.srgb("#8f6e49"), (1 - raf) * 0.8)
    out["hk_rafters"] = (np.where((np.abs(x) < 1)[..., None], raf_col, board), dict(size_m=[1.2, 2.0], rough=0.8))
    rng = ht._rng("hk_door")
    paper = ht.mix(np.ones(nat.shape) * ht.srgb("#f1ead8"), ht.srgb("#ddd2b8"), ht.noise(rng, beta=2.0) * 0.6)
    frame = (u < 0.06) | (u > 0.94) | (v < 0.04) | (v > 0.96) | (np.abs(v - 0.62) < 0.02)
    bars_v = ((u * 14) % 1.0 < 0.16)
    groups = (np.abs(v - 0.10) < 0.05) | (np.abs(v - 0.34) < 0.05) | (np.abs(v - 0.55) < 0.04)
    bars_h = groups & ((v * 90) % 1.0 < 0.35)
    low = v > 0.64
    out["hk_door"] = (np.where((frame | bars_v | bars_h | low)[..., None], nat, paper), dict(panel=True, rough=0.75))
    plaster = out["hk_plaster"][0]
    frame = (u < 0.05) | (u > 0.95) | (v < 0.06) | (v > 0.94) | (np.abs(v - 0.55) < 0.035)
    out["hk_wall_panel"] = (np.where(frame[..., None], nat, plaster), dict(panel=True, rough=0.9))
    alb, _, meta = ht.t_granite("hk_stone", "#bdb9b0", "#94908a")
    out["hk_stone"] = (alb, dict(size_m=meta["size_m"], rough=0.85))
    return out


def write_textures(out_dir, quality=88):
    """Write hk_*.jpg next to the facade textures. Returns tex_info entries like sbg.facade.write_all."""
    import rasterio
    info = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (img, meta) in _textures().items():
            data = np.clip(np.round(np.transpose(img, (2, 0, 1)) * 255), 0, 255).astype(np.uint8)
            with rasterio.open(out_dir / f"{name}.jpg", "w", driver="JPEG", width=img.shape[1], height=img.shape[0],
                               count=3, dtype="uint8", QUALITY=quality) as dst:
                dst.write(data)
            meta = dict(meta, mean=[round(float(v), 4) for v in (img ** 2.2).mean(axis=(0, 1))])
            info[name] = meta
    return info


# ---------------------------------------------------------------------------------------------- geometry
_GROUND = None


def _ground():
    global _GROUND
    if _GROUND is None:
        from .terrain import Ground
        _GROUND = Ground()
    return _GROUND


def _ground_stats(poly_blender, step=3.0):
    """shg.terrain.ground_stats on the building layer's ground (the terrain MESH, with the road fit applied), so a
    hanok platform meets the same surface as every other building. (min, p25, median, max) or None."""
    import shapely as sh
    x0, y0, x1, y1 = poly_blender.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    pts = pts[sh.contains_xy(poly_blender, pts[:, 0], pts[:, 1])]
    pts = np.vstack([pts, np.asarray(poly_blender.exterior.coords)])
    z = _ground().at(pts[:, 0] + E0, pts[:, 1] + N0)
    z = z[np.isfinite(z)]
    if not len(z):
        return None
    return float(z.min()), float(np.percentile(z, 25)), float(np.median(z)), float(z.max())


def _spec(rec):
    roof = rec["roof_type"].split("_", 1)[1] if str(rec.get("roof_type", "")).startswith("hanok_") else "paljak"
    return {"roof": roof, "floors": 1, "roofs": 1, "role": "house"}


def _timber_chunks(poly_blender, spec, lods):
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


def _roof_top(chunks):
    z = [c.v[:, 2] for c in chunks if c.material == "roof_tile" and 2 in c.lods]
    return float(np.concatenate(z).max()) if z else None


def model_height(rec):
    """Height of the hanok model (ridge of the roof planes above the mean ground) or None."""
    bl = shapely.affinity.translate(rec["footprint"], -E0, -N0)
    try:
        chunks, meta = _timber_chunks(bl, _spec(rec), (2,))
    except (ValueError, IndexError, ZeroDivisionError, shapely.errors.GEOSException):
        return None
    top = _roof_top(chunks) if meta else None
    return None if top is None else top - float(rec["ground_elevation"])


def set_heights(records, cfg):
    """Height of every hanok record. A register height that suits a hanok is kept (the model is scaled to it at
    build time); otherwise the height is the model's own ridge height (height_source 'hanok_model')."""
    lo, hi = cfg.get("register_height_m", [3.0, 9.0])
    kept = modelled = 0
    for rec in records:
        if rec.get("geometry_type") not in ("hanok", "landmark:hanok"):
            continue
        h = model_height(rec)
        hk = rec["_ref"].setdefault("hanok", {"rule": "landmark (config landmarks[].model = hanok)", "time_layer": "current",
                                               "roof_form": "paljak", "roof_form_source": "estimate"})
        hk["model_height_m"] = None if h is None else round(h, 2)
        if rec["geometry_type"] == "landmark:hanok" and rec["height_source"] in ("osm_tag", "landmark_reference"):
            kept += 1
            continue
        floors = int(rec["above_ground_floors"] or 1)
        if rec["height_source"] == "register" and lo <= rec["building_height"] <= hi + 3.0 * (floors - 1):
            kept += 1
            continue
        if h is not None and 2.5 <= h <= 14.0:
            rec["building_height"], rec["height_source"] = round(h, 1), "hanok_model"
            modelled += 1
    return {"register_height_kept": kept, "model_height": modelled}


def build(rec, ctx, soups, fid, origin, far_only=False):
    """Add one hanok to the three soups like sbg.generate.build. None when the timber engine cannot build it."""
    tex = ctx.tex
    poly = rec["poly"]
    bl = shapely.affinity.translate(poly, -E0, -N0)
    if bl.geom_type != "Polygon" or not bl.is_valid or bl.area < 8.0:
        return None
    lods = (2,) if far_only else (1, 2)
    try:
        chunks, meta = _timber_chunks(bl, _spec(rec), lods)
    except (ValueError, IndexError, ZeroDivisionError, shapely.errors.GEOSException):
        return None
    top = _roof_top(chunks) if meta else None
    if top is None:
        return None
    # vertical fit: the ridge of the roof planes meets the database top (register height, or the model's own height
    # when the database took it from the model: no change). The walls and columns below the eave take the
    # difference first (a 2-storey hanok gets 2-storey walls under the same roof); only what they cannot take
    # changes the roof pitch. The foundation reaches below the lowest ground.
    roof_z = np.concatenate([c.v[:, 2] for c in chunks if c.material == "roof_tile" and 2 in c.lods])
    zb = min(float(c.v[:, 2].min()) for c in chunks)
    ze = float(np.percentile(roof_z, 2))
    target = float(rec["ground_elevation"]) + float(rec["building_height"])
    wall = max(ze - zb, 0.5)
    a = float(np.clip((wall + target - top) / wall, 0.7, 2.6))          # stretch of everything below the eave
    ze2 = zb + wall * a
    r = float(np.clip((target - ze2) / max(top - ze, 0.3), 0.7, 1.4))     # roof pitch change, 1 when the walls sufficed
    zmap = lambda z: np.where(z <= ze, zb + (z - zb) * a, ze2 + (z - ze) * r)
    foot = min(zb, float(rec["ground_min"]) - 0.7)
    shift = np.array([E0 - origin[0], N0 - origin[1], 0.0])
    before = [s_.triangles() for s_ in soups]
    rng = np.random.default_rng(zlib.crc32(rec["building_id"].encode()))
    tone = 0.93 + 0.1 * rng.random()
    roof_tint = np.asarray(rec.get("tint") or (tone, tone, tone), float)   # a landmark may tint the tiles (청기와)
    for c in chunks:
        mat = MATERIAL.get(c.material, "hk_plaster")
        if far_only:
            continue
        v = c.v.copy()
        low = v[:, 2] <= zb + 1e-6
        v[:, 2] = zmap(v[:, 2])
        v[low, 2] = foot
        pos = (v + shift)[c.t]                                       # (k, 3, 3)
        area2 = np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1)
        keep = area2 > 1e-5                                          # degenerate slivers of the roof grid
        if not keep.any():
            continue
        pos, uv = pos[keep], c.uv[c.t][keep]
        info = tex.get(mat, {})
        if not info.get("panel"):
            size = info.get("size_m", 1.0)
            uv = uv / np.array(size if isinstance(size, list) else [size, size])
        for k, timber_lod in LOD_MAP.items():
            if timber_lod in c.lods and c.material not in SKIP.get(k, ()):
                col = roof_tint if mat == "hk_roof_tile" else np.ones(3)
                soups[k].tris(mat, pos, uv, lin(col), fid)
    # far: plastered walls under a hipped tile roof over the eave rectangle (a few dozen triangles; the dark
    # roof keeps the hanok recognisable from afar)
    z = zmap(roof_z)
    eave, ridge = float(np.percentile(z, 2)), float(z.max())
    local = shapely.affinity.translate(poly, -origin[0], -origin[1])
    core = local.buffer(-0.8, join_style="mitre")
    core = core if core.geom_type == "Polygon" and core.area > 4.0 else local
    from .mesh import rings
    for ring in rings(shapely.simplify(core, 0.8)):
        soups[2].walls("far", ring, foot, eave, lin(FAR["hk_plaster"]), fid)
    _hip("far", soups[2], local, eave, ridge - eave, lin(np.asarray(FAR["hk_roof_tile"]) * roof_tint), fid)
    rec["_hanok_meta"] = dict(meta, wall_stretch=round(a, 3), roof_pitch_scale=round(r, 3))
    return [s_.triangles() - b for s_, b in zip(soups, before)]

def _hip(material, soup, poly, eave, rise, colour, fid):
    """Hipped roof over the minimum rotated rectangle of 'poly' (the far LOD of a hanok)."""
    from .mesh import rect_ring
    r = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = r[1] - r[0], r[2] - r[1]
    l0, l1 = np.hypot(*e0), np.hypot(*e1)
    long_v, long_l, short_l = (e0, l0, l1) if l0 >= l1 else (e1, l1, l0)
    yaw, centre = float(np.arctan2(long_v[1], long_v[0])), r.mean(axis=0)
    c = rect_ring(centre, long_l, short_l, yaw)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    half = max((long_l - short_l) / 2, 0.0)
    r0, r1 = centre - u * half, centre + u * half
    p = lambda q, h: [q[0], q[1], h]
    top = eave + rise
    soup.quads(material, [p(c[0], eave), p(c[1], eave), p(r1, top), p(r0, top)], None, colour, fid)
    soup.quads(material, [p(c[2], eave), p(c[3], eave), p(r0, top), p(r1, top)], None, colour, fid)
    soup.tris(material, [p(c[1], eave), p(c[2], eave), p(r1, top)], None, colour, fid)
    soup.tris(material, [p(c[3], eave), p(c[0], eave), p(r0, top)], None, colour, fid)
