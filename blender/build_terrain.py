"""Blender automation: tiles (.npz) -> editable .blend + preview renders + web GLBs.

Run (no UI):
  blender -b --factory-startup --python blender/build_terrain.py -- --lod 0

The terrain is the whole of Seoul, cut on the city boundary.
--lod picks the vertex spacing of the editable meshes in the .blend (0 = 10 m, 1 = 20 m, ...).
The web GLBs are always written at every LOD, whatever --lod is.

Scene frame: X = east, Y = north, Z = up, metres, origin = config world_origin.
Each tile object sits at its south-west corner; mesh data is tile-local.
Only NumPy and the pure-Python parts of stg/ are used here (no GIS libraries).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stg import glb, material, mesh  # noqa: E402
from stg.config import CFG  # noqa: E402

TILES = ROOT / "data" / "tiles"
COLLECTIONS = ["TERRAIN_TILES", "TERRAIN_MOUNTAINS", "TERRAIN_URBAN", "TERRAIN_RIVERS", "TERRAIN_LOWLANDS",
               "TERRAIN_RIM", "TERRAIN_DISTRICTS", "TERRAIN_MATERIALS", "TERRAIN_REFERENCE"]
RIM = CFG["city_rim"]
MIN_SKIRT_M = 2.0
WATER_LEVEL_NOTE = {
    1: "Copernicus GLO-30 surface heights inside its own water mask (satellite radar, flattened by the "
       "producer, EGM2008). Not a gauged water level.",
    2: "No level data: lowest surrounding ground of the terrain model. An estimate, not a measurement.",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lod", type=int, default=0)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--no-glb", action="store_true")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


# ---------------------------------------------------------------- scene setup
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    cols = {}
    for name in COLLECTIONS:
        cols[name] = bpy.data.collections.new(name)
        scene.collection.children.link(cols[name])
    return scene, cols


def new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    return mat, nodes, links, bsdf


def make_materials():
    # Editable source material: land-cover colour x procedural variation + fine bump.
    mat, nodes, links, bsdf = new_material("TERRAIN_SURFACE")
    col = nodes.new("ShaderNodeVertexColor")
    col.layer_name = "Color"
    coord = nodes.new("ShaderNodeTexCoord")
    large = nodes.new("ShaderNodeTexNoise")       # ~150 m patches break up flat colour
    large.inputs["Scale"].default_value = 0.007
    large.inputs["Detail"].default_value = 6.0
    fine = nodes.new("ShaderNodeTexNoise")        # metre-scale grain, bump only
    fine.inputs["Scale"].default_value = 0.35
    fine.inputs["Detail"].default_value = 8.0
    vary = nodes.new("ShaderNodeMapRange")
    vary.inputs["To Min"].default_value = 0.90
    vary.inputs["To Max"].default_value = 1.08
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.2
    bump.inputs["Distance"].default_value = 0.5
    links.new(coord.outputs["Object"], large.inputs["Vector"])
    links.new(coord.outputs["Object"], fine.inputs["Vector"])
    links.new(large.outputs[0], vary.inputs["Value"])
    links.new(col.outputs["Color"], mix.inputs[6])
    links.new(vary.outputs[0], mix.inputs[7])
    links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    links.new(fine.outputs[0], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.9
    surface = mat

    mat, nodes, links, bsdf = new_material("WATER_SURFACE")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.14, 0.21, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.12
    water = mat

    mat, nodes, links, bsdf = new_material("CITY_RIM")       # cut face of the model, not terrain
    bsdf.inputs["Base Color"].default_value = tuple(material.to_linear_rgba(np.array(RIM["color_srgb"], np.uint8)))
    bsdf.inputs["Roughness"].default_value = 0.85
    rim = mat

    mat, nodes, links, bsdf = new_material("DISTRICT_LINE")
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Emission Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 1.0
    return surface, water, rim, mat


# ---------------------------------------------------------------- mesh building
def make_mesh(name, verts, tris, normals, mat, colors=None, attrs=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.loops.add(tris.size)
    me.loops.foreach_set("vertex_index", tris.astype(np.int32).ravel())
    me.polygons.add(len(tris))
    me.polygons.foreach_set("loop_start", np.arange(0, tris.size, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(tris), 3, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(tris), bool))
    me.update(calc_edges=True)
    if colors is not None:
        attr = me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
        attr.data.foreach_set("color", colors.astype(np.float32).ravel())
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = 0
    for key, (kind, values) in (attrs or {}).items():
        me.attributes.new(name=key, type=kind, domain="POINT").data.foreach_set("value", values.ravel())
    me.normals_split_custom_set_from_vertices(normals.reshape(-1, 3).tolist())
    me.materials.append(mat)
    return me


def provenance(tile, index, lod_step=1):
    src = [s for s in index["sources"] if s["id"] in tile["sources"] or s["id"].startswith(("osm", "worldcover"))]
    return {
        "stg_tile_id": tile["id"],
        "stg_crs": f"EPSG:{index['crs_epsg']}",
        "stg_bounds_tm": [tile["e_min"], tile["n_min"], tile["e_max"], tile["n_max"]],
        "stg_world_origin_tm": [index["world_origin"]["easting"], index["world_origin"]["northing"]],
        "stg_vertex_spacing_m": index["spacing_m"] * lod_step,
        "stg_height_min_m": tile["h_min"], "stg_height_max_m": tile["h_max"],
        "stg_vertical_reference": "; ".join(index["vertical_references"]),
        "stg_source_fractions": json.dumps(tile["source_fractions"]),
        "stg_source": "; ".join(f"{s['id']} ({s['kind']}, {s['resolution']}) {Path(s['file']).name}" for s in src),
        "stg_source_sha256": "; ".join(s["sha256"] for s in src),
        "stg_processing": f"{index['resampling']} Master grid {index['spacing_m']} m -> tile -> mesh "
                          f"(diagonal = smaller height change), normals from the master grid.",
        "stg_class": tile["class"],
        "stg_missing_fraction": tile["missing_fraction"],
    }


def water_props(tile, wv):
    kinds = tile["water_level_kinds"]
    return {
        "stg_tile_id": tile["id"],
        "stg_outline_source": "OpenStreetMap water areas (+ ESA WorldCover water cells where unmapped)",
        "stg_water_level_min_m": float(wv[:, 2].min()), "stg_water_level_max_m": float(wv[:, 2].max()),
        "stg_water_level_source": " | ".join(WATER_LEVEL_NOTE[k] for k in kinds),
        "stg_bed": "Synthetic. There is no bathymetry; the terrain under this surface is a made-up profile.",
    }


def build_tiles(index, tiles, cols, mat_surface, mat_water, mat_rim, lod):
    step = index["lod_steps"][lod]
    spacing, size = index["spacing_m"], index["tile_size_m"]
    n = index["cells_per_tile"] // step + 1
    objects, water_objects, rim_edges = {}, {}, 0
    for tile in tiles:
        data = np.load(TILES / f"{tile['id']}.npz")
        verts, tris, normals, colors = mesh.tile_mesh(data, step, spacing)
        # Per-vertex layers live on the grid; a boundary-cut vertex takes the value of its nearest grid vertex.
        col = np.clip(np.round(verts[:, 0] / (spacing * step)), 0, n - 1).astype(int)
        row = np.clip(n - 1 - np.round(verts[:, 1] / (spacing * step)), 0, n - 1).astype(int)
        layers = {"slope_deg": ("FLOAT", data["slope"][::step, ::step][row, col].astype(np.float32)),
                  "landcover": ("INT", data["landcover"][::step, ::step][row, col].astype(np.int32)),
                  "source_id": ("INT", data["source"][::step, ::step][row, col].astype(np.int32)),
                  "water_kind": ("INT", data["water"][::step, ::step][row, col].astype(np.int32))}
        edges_border, edges_rim = mesh.split_edges(verts, mesh.boundary_edges(tris), size)
        if len(edges_rim):
            rv, rt, rn, _ = mesh.rim(verts, edges_rim, RIM["base_m"], RIM["color_srgb"])
            robj = bpy.data.objects.new(f"RIM_{tile['id']}", make_mesh(f"RIM_{tile['id']}", rv, rt, rn, mat_rim))
            robj.location = tile["blender_origin"]
            robj["stg_note"] = RIM["note"]
            cols["TERRAIN_RIM"].objects.link(robj)
            rim_edges += len(edges_rim)
        tris, verts, normals, colors, *values = mesh.compact(tris, verts, normals, colors,
                                                             *[v for _, v in layers.values()])
        attrs = {k: (kind, v) for (k, (kind, _)), v in zip(layers.items(), values)}
        me = make_mesh(f"TERRAIN_{tile['id']}", verts, tris, normals, mat_surface,
                       material.to_linear_rgba(colors), attrs)
        obj = bpy.data.objects.new(me.name, me)
        obj.location = tile["blender_origin"]
        for k, v in provenance(tile, index, step).items():
            obj[k] = v
        cols["TERRAIN_TILES"].objects.link(obj)
        cols[f"TERRAIN_{tile['class']}"].objects.link(obj)
        objects[tile["id"]] = obj

        if "water_verts" in data:
            wv, wt = data["water_verts"], data["water_tris"]
            up = np.tile(np.array([0, 0, 1], np.float32), (len(wv), 1))
            wme = make_mesh(f"WATER_{tile['id']}", wv, wt, up, mat_water)
            wobj = bpy.data.objects.new(wme.name, wme)
            wobj.location = tile["blender_origin"]
            for k, v in water_props(tile, wv).items():
                wobj[k] = v
            cols["TERRAIN_RIVERS"].objects.link(wobj)
            water_objects[tile["id"]] = wobj
    return objects, water_objects, rim_edges


def add_districts(cols, mat_line):
    """District (gu) outlines as curves draped on the terrain + name labels. Reference layer, hidden in renders."""
    path = ROOT / "output" / "glb" / "districts.json"
    if not path.exists():
        return 0
    districts = json.loads(path.read_text(encoding="utf-8"))
    for d in districts:
        curve = bpy.data.curves.new(f"DISTRICT_{d['name_en'] or d['name']}", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = 14.0
        for ring in d["rings"]:
            pts = np.array(ring)                       # web world frame: x east, y up, z south
            spline = curve.splines.new("POLY")
            spline.points.add(len(pts) - 1)
            spline.points.foreach_set("co", np.column_stack([pts[:, 0], -pts[:, 2], pts[:, 1] + 6.0,
                                                             np.ones(len(pts))]).ravel())
            spline.use_cyclic_u = True
        curve.materials.append(mat_line)
        obj = bpy.data.objects.new(curve.name, curve)
        obj["stg_name"] = d["name"]
        obj["stg_area_km2"] = d["area_km2"]
        cols["TERRAIN_DISTRICTS"].objects.link(obj)
        text = bpy.data.curves.new(f"LABEL_{d['name_en'] or d['name']}", "FONT")
        text.body = d["name_en"] or d["name"]
        text.size = 420.0
        text.align_x = "CENTER"
        text.materials.append(mat_line)
        label = bpy.data.objects.new(text.name, text)
        label.location = (d["label"][0], -d["label"][2], d["label"][1] + 260.0)
        cols["TERRAIN_DISTRICTS"].objects.link(label)
    return len(districts)


def add_reference(index, tiles, cols):
    e0, n0 = index["world_origin"]["easting"], index["world_origin"]["northing"]
    origin = bpy.data.objects.new("REF_WORLD_ORIGIN", None)
    origin.empty_display_size = 150
    origin["stg_tm"] = [e0, n0]
    cols["TERRAIN_REFERENCE"].objects.link(origin)
    e_min, e_max = min(t["e_min"] for t in tiles), max(t["e_max"] for t in tiles)
    n_min, n_max = min(t["n_min"] for t in tiles), max(t["n_max"] for t in tiles)
    for p in index.get("reference_points", []):
        if not (e_min <= p["easting"] <= e_max and n_min <= p["northing"] <= n_max):
            continue
        ref = bpy.data.objects.new(f"REF_PEAK_{p['name']}", None)
        ref.empty_display_type = "SINGLE_ARROW"
        ref.empty_display_size = 120
        ref.location = (p["easting"] - e0, p["northing"] - n0, p["dem_peak_m"])
        ref["stg_dem_peak_m"] = p["dem_peak_m"]
        ref["stg_cited_m_unverified"] = p["cited_m_unverified"]
        ref["stg_lonlat"] = [p["lon"], p["lat"]]
        cols["TERRAIN_REFERENCE"].objects.link(ref)
    notes = bpy.data.texts.new("STG_PROVENANCE")
    notes.write(json.dumps({k: index[k] for k in ("crs_epsg", "world_origin", "tile_size_m", "spacing_m",
                                                  "vertical_references", "source_ids", "sources", "resampling")},
                           indent=2, ensure_ascii=False))


def add_material_swatch(cols, mats):
    """One small plane per material so every project material is visible and kept in the file."""
    for i, mat in enumerate(mats):
        me = bpy.data.meshes.new(f"SWATCH_{mat.name}")
        me.from_pydata([(0, 0, 0), (40, 0, 0), (40, 40, 0), (0, 40, 0)], [], [(0, 1, 2, 3)])
        me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT").data.foreach_set(
            "color", np.tile(material.to_linear_rgba(np.array([107, 130, 69], np.uint8)), 4))
        me.materials.append(mat)
        obj = bpy.data.objects.new(me.name, me)
        obj.location = (i * 50.0, 0.0, -500.0)
        obj.hide_render = True
        cols["TERRAIN_MATERIALS"].objects.link(obj)


# ---------------------------------------------------------------- checks
def check_meshes(objects, cells):
    """Holes, bad triangles, duplicate vertices, non-manifold edges, per tile."""
    report, totals = {}, dict(vertices=0, triangles=0, problems=0)
    for tid, obj in objects.items():
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        boundary = sum(1 for e in bm.edges if e.is_boundary)
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary)
        degenerate = sum(1 for f in bm.faces if f.calc_area() < 1e-6)
        loose = sum(1 for v in bm.verts if not v.link_faces)
        flipped = sum(1 for f in bm.faces if f.normal.z <= 0.0)
        n_verts = len(bm.verts)
        doubles = n_verts - len(set((round(v.co.x, 3), round(v.co.y, 3)) for v in bm.verts))
        full = len(bm.faces) == 2 * cells * cells          # tiles cut by the city boundary have an open outline
        item = {
            "vertices": n_verts, "triangles": len(bm.faces), "cut_by_city_boundary": not full,
            "boundary_edges": boundary, "expected_boundary_edges": 4 * cells if full else None,
            "interior_holes": full and boundary != 4 * cells,
            "non_manifold_edges": non_manifold, "degenerate_triangles": degenerate,
            "loose_vertices": loose, "duplicate_vertices": doubles, "downward_facing_triangles": flipped,
            "non_finite_coordinates": int(sum(1 for v in bm.verts if not all(map(math.isfinite, v.co)))),
        }
        bm.free()
        item["ok"] = not (item["interior_holes"] or non_manifold or degenerate or loose or doubles or flipped
                          or item["non_finite_coordinates"])
        report[tid] = item
        totals["vertices"] += item["vertices"]
        totals["triangles"] += item["triangles"]
        totals["problems"] += 0 if item["ok"] else 1
    return {"totals": totals, "tiles": report}


# ---------------------------------------------------------------- render
def look_at(obj, target):
    direction = np.array(target, float) - np.array(obj.location, float)
    yaw = math.atan2(direction[1], direction[0]) - math.pi / 2
    pitch = math.atan2(direction[2], math.hypot(direction[0], direction[1])) + math.pi / 2
    obj.rotation_euler = (pitch, 0.0, yaw)


def add_camera(scene, name, location, target, lens=35.0, far=200000.0):
    data = bpy.data.cameras.new(name)
    data.lens = lens
    data.clip_start, data.clip_end = 10.0, far
    cam = bpy.data.objects.new(name, data)
    cam.location = location
    look_at(cam, target)
    scene.collection.objects.link(cam)
    return cam


def setup_render(scene, tiles):
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.view_settings.view_transform = "Standard"
    for prop, value in (("use_shadows", True), ("use_gtao", True)):
        if hasattr(scene.eevee, prop):
            setattr(scene.eevee, prop, value)
    world = bpy.data.worlds.new("STG_WORLD")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.55, 0.70, 0.92, 1.0)
    bg.inputs[1].default_value = 0.55
    scene.world = world

    sun_data = bpy.data.lights.new("STG_SUN", "SUN")
    sun_data.energy = 4.2
    sun_data.color = (1.0, 0.96, 0.90)
    sun_data.angle = math.radians(1.5)
    sun = bpy.data.objects.new("STG_SUN", sun_data)
    sun.rotation_euler = (math.radians(58), 0.0, math.radians(-118))  # afternoon sun from the south-west, 32 deg high
    scene.collection.objects.link(sun)

    e0, n0 = CFG["world_origin"]["easting"], CFG["world_origin"]["northing"]
    x0, x1 = min(t["e_min"] for t in tiles) - e0, max(t["e_max"] for t in tiles) - e0
    y0, y1 = min(t["n_min"] for t in tiles) - n0, max(t["n_max"] for t in tiles) - n0
    cx, cy, span = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)

    cams = {"overview": add_camera(scene, "STG_CAM_OVERVIEW", (cx - span * 0.08, y0 - span * 0.55, span * 0.62),
                                   (cx, cy - span * 0.06, 0.0), 40.0)}
    for name, view in CFG.get("preview_views", {}).items():
        cams[name] = add_camera(scene, f"STG_CAM_{name.upper()}", view["location"], view["target"],
                                view.get("lens", 35.0))
    top_data = bpy.data.cameras.new("STG_CAM_TOP")
    top_data.type = "ORTHO"
    top_data.ortho_scale = max(x1 - x0, y1 - y0) * 1.03
    top_data.clip_start, top_data.clip_end = 10.0, 6000.0
    top = bpy.data.objects.new(top_data.name, top_data)
    top.location = (cx, cy, 3000.0)  # looks straight down; image up = north
    scene.collection.objects.link(top)
    cams["top"] = top
    return cams, (x1 - x0, y1 - y0)


def render(scene, cams, size_m, out_dir, tag, district_collection):
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = []
    district_collection.hide_render = True
    for name, camera in list(cams.items()) + [("top_districts", cams["top"])]:
        scene.camera = camera
        district_collection.hide_render = name != "top_districts"
        if name.startswith("top"):
            scale = 2000.0 / max(size_m)
            scene.render.resolution_x, scene.render.resolution_y = int(size_m[0] * scale), int(size_m[1] * scale)
        else:
            scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
        scene.render.filepath = str(out_dir / f"{tag}_{name}.png")
        bpy.ops.render.render(write_still=True)
        shots.append(scene.render.filepath)
    district_collection.hide_render = True
    return shots


# ---------------------------------------------------------------- GLB export
def export_glb(index, tiles, out_dir):
    """Every LOD of every tile + water, straight from the tile arrays (same arrays the meshes were built from).

    Vertex order in a terrain GLB: grid vertices (row-major from the north-west corner), boundary-cut
    vertices, LOD skirt, city rim. Triangle order: surface first (count in extras), then skirt, then rim.
    """
    spacing, size = index["spacing_m"], index["tile_size_m"]
    e0, n0 = index["world_origin"]["easting"], index["world_origin"]["northing"]
    sizes = {}
    for lod, step in enumerate(index["lod_steps"]):
        lod_dir = out_dir / f"lod{lod}"
        lod_dir.mkdir(parents=True, exist_ok=True)
        for old in lod_dir.glob("*.glb"):
            old.unlink()
        total = count = triangles = 0
        for tile in tiles:
            data = np.load(TILES / f"{tile['id']}.npz")
            verts, tris, normals, colors = mesh.tile_mesh(data, step, spacing)
            n_surface = len(tris)
            edges_border, edges_rim = mesh.split_edges(verts, mesh.boundary_edges(tris), size)
            # The skirt hides the crack against a neighbour drawn at any other LOD.
            depth = max([MIN_SKIRT_M] + [v + 1.0 for v in tile["lod_edge_deviation_m"].values()])
            sv, st, sn, sc = mesh.skirt(verts, normals, colors, edges_border, depth, len(verts))
            rv, rt, rn, rc = mesh.rim(verts, edges_rim, RIM["base_m"], RIM["color_srgb"], len(verts) + len(sv))
            verts, tris = np.concatenate([verts, sv, rv]), np.concatenate([tris, st, rt])
            normals, colors = np.concatenate([normals, sn, rn]), np.concatenate([colors, sc, rc])
            extras = provenance(tile, index, step) | {"stg_lod": lod, "stg_skirt_depth_m": depth,
                                                      "stg_surface_triangles": n_surface,
                                                      "stg_rim_edges": int(len(edges_rim))}
            total += glb.write(lod_dir / f"{tile['id']}.glb", f"{tile['id']}_LOD{lod}", verts, tris, normals,
                               material.to_linear_rgba(colors), (tile["e_min"] - e0, -(tile["n_max"] - n0)),
                               size, glb.TERRAIN_MATERIAL, extras)
            count += 1
            triangles += len(tris)
        sizes[f"lod{lod}"] = {"step": step, "vertex_spacing_m": spacing * step, "files": count,
                              "bytes": total, "triangles": triangles}
    water_dir = out_dir / "water"
    water_dir.mkdir(parents=True, exist_ok=True)
    for old in water_dir.glob("*.glb"):
        old.unlink()
    total = count = triangles = 0
    for tile in tiles:
        if not tile["has_water_mesh"]:
            continue
        data = np.load(TILES / f"{tile['id']}.npz")
        wv, wt = data["water_verts"], data["water_tris"]
        up = np.tile(np.array([0, 0, 1], np.float32), (len(wv), 1))
        total += glb.write(water_dir / f"{tile['id']}.glb", f"WATER_{tile['id']}", wv, wt, up, None,
                           (tile["e_min"] - e0, -(tile["n_max"] - n0)), size, glb.WATER_MATERIAL,
                           water_props(tile, wv))
        count += 1
        triangles += len(wt)
    sizes["water"] = {"files": count, "bytes": total, "triangles": triangles}
    return sizes


def check_glb_import(path):
    """Round trip: Blender's own glTF importer must read a tile we wrote."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    result = {"file": path.name, "objects": len(new),
              "vertices": sum(len(o.data.vertices) for o in new if o.type == "MESH"),
              "has_colors": any(o.type == "MESH" and len(o.data.color_attributes) for o in new)}
    for o in new:
        bpy.data.objects.remove(o)
    return result


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    started = time.time()
    index = json.loads((TILES / "index.json").read_text(encoding="utf-8"))
    tiles = index["tiles"]
    tag = "seoul_terrain"
    out = ROOT / "output"
    step = index["lod_steps"][args.lod]

    scene, cols = reset_scene()
    mat_surface, mat_water, mat_rim, mat_line = make_materials()
    objects, water_objects, rim_edges = build_tiles(index, tiles, cols, mat_surface, mat_water, mat_rim, args.lod)
    add_reference(index, tiles, cols)
    add_material_swatch(cols, (mat_surface, mat_water, mat_rim))
    report = {"tiles": len(tiles), "blender": bpy.app.version_string,
              "blend_vertex_spacing_m": index["spacing_m"] * step, "water_objects": len(water_objects),
              "city_rim_edges": rim_edges, "districts": add_districts(cols, mat_line),
              "mesh_check": check_meshes(objects, index["cells_per_tile"] // step)}
    cams, size_m = setup_render(scene, tiles)
    if not args.no_render:
        report["renders"] = [Path(p).relative_to(ROOT).as_posix()
                             for p in render(scene, cams, size_m, out / "preview", tag, cols["TERRAIN_DISTRICTS"])]
    scene.camera = cams["overview"]
    (out / "blend").mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0      # no .blend1 copy of a multi-hundred-MB file
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "blend" / f"{tag}.blend"), compress=True)
    report["blend"] = f"output/blend/{tag}.blend"
    if not args.no_glb:
        glb_dir = out / "glb"
        report["glb"] = export_glb(index, tiles, glb_dir)
        report["glb_import_check"] = check_glb_import(glb_dir / "lod1" / f"{tiles[len(tiles) // 2]['id']}.glb")
    report["seconds"] = round(time.time() - started, 1)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "blender.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    brief = {k: v for k, v in report.items() if k != "mesh_check"}
    brief["mesh_totals"] = report["mesh_check"]["totals"]
    print("STG_REPORT " + json.dumps(brief))


if __name__ == "__main__":
    main()
