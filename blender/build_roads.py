"""Blender automation for the road model: tiles (.npz) -> editable .blend + renders + web GLBs.

Run (no UI):
  blender -b --factory-startup --python blender/build_roads.py                    whole of Seoul
  blender -b --factory-startup --python blender/build_roads.py -- --site ramp     one test site

Input is what scripts/build_roads.py wrote (data/roads/tiles or data/roads/site_<name>).
Each tile becomes one object per road collection (ROAD_MAIN, ROAD_RAMP, ...), with real
material slots, so a ramp, a tunnel or a set of piers can be selected and edited on its own.
Frame: X = east, Y = north, Z = up, metres, origin = config world_origin (same as the terrain).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stg import glb, material, mesh  # noqa: E402
from stg.config import CFG, E0, N0, SPACING, TILE_SIZE  # noqa: E402
from srg import palette  # noqa: E402
from srg.config import R  # noqa: E402

G = R["geometry"]
WEB_MATERIALS = {
    "opaque": {"name": "ROAD_OPAQUE", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.9}},
    "markings": {"name": "ROAD_MARKINGS", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.6}},
    "emissive": {"name": "ROAD_LIGHT", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.85, 0.57, 1], "metallicFactor": 0.0, "roughnessFactor": 0.4},
                 "emissiveFactor": [1.0, 0.85, 0.57]},
    "glass": {"name": "ROAD_GLASS", "pbrMetallicRoughness": {"baseColorFactor": [0.45, 0.64, 0.70, 0.32], "metallicFactor": 0.0, "roughnessFactor": 0.08},
              "alphaMode": "BLEND", "doubleSided": True},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--site", default=None)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--no-glb", action="store_true")
    p.add_argument("--no-terrain", action="store_true")
    p.add_argument("--no-blend", action="store_true")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    cols = {}
    for name in palette.COLLECTIONS + ["ROAD_TERRAIN_CONTEXT"]:
        cols[name] = bpy.data.collections.new(name)
        scene.collection.children.link(cols[name])
    return scene, cols


def make_materials():
    """One Blender material per road material: colour, roughness, metal, emission, plus procedural surface detail."""
    mats = []
    for name in palette.MATERIAL_NAMES:
        colour, rough, metal, emit, alpha = palette.MATERIALS[name]
        mat = bpy.data.materials.new("ROAD_" + name.upper())
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        lin = tuple(palette.srgb_to_linear(colour)) + (1.0,)
        bsdf.inputs["Base Color"].default_value = lin
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        if emit:
            bsdf.inputs["Emission Color"].default_value = lin
            bsdf.inputs["Emission Strength"].default_value = emit
        if alpha < 1.0:
            bsdf.inputs["Alpha"].default_value = alpha
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            mat.use_backface_culling = False
        if name.startswith("asphalt") or name in ("concrete", "concrete_dark", "sidewalk", "retaining_wall", "portal", "tunnel_lining"):
            # surface detail without any image texture: fine grain in the bump, broad tone patches in the colour
            coord = nodes.new("ShaderNodeTexCoord")
            grain = nodes.new("ShaderNodeTexNoise")
            grain.inputs["Scale"].default_value = 3.0 if name.startswith("asphalt") else 0.9
            grain.inputs["Detail"].default_value = 10.0
            patch = nodes.new("ShaderNodeTexNoise")
            patch.inputs["Scale"].default_value = 0.035
            patch.inputs["Detail"].default_value = 4.0
            tone = nodes.new("ShaderNodeMapRange")
            tone.inputs["To Min"].default_value = 0.86
            tone.inputs["To Max"].default_value = 1.12
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 1.0
            mix.inputs[6].default_value = lin
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.35 if name.startswith("asphalt") else 0.15
            bump.inputs["Distance"].default_value = 0.02
            links.new(coord.outputs["Object"], grain.inputs["Vector"])
            links.new(coord.outputs["Object"], patch.inputs["Vector"])
            links.new(patch.outputs[0], tone.inputs["Value"])
            links.new(tone.outputs[0], mix.inputs[7])
            links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            links.new(grain.outputs[0], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        mats.append(mat)
    return mats


def new_mesh(name, verts, tris, mats=None, tri_slot=None, uv=None, colors=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    me.loops.add(tris.size)
    me.loops.foreach_set("vertex_index", np.asarray(tris, np.int32).ravel())
    me.polygons.add(len(tris))
    me.polygons.foreach_set("loop_start", np.arange(0, tris.size, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(tris), 3, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(tris), bool))
    if mats is not None:
        for mat in mats:
            me.materials.append(mat)
        if tri_slot is not None:
            me.polygons.foreach_set("material_index", np.asarray(tri_slot, np.int32))
    me.update(calc_edges=True)
    if uv is not None:
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", np.asarray(uv, np.float32)[np.asarray(tris).ravel()].ravel())
    if colors is not None:
        attr = me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
        attr.data.foreach_set("color", np.asarray(colors, np.float32).ravel())
    return me


def light_pole_mesh(items, origin):
    """All street-light poles of one tile as a single mesh (pole, arm, luminaire)."""
    h = G["light_height_m"]
    verts, tris, slot = [], [], []
    for _, x, y, z, yaw in items:
        base = np.array([x - origin[0], y - origin[1], z])
        inward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        side = np.array([-inward[1], inward[0], 0.0])

        def box(c, half_in, half_side, z0, z1, s):
            o = len(verts)
            for dz in (z0, z1):
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    verts.append(c + inward * a * half_in + side * b * half_side + np.array([0, 0, dz]))
            for k in range(4):
                j = (k + 1) % 4
                tris.extend([[o + k, o + j, o + j + 4], [o + k, o + j + 4, o + k + 4]])
            tris.extend([[o + 4, o + 5, o + 6], [o + 4, o + 6, o + 7], [o, o + 2, o + 1], [o, o + 3, o + 2]])
            slot.extend([s] * 12)
        box(base, 0.09, 0.09, 0.0, h, 0)
        box(base + inward * 1.2, 1.2, 0.05, h - 0.12, h, 0)
        box(base + inward * 2.3, 0.35, 0.14, h - 0.22, h - 0.10, 1)
    return np.array(verts), np.array(tris), np.array(slot)


def build_roads(index, src, cols, mats):
    stats = {"objects": 0, "triangles": 0, "by_collection": {}}
    steel, light = mats[palette.M["steel"]], mats[palette.M["light"]]
    for tile in index["tiles"]:
        origin = (tile["e_min"] - E0, tile["n_min"] - N0, 0.0)
        path = src / f"{tile['id']}_lod0.npz"
        if path.exists():
            data = np.load(path)
            v, t, uv = data["v"], data["t"], data["uv"]
            for cid in np.unique(data["coll"]):
                sel = data["coll"] == cid
                tris, used_mats = t[sel], data["mat"][sel]
                used, inverse = np.unique(tris, return_inverse=True)
                slots = np.unique(used_mats)
                name = palette.COLLECTIONS[cid]
                me = new_mesh(f"{name}_{tile['id']}", v[used], inverse.reshape(-1, 3), [mats[s] for s in slots],
                              np.searchsorted(slots, used_mats), uv[used])
                obj = bpy.data.objects.new(me.name, me)
                obj.location = origin
                obj["srg_tile"] = tile["id"]
                obj["srg_collection"] = name
                obj["srg_source"] = R["source"]["title"]
                obj["srg_heights"] = "Modelled (see docs/roads): terrain-following at grade, estimated for bridges and tunnels."
                cols[name].objects.link(obj)
                stats["objects"] += 1
                stats["triangles"] += int(len(tris))
                stats["by_collection"][name] = stats["by_collection"].get(name, 0) + int(len(tris))
        inst = src / f"{tile['id']}_instances.json"
        if inst.exists():
            items = [i for i in json.loads(inst.read_text(encoding="utf-8")) if i[0] == "light"]
            if items:
                lv, lt, ls = light_pole_mesh(items, (tile["e_min"], tile["n_min"]))
                me = new_mesh(f"ROAD_LIGHTING_POLES_{tile['id']}", lv, lt, [steel, light], ls)
                obj = bpy.data.objects.new(me.name, me)
                obj.location = origin
                obj["srg_count"] = len(items)
                cols["ROAD_LIGHTING"].objects.link(obj)
                stats["objects"] += 1
                stats["light_poles"] = stats.get("light_poles", 0) + len(items)
    return stats


def add_terrain(index, cols, src, step):
    """The terrain tiles under the roads, for context (same meshes as the terrain project builds).
    step = vertex stride: 1 = the full 10 m mesh (test sites), 4 = a light 40 m mesh (whole city)."""
    tiles_dir = src / "terrain" if (src / "terrain" / "index.json").exists() else ROOT / "data" / "tiles"
    terrain_index = {t["id"]: t for t in json.loads((tiles_dir / "index.json").read_text(encoding="utf-8"))["tiles"]}
    mat = bpy.data.materials.new("TERRAIN_CONTEXT")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    col = mat.node_tree.nodes.new("ShaderNodeVertexColor")
    col.layer_name = "Color"
    mat.node_tree.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.95
    water = bpy.data.materials.new("WATER_CONTEXT")
    water.use_nodes = True
    wb = next(n for n in water.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    wb.inputs["Base Color"].default_value = (0.045, 0.14, 0.21, 1.0)
    wb.inputs["Roughness"].default_value = 0.12
    count = 0
    for tid, t in terrain_index.items():       # every terrain tile, also the few that have no road on them
        data = np.load(tiles_dir / f"{tid}.npz")
        tile = {"id": tid}
        verts, tris, normals, colors = mesh.tile_mesh(data, step, SPACING)
        tris, verts, colors = mesh.compact(tris, verts, colors)
        me = new_mesh(f"TERRAIN_{tile['id']}", verts, tris, [mat], None, None, material.to_linear_rgba(colors))
        obj = bpy.data.objects.new(me.name, me)
        obj.location = t["blender_origin"]
        cols["ROAD_TERRAIN_CONTEXT"].objects.link(obj)
        if "water_verts" in data and len(data["water_tris"]):
            me = new_mesh(f"WATER_{tile['id']}", data["water_verts"], data["water_tris"], [water])
            obj = bpy.data.objects.new(me.name, me)
            obj.location = t["blender_origin"]
            cols["ROAD_TERRAIN_CONTEXT"].objects.link(obj)
        count += 1
    return count


def look_at(obj, target):
    d = np.array(target, float) - np.array(obj.location, float)
    obj.rotation_euler = (math.atan2(d[2], math.hypot(d[0], d[1])) + math.pi / 2, 0.0, math.atan2(d[1], d[0]) - math.pi / 2)


def setup_render(scene, views):
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    world = bpy.data.worlds.new("SRG_WORLD")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.55, 0.70, 0.92, 1.0)
    bg.inputs[1].default_value = 0.6
    scene.world = world
    sun_data = bpy.data.lights.new("SRG_SUN", "SUN")
    sun_data.energy = 4.0
    sun_data.color = (1.0, 0.96, 0.90)
    sun_data.angle = math.radians(1.5)
    sun = bpy.data.objects.new("SRG_SUN", sun_data)
    sun.rotation_euler = (math.radians(52), 0.0, math.radians(-125))
    scene.collection.objects.link(sun)
    cams = {}
    for name, view in views.items():
        data = bpy.data.cameras.new("SRG_CAM_" + name.upper())
        data.lens = view.get("lens", 32.0)
        # near plane scaled to the viewing distance: a 0.5 m near plane 30 km away cannot tell water from river bed
        reach = float(np.linalg.norm(np.array(view["target"], float) - np.array(view["location"], float)))
        data.clip_start, data.clip_end = max(0.5, reach / 400.0), 100000.0
        cam = bpy.data.objects.new(data.name, data)
        cam.location = view["location"]
        look_at(cam, view["target"])
        scene.collection.objects.link(cam)
        cams[name] = cam
    return cams


def default_views(index, site):
    """Overview plus low obliques from two sides of the built area (Blender frame)."""
    if site and "window" in R["test_sites"][site]:
        e0, n0, e1, n1 = R["test_sites"][site]["window"]
    else:
        e0, n0 = min(t["e_min"] for t in index["tiles"]), min(t["n_min"] for t in index["tiles"])
        e1, n1 = max(t["e_min"] for t in index["tiles"]) + TILE_SIZE, max(t["n_min"] for t in index["tiles"]) + TILE_SIZE
    cx, cy, span = (e0 + e1) / 2 - E0, (n0 + n1) / 2 - N0, max(e1 - e0, n1 - n0)
    views = {"overview": {"location": [cx - span * 0.25, cy - span * 0.85, span * 0.75], "target": [cx, cy, 20.0], "lens": 35.0}}
    if site:
        views.update(R["test_sites"][site].get("views", {}))
    else:       # whole city: a top view and two oblique views over the river and the centre
        views["top"] = {"location": [cx, cy - 1.0, span * 1.25], "target": [cx, cy, 0.0], "lens": 50.0}
    return views


def export_glb(index, src, out_dir):
    sizes = {}
    inst_dir = out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    manifest_tiles = []
    for lod in index["lods"]:
        lod_dir = out_dir / f"lod{lod}"
        lod_dir.mkdir(parents=True, exist_ok=True)
        for old in lod_dir.glob("*.glb"):
            old.unlink()
        total = count = triangles = 0
        for tile in index["tiles"]:
            path = src / f"{tile['id']}_lod{lod}.npz"
            if not path.exists():
                continue
            # the web tiles carry no UVs: nothing on the web is textured, and they would add a quarter to the download
            prims = [dict(positions=pos, normals=nrm, colors=col, uv=None, tris=tri, material=WEB_MATERIALS[cls])
                     for cls, pos, nrm, col, uv, tri in palette.primitives(np.load(path), TILE_SIZE)]
            total += glb.write_primitives(lod_dir / f"{tile['id']}.glb", f"ROADS_{tile['id']}_LOD{lod}", prims,
                                          (tile["e_min"] - E0, 0.0, -(tile["n_min"] + TILE_SIZE - N0)),
                                          {"srg_tile": tile["id"], "srg_lod": lod, "srg_source": R["source"]["title"]})
            count += 1
            triangles += sum(len(p["tris"]) for p in prims)
        sizes[f"lod{lod}"] = {"files": count, "bytes": total, "triangles": triangles}
    for tile in index["tiles"]:
        entry = {"id": tile["id"], "tx": tile["tx"], "ty": tile["ty"], "x": tile["e_min"] - E0, "z": -(tile["n_min"] + TILE_SIZE - N0),
                 "lods": [lod for lod in index["lods"] if (src / f"{tile['id']}_lod{lod}.npz").exists()], "instances": 0}
        inst = src / f"{tile['id']}_instances.json"
        if inst.exists():
            items = json.loads(inst.read_text(encoding="utf-8"))
            # world frame for the web: x east, y up, z south
            web = [[k, round(x - E0, 2), z, round(-(y - N0), 2), yaw] for k, x, y, z, yaw in items]
            (inst_dir / f"{tile['id']}.json").write_text(json.dumps(web, separators=(",", ":")), encoding="utf-8")
            entry["instances"] = len(web)
        manifest_tiles.append(entry)
    manifest = {"name": R["name"], "version": R["version"], "tile_size_m": TILE_SIZE,
                "world_frame": "x = easting - origin, y = height (m), z = -(northing - origin); same origin as the terrain",
                "origin": CFG["world_origin"], "lods": [f"lod{k}/" for k in index["lods"]], "instances": "instances/",
                "light_height_m": G["light_height_m"], "tiles": manifest_tiles,
                "attribution": "Road network (c) OpenStreetMap contributors (ODbL). Road heights and structures are modelled."}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    return sizes


def main():
    args = parse_args()
    started = time.time()
    tag = f"site_{args.site}" if args.site else "seoul"
    src = ROOT / "data" / "roads" / (f"site_{args.site}" if args.site else "tiles")
    index = json.loads((src / "index.json").read_text(encoding="utf-8"))
    out = ROOT / "output" / "roads"
    scene, cols = reset_scene()
    mats = make_materials()
    report = {"site": args.site, "blender": bpy.app.version_string, "roads": build_roads(index, src, cols, mats)}
    if not args.no_terrain:
        report["terrain_step"] = 1 if args.site else 4
        report["terrain_tiles"] = add_terrain(index, cols, src, report["terrain_step"])
    cams = setup_render(scene, default_views(index, args.site))
    if not args.no_render:
        (out / "preview").mkdir(parents=True, exist_ok=True)
        report["renders"] = []
        for name, cam in cams.items():
            scene.camera = cam
            scene.render.filepath = str(out / "preview" / f"roads_{tag}_{name}.png")
            bpy.ops.render.render(write_still=True)
            report["renders"].append(f"output/roads/preview/roads_{tag}_{name}.png")
    scene.camera = next(iter(cams.values()))
    if not args.no_blend:
        (out / "blend").mkdir(parents=True, exist_ok=True)
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "blend" / f"roads_{tag}.blend"), compress=True)
        report["blend"] = f"output/roads/blend/roads_{tag}.blend"
    if not args.no_glb:
        report["glb"] = export_glb(index, src, out / ("glb" if not args.site else f"glb_{tag}"))
    report["seconds"] = round(time.time() - started, 1)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / f"blender_{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("SRG_REPORT " + json.dumps(report))


if __name__ == "__main__":
    main()
