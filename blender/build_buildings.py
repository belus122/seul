"""Blender automation for the building layer: tile GLBs -> an editable .blend + preview renders.

Run (no UI):
  blender -b --factory-startup --python blender/build_buildings.py                      whole district (lod1) + all views
  blender -b --factory-startup --python blender/build_buildings.py -- --site station    one test site at lod0
  blender -b --factory-startup --python blender/build_buildings.py -- --no-blend        renders only
  blender -b --factory-startup --python blender/build_buildings.py -- --district seocho another district
                                                    (config/buildings_<key>.json; its views are "blender_views")

Input is what scripts/build_buildings.py wrote (output/buildings/manifest.json, tiles/, textures/), plus the terrain
and road GLBs of the same area for context. Collections: BUILDINGS_<district> / one object per 500 m tile and
material. Every tile object carries the tile id, LOD, building count and data version as custom properties
(sbg_*); the text block SBG_PROVENANCE lists the sources. Frame: X = east, Y = north, Z = up, metres, world
origin of the terrain. Camera views are given in the web world frame (x east, y up, z south), the same numbers as
the viewer's named views, so a render and a viewer screenshot can be compared directly.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import mathutils

ROOT = Path(__file__).resolve().parent.parent
E0, N0 = 198000.0, 552000.0


def _district():
    """District key from the arguments after '--' (same rule as sbg/config.py; Blender's Python has no sbg)."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    for i, a in enumerate(argv):
        if a == "--district" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--district="):
            return a.split("=", 1)[1]
    return "gangnam"


DISTRICT = _district()
CONFIG = json.loads((ROOT / "config" / "buildings.json").read_text(encoding="utf-8"))
if DISTRICT != "gangnam":
    CONFIG.update(json.loads((ROOT / "config" / f"buildings_{DISTRICT}.json").read_text(encoding="utf-8")))
OUT = ROOT / CONFIG.get("paths", {}).get("out", "output/buildings")
# name: (site or None, camera position, target) in the web world frame
VIEWS = {
    "gangnam_overview": (None, (4300, 2600, 12600), (5600, 20, 7000)),
    "station_teheran": ("station", (4250, 330, 8250), (4900, 40, 7500)),
    "station_backstreet": ("station", (4700, 120, 7960), (4790, 25, 7850)),
    "coex": ("coex", (6750, 300, 6650), (7250, 60, 6050)),
    "daechi_eunma": ("daechi", (7500, 260, 8100), (7950, 30, 7550)),
    "apgujeong": ("apgujeong", (4100, 280, 4650), (4600, 20, 4050)),
    "segok": ("segok", (10800, 220, 11800), (11200, 30, 11350)),
}
if "blender_views" in CONFIG:                 # another district: {name: [site or null, [camera], [target]]}
    VIEWS = {k: (v[0], tuple(v[1]), tuple(v[2])) for k, v in CONFIG["blender_views"].items()}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--site", default=None)
    p.add_argument("--views", default=None)
    p.add_argument("--no-blend", action="store_true")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--district", default=DISTRICT)
    p.add_argument("--trees", default="site", choices=["site", "all", "none"],
                   help="trees (districts whose manifest has them): in the --site tiles only, everywhere, or not at all; "
                        "without --site every tile gets them")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False)
    return [o for o in bpy.data.objects if o not in before]


def move_to(objs, col):
    for o in objs:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)


def vertex_colour_material(mat):
    """Multiply the base colour (texture or plain) with the mesh's vertex colours, as the web materials do."""
    if mat is None or mat.get("sbg_vc") or not mat.use_nodes:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    mat["sbg_vc"] = 1
    if bsdf is None:
        return
    base = bsdf.inputs["Base Color"]
    if any(n.type in ("VERTEX_COLOR", "ATTRIBUTE") for n in nodes):
        return                                         # the importer already wired the colours
    attr = nodes.new("ShaderNodeVertexColor")
    if base.is_linked:
        src = base.links[0].from_socket
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        links.new(src, mix.inputs[6])
        links.new(attr.outputs["Color"], mix.inputs[7])
        links.new(mix.outputs[2], base)
    else:
        links.new(attr.outputs["Color"], base)


def tree_mesh(name, rows, palette):
    """One mesh holding every tree of a tile (rows of tiles/trees/<tile>.bin: web-frame x, y, z, height, crown
    radius, colour index, spin, kind). The same unit tree as web/seoul-buildings.js, baked instead of instanced."""
    import numpy as np
    ring = lambda n, r, y: [(r * math.cos(i * 2 * math.pi / n), y, -r * math.sin(i * 2 * math.pi / n)) for i in range(n)]
    tris, shade = [], []
    low, high, top, under = ring(5, 1.0, 0.5), ring(5, 0.62, 0.82), (0, 1, 0), (0, 0.27, 0)
    for i in range(5):
        j, k = (i + 1) % 5, 0.84 + 0.26 * i / 4
        tris += [(low[i], low[j], high[j]), (low[i], high[j], high[i]), (high[i], high[j], top), (low[j], low[i], under)]
        shade += [(k, k, k), (k, k, k), (k * 1.08,) * 3, (0.6, 0.6, 0.6)]
    t0, t1 = ring(3, 0.07, 0.0), ring(3, 0.07, 0.5)
    for i in range(3):
        j = (i + 1) % 3
        tris += [(t0[i], t0[j], t1[j]), (t0[i], t1[j], t1[i])]
        shade += [(1.7, 0.75, 0.6)] * 2
    unit = np.array(tris, np.float64).reshape(-1, 3)                 # (78, 3) web-frame unit vertices
    shade = np.repeat(np.array(shade), 3, axis=0)                    # (78, 3)
    n = len(rows)
    c, s_ = np.cos(rows[:, 6])[:, None], np.sin(rows[:, 6])[:, None]
    ux, uy, uz = unit[None, :, 0] * rows[:, 4:5], unit[None, :, 1] * rows[:, 3:4], unit[None, :, 2] * rows[:, 4:5]
    wx = ux * c + uz * s_ + rows[:, 0:1]                             # rotation about the vertical axis, as three.js does
    wz = -ux * s_ + uz * c + rows[:, 2:3]
    wy = uy + rows[:, 1:2]
    co = np.stack([wx, -wz, wy], axis=2).reshape(-1, 3)              # Blender: X east, Y north, Z up
    leaf = np.array(palette)[rows[:, 5].astype(int)] ** 2.2          # sRGB -> linear
    rgba = np.ones((n, len(unit), 4))
    rgba[:, :, :3] = leaf[:, None, :] * shade[None]
    nv = len(co)
    me = bpy.data.meshes.new(name)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", co.ravel())
    me.loops.add(nv)
    me.loops.foreach_set("vertex_index", np.arange(nv, dtype=np.int32))
    me.polygons.add(nv // 3)
    me.polygons.foreach_set("loop_start", np.arange(0, nv, 3, dtype=np.int32))
    try:
        me.polygons.foreach_set("loop_total", np.full(nv // 3, 3, np.int32))
    except Exception:
        pass                                                          # newer Blender derives it from loop_start
    attr = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    attr.data.foreach_set("color", rgba.ravel())
    me.update()
    me.validate()
    return me


def tile_bounds(tid):
    e, n = int(tid[1:5]) * 100.0, int(tid[7:11]) * 100.0
    return e, n


def main():
    args = parse_args()
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    root = bpy.data.collections.new(f"BUILDINGS_{CONFIG['district']['name_en']}")
    scene.collection.children.link(root)
    site = CONFIG["sites"][args.site]["bounds"] if args.site else None
    size = man["tile_size_m"]
    total = trees = 0
    tree_mat = None
    for t in man["tiles"]:
        e, n = tile_bounds(t["id"])
        near = site is not None and site[0] <= e < site[2] and site[1] <= n < site[3]
        lod = 0 if near else 1
        objs = import_glb(OUT / "tiles" / f"lod{lod}" / f"{t['id']}.glb")
        col = bpy.data.collections.new(f"{t['id']} lod{lod}")
        root.children.link(col)
        move_to(objs, col)
        for o in objs:
            if o.type != "MESH":
                continue
            for m in o.data.materials:
                vertex_colour_material(m)
            o["sbg_tile"], o["sbg_lod"], o["sbg_buildings"] = t["id"], lod, t["count"]
            o["sbg_data_version"] = man["data_version"]
            o["sbg_tm_bounds"] = [e, n, e + size, n + size]
            total += t["count"]
        if t.get("trees") and man.get("trees") and args.trees != "none" and (near or args.trees == "all" or site is None):
            import numpy as np
            rows = np.fromfile(OUT / man["trees"]["path"] / f"{t['id']}.bin", dtype="<f4").reshape(-1, man["trees"]["stride"])
            if tree_mat is None:
                tree_mat = bpy.data.materials.new("SBG_TREES")
                tree_mat.use_nodes = True
                tree_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.92
                vertex_colour_material(tree_mat)
            me = tree_mesh(f"TREES_{t['id']}", rows.astype("float64"), man["trees"]["palette"])
            me.materials.append(tree_mat)
            ob = bpy.data.objects.new(f"TREES_{t['id']}", me)
            ob["sbg_tile"], ob["sbg_trees"] = t["id"], len(rows)
            col.objects.link(ob)
            trees += len(rows)
    for extra in CONFIG.get("blender_extra_layers", []):    # optional: other layers in the same tile format (구로구 철도)
        xdir = ROOT / extra
        if not (xdir / "manifest.json").exists():
            continue
        xman = json.loads((xdir / "manifest.json").read_text(encoding="utf-8"))
        xcol = bpy.data.collections.new("LAYER_" + xdir.name)
        scene.collection.children.link(xcol)
        for t in xman["tiles"]:
            e, n = tile_bounds(t["id"])
            if site is not None and not (site[0] - size <= e < site[2] + size and site[1] - size <= n < site[3] + size):
                continue
            objs = import_glb(xdir / "tiles" / "lod0" / f"{t['id']}.glb")
            move_to(objs, xcol)
            for o in objs:
                if o.type == "MESH":
                    for m in o.data.materials:
                        vertex_colour_material(m)
        print(f"imported layer {extra}: {len(xman['tiles'])} tiles")
    txt = bpy.data.texts.new("SBG_PROVENANCE")
    txt.write("SEOUL BUILDING GENESIS - " + man["district"] + "\n" + "\n".join(man["attribution"]) + "\n"
              "Footprint, height, floors, use, year: see data/buildings/buildings.sqlite (source and confidence per building).\n"
              + man["note"] + f"\nTiles {len(man['tiles'])}, buildings {sum(t['count'] for t in man['tiles'])}, data version {man['data_version']}\n")
    print(f"imported {len(man['tiles'])} tiles, {trees} trees")
    if not args.no_blend:
        (OUT / "blend").mkdir(exist_ok=True)
        name = f"{DISTRICT}_buildings_{args.site}.blend" if args.site else f"{DISTRICT}_buildings.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "blend" / name), relative_remap=True)
        print("saved", OUT / "blend" / name)
    if not args.no_render:
        render(args)


def render(args):
    scene = bpy.context.scene
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except TypeError:
            pass
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.74, 0.88, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(52), 0, math.radians(-145))
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle = math.radians(45)                    # the viewer's vertical field of view
    cam.data.clip_start, cam.data.clip_end = 1.5, 60000
    scene.collection.objects.link(cam)
    scene.camera = cam
    (OUT / "preview").mkdir(exist_ok=True)
    context = bpy.data.collections.new("TERRAIN_ROAD_CONTEXT")
    scene.collection.children.link(context)
    loaded = set()
    wanted = set(args.views.split(",")) if args.views else None
    for name, (site, pos, target) in VIEWS.items():
        if wanted and name not in wanted:
            continue
        if args.site and site not in (args.site, None):
            continue
        if not args.site and site is not None and not wanted:
            pass                                          # district build: every view, at lod1
        # terrain and road tiles (2 km) between the camera and a little beyond the target
        reach = 9000 if site is None else 2600
        for dx in range(-reach, reach + 1, 2000):
            for dz in range(-reach, reach + 1, 2000):
                e, n = E0 + target[0] + dx, N0 - (target[2] + dz)
                tid = f"E{int(e // 2000 * 2)}_N{int(n // 2000 * 2)}"
                if tid in loaded:
                    continue
                loaded.add(tid)
                for path in (ROOT / "output" / "glb" / ("lod1" if site is None else "lod0") / f"{tid}.glb",
                             ROOT / "output" / "glb" / "water" / f"{tid}.glb",
                             ROOT / "output" / "roads" / "glb" / ("lod1" if site is None else "lod0") / f"{tid}.glb"):
                    if path.exists():
                        objs = import_glb(path)
                        for o in objs:
                            if o.type == "MESH" and o.data.color_attributes:
                                for m in o.data.materials:
                                    vertex_colour_material(m)
                        move_to(objs, context)
        cam.location = (pos[0], -pos[2], pos[1])
        aim = mathutils.Vector((target[0], -target[2], target[1]))
        cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(OUT / "preview" / f"blender_{name}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", scene.render.filepath)


if __name__ == "__main__":
    main()
