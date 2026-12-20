"""Inspection renders of one landmark: the same cameras and light for every run, so a model can be compared with
its earlier version and with photographs (front, side, back, oblique, aerial, close-up, skyline).

  blender -b --factory-startup --python blender/render_landmark.py -- --district yeongdeungpo --key sixty_three
          --center 194718,546709 --ground 15 --height 250 --front 142 --tiles E1945_N5465 [--tag after]
          [--tiles-dir output/buildings_yeongdeungpo/backup_before_redesign/tiles] [--views front,side,close]
          [--context E1940_N5465,...]   more building tiles shown at lod1 (the skyline view)

--center is E,N (EPSG:5186), --front the compass bearing the main face looks towards, --height the model height.
Output: output/buildings_<district>/landmarks/<key>/<tag>_<view>.png (1200 x 800).
Building tiles come from --tiles-dir at lod0; the terrain, water and road tiles under the landmark are loaded for
context when they exist. Nothing is written except the pictures.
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


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--district", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--center", required=True)
    p.add_argument("--ground", type=float, default=12.0)
    p.add_argument("--height", type=float, required=True)
    p.add_argument("--width", type=float, default=0.0, help="plan extent in metres (default: 0.3 x height, at least 60)")
    p.add_argument("--front", type=float, default=180.0)
    p.add_argument("--tiles", required=True)
    p.add_argument("--context", default="")
    p.add_argument("--tiles-dir", default=None)
    p.add_argument("--tag", default="after")
    p.add_argument("--views", default=None)
    p.add_argument("--size", default="1200x800")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before]


def vertex_colours(mat):
    """Multiply the base colour with the mesh's vertex colours, as the web materials do."""
    if mat is None or mat.get("sbg_vc") or not mat.use_nodes:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    mat["sbg_vc"] = 1
    if bsdf is None or any(n.type in ("VERTEX_COLOR", "ATTRIBUTE") for n in nodes):
        return
    base = bsdf.inputs["Base Color"]
    attr = nodes.new("ShaderNodeVertexColor")
    if base.is_linked:
        src = base.links[0].from_socket
        mix = nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        links.new(src, mix.inputs[6])
        links.new(attr.outputs["Color"], mix.inputs[7])
        links.new(mix.outputs[2], base)
    else:
        links.new(attr.outputs["Color"], base)


def sky_world():
    """A graded sky (bright horizon, blue zenith, dull ground) so that glass has something to reflect."""
    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    remap = nt.nodes.new("ShaderNodeMapRange")
    remap.inputs[1].default_value, remap.inputs[2].default_value = -1.0, 1.0
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], remap.inputs[0])
    nt.links.new(remap.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0.20, 0.21, 0.20, 1)
    e[1].position, e[1].color = 1.0, (0.16, 0.36, 0.78, 1)
    for pos, col in ((0.46, (0.30, 0.31, 0.29, 1)), (0.505, (0.86, 0.90, 0.95, 1)), (0.62, (0.50, 0.68, 0.92, 1))):
        el = ramp.color_ramp.elements.new(pos)
        el.color = col
    bg.inputs[1].default_value = 1.0
    return world


def main():
    a = parse()
    ce, cn = (float(v) for v in a.center.split(","))
    out_root = ROOT / "output" / f"buildings_{a.district}"
    tiles_dir = ROOT / a.tiles_dir if a.tiles_dir else out_root / "tiles"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except TypeError:
            pass
    w, h = (int(v) for v in a.size.split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.view_settings.view_transform = "Standard"
    scene.world = sky_world()
    try:
        scene.eevee.use_raytracing = True
    except AttributeError:
        pass
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.2
    sun.data.angle = math.radians(1.0)
    sun.rotation_euler = (math.radians(54), 0, math.radians(-150))
    scene.collection.objects.link(sun)

    loaded = 0
    for lod, names in ((0, a.tiles), (1, a.context)):
        for tid in [t for t in names.split(",") if t]:
            path = tiles_dir / f"lod{lod}" / f"{tid}.glb"
            if not path.exists():
                path = out_root / "tiles" / f"lod{lod}" / f"{tid}.glb"
            if path.exists():
                for o in import_glb(path):
                    if o.type == "MESH":
                        for m in o.data.materials:
                            vertex_colours(m)
                loaded += 1
    for dx in (-2000, 0, 2000):
        for dn in (-2000, 0, 2000):
            tid = f"E{int((ce + dx) // 2000 * 2)}_N{int((cn + dn) // 2000 * 2)}"
            for path in (ROOT / "output" / "glb" / "lod1" / f"{tid}.glb", ROOT / "output" / "glb" / "water" / f"{tid}.glb",
                         ROOT / "output" / "roads" / "glb" / "lod1" / f"{tid}.glb"):
                if path.exists():
                    for o in import_glb(path):
                        if o.type == "MESH" and o.data.color_attributes:
                            for m in o.data.materials:
                                vertex_colours(m)
    print("building tiles loaded:", loaded)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.sensor_fit = "VERTICAL"
    cam.data.clip_start, cam.data.clip_end = 1.0, 60000
    scene.collection.objects.link(cam)
    scene.camera = cam
    x, y, zg, H = ce - E0, cn - N0, a.ground, a.height
    span = a.width or max(60.0, 0.3 * H)
    far = max(H, span) * 1.45 + span
    views = {  # name: (bearing offset from the front, distance, camera height, look-at height, field of view)
        "front": (0, far, 0.42 * H, 0.50 * H, 45), "side": (90, far, 0.42 * H, 0.50 * H, 45),
        "back": (180, far, 0.42 * H, 0.50 * H, 45), "oblique": (45, far, 0.50 * H, 0.50 * H, 45),
        "oblique2": (-135, far, 0.50 * H, 0.50 * H, 45), "oblique_r": (-45, far, 0.50 * H, 0.50 * H, 45),
        "street": (-40, 0.85 * far, 4.0, 0.52 * H, 62), "crown": (-35, 0.5 * far, 0.80 * H, 0.93 * H, 30),
        "aerial": (30, 0.9 * far, 1.25 * H + 60, 0.45 * H, 45),
        "top": (20, 0.55 * span + 40, H + 0.6 * span + 30, 0.92 * H, 50),
        "close": (25, 0.42 * span + 26, min(0.5 * H, 0.75 * span), min(0.5 * H, 0.75 * span) + 4, 50),
        "base": (15, 0.75 * span + 45, 9.0, min(0.12 * H, 14.0) + 6, 55),
        "skyline": (10, 5.0 * far, 0.10 * H + 30, 0.42 * H, 28),
    }
    out = out_root / "landmarks" / a.key
    out.mkdir(parents=True, exist_ok=True)
    wanted = a.views.split(",") if a.views else list(views)
    for name in wanted:
        off, dist, ch, lh, fov = views[name]
        b = math.radians(a.front + off)
        cam.data.angle = math.radians(fov)
        cam.data.clip_start = max(1.0, 0.2 * dist)             # depth precision for the distant views
        cam.location = (x + dist * math.sin(b), y + dist * math.cos(b), zg + ch)
        aim = mathutils.Vector((x, y, zg + lh))
        cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out / f"{a.tag}_{name}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", scene.render.filepath)


if __name__ == "__main__":
    main()
