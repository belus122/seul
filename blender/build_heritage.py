"""Blender automation for the heritage layer: per-site GLBs -> one editable .blend + preview renders.

Run (no UI):
  blender -b --factory-startup --python blender/build_heritage.py                        every site
  blender -b --factory-startup --python blender/build_heritage.py -- --only gyeongbokgung,jongmyo
  blender -b --factory-startup --python blender/build_heritage.py -- --no-blend          renders only

Input is what scripts/build_heritage.py wrote (output/heritage/sites/*.glb + *.json, props/).
Collections: HERITAGE_<category>_<name> (A 궁궐 ... N 자연유산) / one collection per site, holding the site mesh
and its sculptures and trees as linked duplicates of the prototypes (HERITAGE_PROTOTYPES, hidden).
Every site object carries the registry record as custom properties (shg_*), and the text block
SHG_PROVENANCE summarises the sources. Frame: X = east, Y = north, Z = up, metres, world origin of the terrain.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import mathutils

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "heritage"
CAT = {"A": "PALACE", "B": "TOMB", "C": "FORTRESS", "D": "ANCIENT", "E": "RITUAL", "F": "MODERN", "G": "OTHER", "N": "NATURE"}
# code: (azimuth deg, distance m, elevation deg[, material to aim at]). Without a material the camera aims at the
# site's bounding-box centre; with one, at the cluster of that material nearest the official point (a tomb, not
# the forest in the middle of a large royal tomb park).
PREVIEWS = {
    "gyeongbokgung": (200, 330, 25), "changdeokgung": (220, 260, 28), "jongmyo": (210, 300, 30),
    "seonjeongneung": (150, 90, 30, "HER_tomb_stone"), "sungnyemun": (255, 75, 14, "HER_ashlar"), "heunginjimun": (230, 80, 22),
    "heonilleung": (180, 90, 30, "HER_tomb_stone"), "deoksugung": (200, 160, 25), "amsadong": (200, 160, 30),
    "seokchondong": (210, 110, 30, "HER_ashlar"), "hanyangdoseong": (200, 2600, 35),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None)
    p.add_argument("--no-blend", action="store_true")
    p.add_argument("--no-render", action="store_true")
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


def main():
    args = parse_args()
    only = set(args.only.split(",")) if args.only else None
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    reg = {r["id"]: r for r in json.loads((OUT / "registry.json").read_text(encoding="utf-8"))["items"]}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    root = bpy.data.collections.new("HERITAGE")
    scene.collection.children.link(root)
    protos_col = bpy.data.collections.new("HERITAGE_PROTOTYPES")
    root.children.link(protos_col)
    cats = {}
    # prototypes, imported once, hidden; sites use linked duplicates
    protos = {}
    for kind, files in man["props"].items():
        objs = import_glb(OUT / "props" / files["lod0"])
        move_to(objs, protos_col)
        meshes = [o for o in objs if o.type == "MESH"]
        if meshes:
            for o in meshes:
                o.matrix_world = mathutils.Matrix.Identity(4)
            protos[kind] = meshes
    protos_col.hide_render = True
    protos_col.hide_viewport = True
    summary = []
    for site in man["sites"]:
        if only and site["code"] not in only:
            continue
        cat = site["category"]
        if cat not in cats:
            cats[cat] = bpy.data.collections.new(f"HERITAGE_{cat}_{CAT.get(cat, cat)}")
            root.children.link(cats[cat])
        col = bpy.data.collections.new(f"{site['code']} {site['name']}")
        cats[cat].children.link(col)
        objs = import_glb(OUT / site["glb"])
        move_to(objs, col)
        rec = reg.get(site["id"], {})
        for o in objs:
            if o.type != "MESH" and o.type != "EMPTY":
                continue
            o["shg_id"] = site["id"]
            o["shg_name"] = site["name"]
            o["shg_category"] = cat
            o["shg_kind"] = site["kind"]
            for k in ("designation", "period", "era_text", "confidence", "state_note", "source"):
                if rec.get(k) is not None:
                    o[f"shg_{k}"] = str(rec[k])
            if rec.get("lonlat"):
                o["shg_lonlat"] = list(rec["lonlat"])
            o["shg_model_status"] = rec.get("model", {}).get("status", "")
        # sculptures and trees as linked duplicates (Blender frame: x east, y north, z up)
        sj = json.loads((OUT / "sites" / f"{site['code']}.json").read_text(encoding="utf-8"))
        ax, ay, az = site["anchor_world"][0], -site["anchor_world"][2], site["anchor_world"][1]
        inst_col = bpy.data.collections.new(f"{site['code']} props")
        col.children.link(inst_col)
        for kind, x, y, z, heading, scale in sj["instances"]:
            for proto in protos.get(kind, []):
                d = bpy.data.objects.new(f"{kind}", proto.data)
                d.location = (ax + x, ay + y, az + z)
                d.rotation_euler = (0, 0, heading - math.pi / 2)
                d.scale = (scale, scale, scale)
                inst_col.objects.link(d)
        summary.append(f"{site['code']}: {site['name']} ({cat}) triangles {site['triangles']}, features {site['features']}, "
                       f"instances {site['instances']}")
        print("  " + summary[-1])
    txt = bpy.data.texts.new("SHG_PROVENANCE")
    txt.write("SEOUL HERITAGE GENESIS\n"
              "Identity, names, periods, official points and descriptions: Korea Heritage Service open API.\n"
              "Footprints, boundaries, walls, tomb circles: OpenStreetMap (ODbL).\n"
              "Ground: master terrain of this project (Seoul 1:5,000 contours).\n"
              "Dimensions not stated by a source are estimates (see each object's sources in output/heritage/sites/*.json).\n\n"
              + "\n".join(summary))
    if not args.no_blend:
        (OUT / "blend").mkdir(exist_ok=True)
        bpy.ops.file.pack_all() if False else None
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "blend" / "seoul_heritage.blend"), relative_remap=True)
        print("saved", OUT / "blend" / "seoul_heritage.blend")
    if not args.no_render:
        render_previews(man, only)


def vertex_colour_material(mat):
    """Terrain tiles carry their surface colour as vertex colours: wire them to the base colour."""
    if mat.get("shg_vc") or not mat.use_nodes:
        return
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or bsdf.inputs["Base Color"].is_linked:
        mat["shg_vc"] = 1
        return
    attr = nodes.new("ShaderNodeVertexColor")
    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    mat["shg_vc"] = 1


def material_target(site, material, radius=40.0):
    """Centre of the faces of one material in a site's collection, taking only the cluster nearest the official point."""
    col = bpy.data.collections.get(f"{site['code']} {site['name']}") or next(
        (c for c in bpy.data.collections if c.name.startswith(site["code"] + " ") and not c.name.endswith(" props")), None)
    if col is None:
        return None
    pts = []
    for o in col.objects:
        if o.type != "MESH":
            continue
        slots = {i for i, m in enumerate(o.data.materials) if m and m.name.startswith(material)}
        if not slots:
            continue
        vs = {v for p in o.data.polygons if p.material_index in slots for v in p.vertices}
        pts += [o.matrix_world @ o.data.vertices[i].co for i in vs]
    if not pts:
        return None
    anchor = mathutils.Vector((site["anchor_world"][0], -site["anchor_world"][2]))
    first = min(pts, key=lambda q: (q.xy - anchor).length)
    group = [q for q in pts if (q - first).length < radius]
    return sum(group, mathutils.Vector()) / len(group)


def render_previews(man, only):
    scene = bpy.context.scene
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except TypeError:
            pass
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.74, 0.88, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.2
    sun.rotation_euler = (math.radians(52), 0, math.radians(-145))
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 35
    cam.data.clip_end = 20000
    scene.collection.objects.link(cam)
    scene.camera = cam
    (OUT / "preview").mkdir(exist_ok=True)
    terr_col = bpy.data.collections.new("TERRAIN_CONTEXT")
    scene.collection.children.link(terr_col)
    loaded = set()
    E0, N0 = man["origin"]["easting"], man["origin"]["northing"]
    for site in man["sites"]:
        if site["code"] not in PREVIEWS or (only and site["code"] not in only):
            continue
        az_deg, dist, el, aim = (PREVIEWS[site["code"]] + (None,))[:4]
        x0, z0, x1, z1 = site["bbox_world"]
        # terrain tiles (2 km) under the site and around the camera target, for context
        for wx in (x0 - 300, (x0 + x1) / 2, x1 + 300):
            for wz in (z0 - 300, (z0 + z1) / 2, z1 + 300):
                e, n = E0 + wx, N0 - wz
                tid = f"E{int(e // 2000 * 2)}_N{int(n // 2000 * 2)}"
                path = ROOT / "output" / "glb" / "lod0" / f"{tid}.glb"
                if tid not in loaded and path.exists():
                    objs = import_glb(path)
                    wpath = ROOT / "output" / "glb" / "water" / f"{tid}.glb"
                    if wpath.exists():
                        objs += import_glb(wpath)
                    for o in objs:
                        if o.type == "MESH" and o.data.color_attributes and o.data.materials:
                            vertex_colour_material(o.data.materials[0])
                    move_to(objs, terr_col)
                    loaded.add(tid)
        # aim at the ground under the site centre; keep the camera clear of the terrain, trees and buildings below it
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()

        def surface_z(x, y):
            hit, loc, *_ = scene.ray_cast(depsgraph, (x, y, 5000.0), (0.0, 0.0, -1.0))
            return loc.z if hit else None

        cx, cy = (x0 + x1) / 2, -(z0 + z1) / 2
        target = material_target(site, aim) if aim else None
        ctr = target if target is not None else mathutils.Vector((cx, cy, surface_z(cx, cy) or site["anchor_world"][1]))
        cam.location = ctr + mathutils.Vector((math.cos(math.radians(az_deg)) * math.cos(math.radians(el)) * dist,
                                               math.sin(math.radians(az_deg)) * math.cos(math.radians(el)) * dist,
                                               math.sin(math.radians(el)) * dist))
        below = surface_z(cam.location.x, cam.location.y)
        if below is not None and cam.location.z < below + 25:
            print(f"  camera raised {below + 25 - cam.location.z:.1f} m above the surface at {site['code']}")
            cam.location.z = below + 25
        cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(OUT / "preview" / f"{site['code']}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", scene.render.filepath)


if __name__ == "__main__":
    main()
