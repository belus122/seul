"""glTF 2.0 binary (GLB) writer / reader for terrain tiles. Pure NumPy.

Vertices are stored quantised (KHR_mesh_quantization, supported by three.js and
Blender) on ONE fixed lattice for every tile:

    horizontal  Q_XY  = 0.05 m     vertical  Q_H = 0.02 m  (heights from H_OFFSET)

Because the lattice is global, a vertex shared by two tiles is the same integers
in both files, so tile edges still match exactly after quantisation.

Mesh input is in the Blender frame, tile-local: x east, y north, z up, origin at
the tile's south-west corner. Output is the web world frame (x east, y up, z south).
"""
import json
import struct

import numpy as np

Q_XY, Q_H, H_OFFSET = 0.05, 0.02, -100.0
TERRAIN_MATERIAL = {"name": "TERRAIN_WEB", "pbrMetallicRoughness": {
    "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.95}}
WATER_MATERIAL = {"name": "WATER_SURFACE", "pbrMetallicRoughness": {
    "baseColorFactor": [0.045, 0.14, 0.21, 1], "metallicFactor": 0.0, "roughnessFactor": 0.18}}


def quantise(verts, tile_size):
    q = np.empty((len(verts), 3), np.float64)
    q[:, 0] = verts[:, 0] / Q_XY
    q[:, 1] = (verts[:, 2] - H_OFFSET) / Q_H
    q[:, 2] = (tile_size - verts[:, 1]) / Q_XY
    q = np.round(q)
    if q.min() < 0 or q.max() > 65535:
        raise ValueError("vertex outside the quantisation range")
    return q.astype(np.uint16)


def write(path, name, verts, tris, normals, colors, world_nw, tile_size, material, extras=None):
    """colors: (n, 4) linear float or None. world_nw: (x, z) world position of the tile's NORTH-west corner."""
    n = len(verts)
    pos = np.zeros((n, 4), np.uint16)
    pos[:, :3] = quantise(verts, tile_size)
    nrm = np.zeros((n, 4), np.int8)
    nrm[:, :3] = np.round(np.stack([normals[:, 0], normals[:, 2], -normals[:, 1]], -1) * 127.0)
    idx = tris.astype(np.uint16 if n <= 65535 else np.uint32).ravel()
    blobs = [(pos.tobytes(), 34962, 8), (nrm.tobytes(), 34962, 4)]
    accessors = [
        {"bufferView": 0, "componentType": 5123, "count": n, "type": "VEC3",
         "min": pos[:, :3].min(0).tolist(), "max": pos[:, :3].max(0).tolist()},
        {"bufferView": 1, "componentType": 5120, "normalized": True, "count": n, "type": "VEC3"}]
    attributes = {"POSITION": 0, "NORMAL": 1}
    if colors is not None:
        col = np.round(np.clip(colors, 0.0, 1.0) * 65535.0).astype(np.uint16)
        blobs.append((col.tobytes(), 34962, 8))
        accessors.append({"bufferView": 2, "componentType": 5123, "normalized": True, "count": n, "type": "VEC4"})
        attributes["COLOR_0"] = 2
    blobs.append((idx.tobytes(), 34963, None))
    accessors.append({"bufferView": len(blobs) - 1, "componentType": 5123 if idx.dtype == np.uint16 else 5125,
                      "count": int(idx.size), "type": "SCALAR"})

    views, binary = [], b""
    for data, target, stride in blobs:
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), "target": target}
        if stride:
            view["byteStride"] = stride
        views.append(view)
        binary += data + b"\0" * (-len(data) % 4)
    doc = {
        "asset": {"version": "2.0", "generator": "SEOUL TERRAIN GENESIS"},
        "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0, "translation": [float(world_nw[0]), H_OFFSET, float(world_nw[1])],
                   "scale": [Q_XY, Q_H, Q_XY], "extras": extras or {}}],
        "meshes": [{"name": name, "primitives": [{"attributes": attributes, "indices": len(accessors) - 1,
                                                   "material": 0, "mode": 4}]}],
        "materials": [material], "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return total


def read(path):
    """Decode a tile written by write(): world-frame positions (n, 3) float64, triangles, node extras."""
    raw = open(path, "rb").read()
    magic, version, total = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2 or total != len(raw):
        raise ValueError(f"{path}: not a valid GLB container")
    json_len = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20:20 + json_len])
    binary = raw[20 + json_len + 8:]

    def view(i):
        acc = doc["accessors"][i]
        bv = doc["bufferViews"][acc["bufferView"]]
        return acc, bv, bv.get("byteOffset", 0)
    node = doc["nodes"][0]
    prim = doc["meshes"][0]["primitives"][0]
    acc, bv, off = view(prim["attributes"]["POSITION"])
    q = np.frombuffer(binary, np.uint16, acc["count"] * 4, off).reshape(-1, 4)[:, :3]
    world = q * np.array(node["scale"]) + np.array(node["translation"])
    acc, bv, off = view(prim["indices"])
    idx = np.frombuffer(binary, np.uint16 if acc["componentType"] == 5123 else np.uint32, acc["count"], off)
    return world, idx.reshape(-1, 3).astype(np.int64), node.get("extras", {}), q


def write_primitives(path, name, prims, translation, extras=None):
    """General GLB: several primitives with float32 positions (no quantisation), for the road tiles.

    prims: [dict(positions (n,3) float32, normals (n,3), colors (n,4) linear or None, uv (n,2) or None,
                 tris (k,3), material glTF dict)].  translation: node translation in the world frame.
    """
    views, accessors, materials, primitives, binary = [], [], [], [], b""

    def push(data, target, stride=None):
        nonlocal binary
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), "target": target}
        if stride:
            view["byteStride"] = stride
        views.append(view)
        binary += data + b"\0" * (-len(data) % 4)
        return len(views) - 1

    for p in prims:
        n = len(p["positions"])
        pos = np.ascontiguousarray(p["positions"], np.float32)
        nrm = np.zeros((n, 4), np.int8)
        nrm[:, :3] = np.round(np.clip(p["normals"], -1, 1) * 127.0)
        attributes = {}
        accessors.append({"bufferView": push(pos.tobytes(), 34962), "componentType": 5126, "count": n, "type": "VEC3",
                          "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
        attributes["POSITION"] = len(accessors) - 1
        accessors.append({"bufferView": push(nrm.tobytes(), 34962, 4), "componentType": 5120, "normalized": True,
                          "count": n, "type": "VEC3"})
        attributes["NORMAL"] = len(accessors) - 1
        if p.get("colors") is not None:
            col = np.round(np.clip(p["colors"], 0.0, 1.0) * 65535.0).astype(np.uint16)
            accessors.append({"bufferView": push(col.tobytes(), 34962, 8), "componentType": 5123, "normalized": True,
                              "count": n, "type": "VEC4"})
            attributes["COLOR_0"] = len(accessors) - 1
        if p.get("uv") is not None:
            uv = np.ascontiguousarray(p["uv"], np.float32)
            accessors.append({"bufferView": push(uv.tobytes(), 34962), "componentType": 5126, "count": n, "type": "VEC2"})
            attributes["TEXCOORD_0"] = len(accessors) - 1
        idx = np.asarray(p["tris"]).astype(np.uint16 if n <= 65535 else np.uint32).ravel()
        accessors.append({"bufferView": push(idx.tobytes(), 34963), "componentType": 5123 if idx.dtype == np.uint16 else 5125,
                          "count": int(idx.size), "type": "SCALAR"})
        materials.append(p["material"])
        primitives.append({"attributes": attributes, "indices": len(accessors) - 1, "material": len(materials) - 1, "mode": 4})
    doc = {
        "asset": {"version": "2.0", "generator": "SEOUL ROAD GENESIS"},
        "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0, "translation": [float(x) for x in translation], "extras": extras or {}}],
        "meshes": [{"name": name, "primitives": primitives}],
        "materials": materials, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return total
