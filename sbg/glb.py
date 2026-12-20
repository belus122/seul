"""GLB writer for building tiles: one primitive per material, shared external textures, feature ids.

Input arrays are in the tile-local building frame (x east, y north, z up). Output is the web world frame
(x east, y up, z south) relative to the node translation (the tile's south-west corner), so the same file lands
in place in three.js and in Blender.

Attributes: POSITION float32, NORMAL int8 normalised, TEXCOORD_0 float32 (textured materials only),
COLOR_0 uint8 normalised RGBA (linear; multiplied with the texture), _FEATURE_ID uint16 (index into
extras.features, the tile's list of building ids).
Textures are referenced by relative URI and never embedded: every tile shares one copy.
"""
import json
import struct

import numpy as np

PLAIN = {"plain": dict(rough=0.8, metal=0.0), "far": dict(rough=0.85, metal=0.0)}


def material_table(tex_info):
    """{material name: {texture, roughness, metalness}} for the manifest and the writer."""
    out = {name: {"texture": None, "roughness": m["rough"], "metalness": m["metal"]} for name, m in PLAIN.items()}
    for name, info in tex_info.items():
        out[name] = {"texture": name, "roughness": info.get("rough", 0.85), "metalness": info.get("metal", 0.0)}
    return out


def write(path, arrays, origin, materials, tex_prefix, name, extras):
    """arrays: Soup.arrays(). origin: (x, y) of the tile corner in the Blender frame (E - E0, N - N0).
    Returns (triangles, bytes)."""
    views, accessors, prims, binary = [], [], [], bytearray()

    def push(data, target, stride=None):
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), "target": target}
        if stride:
            view["byteStride"] = stride
        views.append(view)
        binary.extend(data)
        binary.extend(b"\0" * (-len(data) % 4))
        return len(views) - 1

    used = sorted(arrays)
    textures = sorted({materials[m]["texture"] for m in used if materials[m]["texture"]})
    tex_index = {t: i for i, t in enumerate(textures)}
    mats, triangles = [], 0
    for mat in used:
        P, N, UV, C, F, T = arrays[mat]
        if not len(T):
            continue
        w = np.column_stack([P[:, 0], P[:, 2], -P[:, 1]]).astype(np.float32)
        nq = np.zeros((len(N), 4), np.int8)
        nq[:, :3] = np.round(np.clip(np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]), -1, 1) * 127)
        attrs = {}
        accessors.append({"bufferView": push(w.tobytes(), 34962), "componentType": 5126, "count": len(w), "type": "VEC3",
                          "min": w.min(0).tolist(), "max": w.max(0).tolist()})
        attrs["POSITION"] = len(accessors) - 1
        accessors.append({"bufferView": push(nq.tobytes(), 34962, 4), "componentType": 5120, "normalized": True,
                          "count": len(nq), "type": "VEC3"})
        attrs["NORMAL"] = len(accessors) - 1
        info = materials[mat]
        if info["texture"]:
            accessors.append({"bufferView": push(np.ascontiguousarray(UV, np.float32).tobytes(), 34962),
                              "componentType": 5126, "count": len(UV), "type": "VEC2"})
            attrs["TEXCOORD_0"] = len(accessors) - 1
        cq = np.full((len(C), 4), 255, np.uint8)
        cq[:, :3] = np.round(np.clip(C, 0, 1) * 255)
        accessors.append({"bufferView": push(cq.tobytes(), 34962), "componentType": 5121, "normalized": True,
                          "count": len(cq), "type": "VEC4"})
        attrs["COLOR_0"] = len(accessors) - 1
        fid = np.zeros((len(F), 2), np.uint16)
        fid[:, 0] = F
        accessors.append({"bufferView": push(fid.tobytes(), 34962, 4), "componentType": 5123, "count": len(F), "type": "SCALAR"})
        attrs["_FEATURE_ID"] = len(accessors) - 1
        idx = T.astype(np.uint16 if len(w) <= 65535 else np.uint32).ravel()
        accessors.append({"bufferView": push(idx.tobytes(), 34963), "componentType": 5123 if idx.dtype == np.uint16 else 5125,
                          "count": int(idx.size), "type": "SCALAR"})
        m = {"name": "BLD_" + mat, "pbrMetallicRoughness": {"metallicFactor": info["metalness"], "roughnessFactor": info["roughness"],
                                                             "baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}
        if info["texture"]:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_index[info["texture"]]}
        mats.append(m)
        prims.append({"attributes": attrs, "indices": len(accessors) - 1, "material": len(mats) - 1, "mode": 4})
        triangles += len(T)
    if not prims:
        return 0, 0
    ox, oy = origin
    doc = {
        "asset": {"version": "2.0", "generator": "SEOUL BUILDING GENESIS"},
        "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0, "translation": [float(ox), 0.0, float(-oy)], "extras": extras}],
        "meshes": [{"name": name, "primitives": prims}],
        "materials": mats, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}],
    }
    if textures:
        doc["images"] = [{"uri": f"{tex_prefix}{t}.jpg"} for t in textures]
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        doc["textures"] = [{"sampler": 0, "source": i} for i in range(len(textures))]
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))
    return triangles, total
