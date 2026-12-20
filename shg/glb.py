"""GLB writer for heritage geometry: one primitive per material, shared external textures, feature ids.

Input chunks are in the Blender frame relative to the world origin (shg.mesh). Output is the web world frame
(x east, y up, z south) relative to the node translation, so the same file lands in place in three.js and in
Blender (whose glTF importer maps world -> Blender).

Vertex attributes: POSITION float32, NORMAL int8 normalised (KHR_mesh_quantization), TEXCOORD_0 float32,
_FEATURE_ID uint16 (index into the node's extras.features: which building / wall / tomb a triangle belongs to).
Textures are referenced by relative URI (tex_prefix + '<name>_albedo.jpg'), not embedded, so every tile and every
site file shares one copy.
"""
import json
import struct
from collections import defaultdict

import numpy as np

from . import materials as MAT


def _normals(v, t):
    n = np.zeros_like(v)
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


def merge(chunks, tex_info, feature_index):
    """Chunks -> {material: (positions, normals, uvs, feature ids, triangles)} in the Blender frame."""
    by = defaultdict(list)
    for c in chunks:
        by[c.material].append(c)
    out = {}
    for mat, cs in by.items():
        su, sv = MAT.uv_scale(mat, tex_info)
        P, N, UV, F, T = [], [], [], [], []
        off = 0
        for c in cs:
            v, t, uv = c.v, c.t, c.uv
            if c.flat:
                v = v[t].reshape(-1, 3)
                uv = uv[t].reshape(-1, 2) if len(uv) == len(c.v) else uv
                t = np.arange(len(v)).reshape(-1, 3)
                fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
                fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                n = np.repeat(fn, 3, axis=0)
            else:
                n = _normals(v, t)
            P.append(v)
            N.append(n)
            UV.append(uv / [su, sv])
            F.append(np.full(len(v), feature_index[c.feature], np.uint16))
            T.append(t + off)
            off += len(v)
        out[mat] = (np.vstack(P), np.vstack(N), np.vstack(UV), np.concatenate(F), np.vstack(T))
    return out


def write(path, chunks, origin, tex_info, tex_prefix, name, extras, features):
    """origin: Blender-frame (x, y, z) that becomes the node translation. features: list of feature dicts whose
    order defines _FEATURE_ID; chunk.feature must be a key present in 'features' as features[i]['key']."""
    feature_index = {f["key"]: i for i, f in enumerate(features)}
    merged = merge(chunks, tex_info, feature_index)
    ox, oy, oz = origin
    views, accessors, prims, binary = [], [], [], bytearray()

    def push(data, target, stride=None):
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), "target": target}
        if stride:
            view["byteStride"] = stride
        views.append(view)
        binary.extend(data)
        binary.extend(b"\0" * (-len(data) % 4))
        return len(views) - 1

    used_tex = sorted({MAT.MATERIALS[m]["texture"] for m in merged if MAT.MATERIALS[m]["texture"]})
    images = []
    tex_index = {}
    for t in used_tex:
        tex_index[t] = (len(images), len(images) + 1)
        images += [{"uri": f"{tex_prefix}{t}_albedo.jpg"}, {"uri": f"{tex_prefix}{t}_normal.jpg"}]
    materials = []
    for mat, (P, N, UV, F, T) in sorted(merged.items()):
        w = np.column_stack([P[:, 0] - ox, P[:, 2] - oz, -(P[:, 1] - oy)]).astype(np.float32)
        nw = np.column_stack([N[:, 0], N[:, 2], -N[:, 1]])
        nq = np.zeros((len(nw), 4), np.int8)
        nq[:, :3] = np.round(np.clip(nw, -1, 1) * 127)
        attrs = {}
        accessors.append({"bufferView": push(w.tobytes(), 34962), "componentType": 5126, "count": len(w), "type": "VEC3",
                          "min": w.min(0).tolist(), "max": w.max(0).tolist()})
        attrs["POSITION"] = len(accessors) - 1
        accessors.append({"bufferView": push(nq.tobytes(), 34962, 4), "componentType": 5120, "normalized": True,
                          "count": len(nq), "type": "VEC3"})
        attrs["NORMAL"] = len(accessors) - 1
        uv = np.ascontiguousarray(UV, np.float32)
        accessors.append({"bufferView": push(uv.tobytes(), 34962), "componentType": 5126, "count": len(uv), "type": "VEC2"})
        attrs["TEXCOORD_0"] = len(accessors) - 1
        fid = np.zeros((len(F), 2), np.uint16)
        fid[:, 0] = F
        accessors.append({"bufferView": push(fid.tobytes(), 34962, 4), "componentType": 5123, "count": len(F), "type": "SCALAR"})
        attrs["_FEATURE_ID"] = len(accessors) - 1
        idx = T.astype(np.uint16 if len(w) <= 65535 else np.uint32).ravel()
        accessors.append({"bufferView": push(idx.tobytes(), 34963), "componentType": 5123 if idx.dtype == np.uint16 else 5125,
                          "count": int(idx.size), "type": "SCALAR"})
        materials.append(MAT.gltf_material(mat, tex_index, tex_info))
        prims.append({"attributes": attrs, "indices": len(accessors) - 1, "material": len(materials) - 1, "mode": 4})
    doc = {
        "asset": {"version": "2.0", "generator": "SEOUL HERITAGE GENESIS"},
        "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0, "translation": [float(ox), float(oz), float(-oy)],
                   "extras": dict(extras, features=[{k: v for k, v in f.items() if k != "key"} for f in features])}],
        "meshes": [{"name": name, "primitives": prims}],
        "materials": materials, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if images:
        doc["images"] = images
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        doc["textures"] = [{"sampler": 0, "source": i} for i in range(len(images))]
    text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(binary)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))
    return sum(int(len(m[4])) for m in merged.values())
