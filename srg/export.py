"""Tile export: mesh pieces -> one compact array set per terrain tile and LOD.

Pieces are flushed to disk in batches while the network is being assembled, so the
whole of Seoul never has to sit in memory at once. Triangles go to the tile that
contains their centroid; tile ids are the terrain's, so roads and terrain stream together.
"""
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from stg.config import CFG, TILE_SIZE
from stg.tiling import tile_id

from .palette import M

LODS = (0, 1, 2)
CITY_MARGIN_M = 12.0     # roads are cut where they leave the city, a little outside the terrain's edge
PAVEMENT = [M["asphalt"], M["asphalt_tunnel"]]


def city_mask(xy):
    """True for points inside Seoul (+ margin). The terrain ends at the city boundary, so the roads do too."""
    import shapely
    from stg import vector
    city = vector.seoul_boundary().buffer(CITY_MARGIN_M)
    shapely.prepare(city)
    return shapely.contains_xy(city, xy[:, 0], xy[:, 1])


class TileWriter:
    def __init__(self, tmp_dir):
        self.tmp = Path(tmp_dir)
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        self.parts = defaultdict(list)       # (tile key, lod) -> [part file]
        self.instances = defaultdict(list)   # tile key -> [[kind, x, y, z, yaw]]
        self.batch = 0
        self.ext = CFG["master_extent"]
        self.removed = defaultdict(int)      # faces dropped while flushing (reported in the build report)

    def _key(self, e, n):
        return (np.floor((e - self.ext["e_min"]) / TILE_SIZE).astype(int), np.floor((n - self.ext["n_min"]) / TILE_SIZE).astype(int))

    def flush(self, builder):
        keep = city_mask(np.array([[i[1], i[2]] for i in builder.instances])) if builder.instances else []
        for (kind, x, y, z, yaw), ok in zip(builder.instances, keep):
            if not ok:
                continue
            tx, ty = self._key(np.array(x), np.array(y))
            self.instances[(int(tx), int(ty))].append([kind, round(x, 2), round(y, 2), round(z, 2), round(yaw, 3)])
        builder.instances.clear()
        if not builder.chunks:
            return
        offs = np.cumsum([0] + [len(c[4]) for c in builder.chunks])
        V = np.vstack([c[4] for c in builder.chunks])
        UV = np.vstack([c[6] for c in builder.chunks])
        T = np.vstack([c[5] + o for c, o in zip(builder.chunks, offs[:-1])])
        count = [len(c[5]) for c in builder.chunks]
        coll, mat, lod_max, lod_min = (np.repeat(np.array([c[k] for c in builder.chunks], np.int16), count) for k in (0, 1, 2, 3))
        builder.chunks.clear()
        # clean faces: zero-area slivers (a swept profile turning a tight corner) and pavement folded over itself
        # on the inside of a very tight curve (the fold lies on top of pavement that is already there)
        p = V[T]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area = np.linalg.norm(normal, axis=1) / 2
        folded = np.isin(mat, PAVEMENT) & (normal[:, 2] < 0)
        good = (area >= 1e-6) & ~folded
        self.removed["degenerate"] += int((area < 1e-6).sum())
        self.removed["folded_pavement"] += int((folded & (area >= 1e-6)).sum())
        T, coll, mat, lod_max, lod_min = T[good], coll[good], mat[good], lod_max[good], lod_min[good]
        centroid = V[T].mean(axis=1)
        inside = city_mask(centroid[:, :2])
        T, coll, mat, lod_max, lod_min, centroid = T[inside], coll[inside], mat[inside], lod_max[inside], lod_min[inside], centroid[inside]
        if not len(T):
            self.batch += 1
            return
        tx, ty = self._key(centroid[:, 0], centroid[:, 1])
        tile = tx * 1000 + ty
        for lod in LODS:
            sel = np.flatnonzero((lod_min <= lod) & (lod <= lod_max))
            if not len(sel):
                continue
            order = sel[np.argsort(tile[sel], kind="stable")]
            keys, start = np.unique(tile[order], return_index=True)
            for key, a, c in zip(keys, start, list(start[1:]) + [len(order)]):
                tri = order[a:c]
                used, inverse = np.unique(T[tri], return_inverse=True)
                kx, ky = int(key // 1000), int(key % 1000)
                origin = np.array([self.ext["e_min"] + kx * TILE_SIZE, self.ext["n_min"] + ky * TILE_SIZE, 0.0])
                path = self.tmp / f"{kx}_{ky}_{lod}_{self.batch}.npz"
                np.savez(path, v=(V[used] - origin).astype(np.float32), uv=UV[used],
                         t=inverse.reshape(-1, 3).astype(np.int32), coll=coll[tri].astype(np.uint8), mat=mat[tri].astype(np.uint8))
                self.parts[(kx, ky, lod)].append(path)
        self.batch += 1

    def finish(self, out_dir, meta):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in list(out_dir.glob("*.npz")) + list(out_dir.glob("*.json")):
            old.unlink()
        tiles = defaultdict(dict)
        for (kx, ky, lod), files in sorted(self.parts.items()):
            data = []
            for f in files:
                with np.load(f) as part:
                    data.append({k: part[k] for k in part.files})
            offs = np.cumsum([0] + [len(d["v"]) for d in data])
            tid = tile_id(self.ext["e_min"] + kx * TILE_SIZE, self.ext["n_min"] + ky * TILE_SIZE)
            t = np.vstack([d["t"] + o for d, o in zip(data, offs[:-1])])
            np.savez_compressed(out_dir / f"{tid}_lod{lod}.npz", v=np.vstack([d["v"] for d in data]),
                                uv=np.vstack([d["uv"] for d in data]), t=t,
                                coll=np.concatenate([d["coll"] for d in data]), mat=np.concatenate([d["mat"] for d in data]))
            tiles[tid].update({"tx": kx, "ty": ky, "e_min": self.ext["e_min"] + kx * TILE_SIZE,
                               "n_min": self.ext["n_min"] + ky * TILE_SIZE, f"triangles_lod{lod}": int(len(t))})
        for (kx, ky), items in self.instances.items():
            tid = tile_id(self.ext["e_min"] + kx * TILE_SIZE, self.ext["n_min"] + ky * TILE_SIZE)
            tiles[tid].update({"tx": kx, "ty": ky, "e_min": self.ext["e_min"] + kx * TILE_SIZE,
                               "n_min": self.ext["n_min"] + ky * TILE_SIZE, "instances": len(items)})
            (out_dir / f"{tid}_instances.json").write_text(json.dumps(items, separators=(",", ":")), encoding="utf-8")
        index = dict(meta, tile_size_m=TILE_SIZE, lods=list(LODS), tiles=[dict(id=k, **v) for k, v in sorted(tiles.items())])
        (out_dir / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
        shutil.rmtree(self.tmp, ignore_errors=True)
        return index
