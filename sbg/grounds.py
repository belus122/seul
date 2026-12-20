"""Trees around the buildings: apartment-complex and park planting, street trees, mapped trees.

Used only when the district configuration has a "trees" block and a "grounds" file (OSM land use, parks, parking,
trees). The trees go into the building tiles (lod0: trunk + crown, lod1: crown only, far: none) as one extra
feature '<prefix>-TREES' that has no database record.

What is data and what is not:
    mapped    OSM natural=tree nodes and natural=tree_row lines: the positions are mapped
    complex   inside mapped outlines of named residential complexes (landuse=residential + name), parks, gardens,
              grass and small woods: the OUTLINE is mapped, the tree positions are a jittered grid (generic planting)
    street    on the road model's sidewalks, in the strip behind the kerb, about one every 8 m: generic; the
              sidewalks themselves are the road model's assumption
Species, height and crown size are generic and seeded by position. No tree stands on a modelled carriageway, in a
mapped car park or sports pitch, or within 2.5 m of a building footprint.
"""
import json

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from scipy.spatial import cKDTree

from stg.config import ROOT

from . import roads, sources
from .config import B, TILE
from .terrain import Ground

CELL = 1.0
GREENS = np.array([(0.20, 0.36, 0.16), (0.24, 0.40, 0.18), (0.17, 0.32, 0.17), (0.28, 0.42, 0.17), (0.22, 0.38, 0.22),
                   (0.33, 0.43, 0.18)])
CONIFER = np.array([(0.12, 0.26, 0.16), (0.15, 0.29, 0.18)])
PLANT_LANDUSE = {"grass", "village_green", "recreation_ground", "meadow", "religious", "cemetery"}
PLANT_LEISURE = {"park", "garden"}


def _geometry(el):
    if el["type"] == "way":
        g = el.get("geometry") or []
        if len(g) < 2:
            return None
        xy = sources._ring(g)
        if len(xy) >= 4 and np.allclose(xy[0], xy[-1], atol=1e-6):
            return sources._largest_polygon(shapely.Polygon(xy))
        return shapely.LineString(xy)
    if el["type"] == "relation":
        return sources._largest_polygon(sources._relation_polygon(el))
    return None


class Planter:
    def __init__(self, building_polys):
        cfg = B["trees"]
        self.cfg = cfg
        data = json.loads((ROOT / B["grounds"]["file"]).read_text(encoding="utf-8"))
        plant, sparse, block, rows, nodes = [], [], [], [], []
        for el in data["elements"]:
            t = el.get("tags", {})
            if el["type"] == "node":
                if t.get("natural") == "tree":
                    nodes.append((el["lon"], el["lat"]))
                continue
            g = _geometry(el)
            if g is None:
                continue
            if g.geom_type == "LineString":
                if t.get("natural") == "tree_row":
                    rows.append(g)
                continue
            if t.get("amenity") == "parking" or t.get("leisure") in ("pitch", "playground", "golf_course") \
                    or t.get("landuse") in ("construction", "railway"):
                block.append(g)
            elif t.get("landuse") == "residential" and t.get("name"):
                plant.append(g)                              # a named residential complex: its grounds are planted
            elif t.get("leisure") in PLANT_LEISURE or t.get("landuse") in PLANT_LANDUSE:
                sparse.append(g)
            elif (t.get("natural") == "wood" or t.get("landuse") == "forest") and g.area <= cfg["max_wood_m2"]:
                sparse.append(g)                             # small urban woods; mountain forest is left to the terrain colour
        for x, y, r in cfg.get("keep_clear", []):            # optional (금천구): circles [E, N, radius] with no planting
            block.append(shapely.Point(x, y).buffer(r))      # (a pond, a monument, a temple courtyard inside a mapped wood)
        self.plant, self.sparse, self.block, self.row_lines = plant, sparse, block, rows
        self.trees = {k: shapely.STRtree(v) for k, v in (("plant", plant), ("sparse", sparse), ("block", block), ("rows", rows))}
        if nodes:
            e, n = sources._to_tm.transform([p[0] for p in nodes], [p[1] for p in nodes])
            self.nodes = np.column_stack([e, n])
        else:
            self.nodes = np.zeros((0, 2))
        self.buildings = np.asarray(building_polys, dtype=object)
        self.btree = shapely.STRtree(self.buildings)
        self.occ = roads.Occupancy()
        self.ground = Ground()

    def _mask(self, polys, tree, box, tr, shape, buffer=0.0):
        hit = tree.query(box, predicate="intersects") if len(polys) else []
        if not len(hit):
            return np.zeros(shape, bool)
        geoms = [polys[int(k)] if not buffer else polys[int(k)].buffer(buffer) for k in hit]
        return features.rasterize([(g, 1) for g in geoms], out_shape=shape, transform=tr, fill=0, dtype="uint8").astype(bool)

    def positions(self, e, n):
        """Trees of the tile whose south-west corner is (e, n): array (k, 3) of easting, northing, kind
        (0 mapped, 1 complex / park, 2 street)."""
        cfg = self.cfg
        m = int(TILE / CELL)
        box = shapely.box(e, n, e + TILE, n + TILE)
        tr = from_origin(e, n + TILE, CELL, CELL)
        rng = np.random.default_rng(int(e) * 100003 + int(n))
        near_building = self._mask(self.buildings, self.btree, box, tr, (m, m), buffer=2.5)
        blocked = near_building | self._mask(self.block, self.trees["block"], box, tr, (m, m))
        # road model: 0.5 m cells, rows counted south from northing 0 (see roads.Occupancy.window)
        c0, r0 = int(round(e / roads.CELL)), int(round(-(n + TILE) / roads.CELL))
        k = int(TILE / roads.CELL)
        pad = 6
        car, walk = self.occ.window(c0 - pad, r0 - pad, c0 + k + pad, r0 + k + pad)
        road_1m = (car | walk)[pad:-pad, pad:-pad].reshape(m, 2, m, 2).any(axis=(1, 3))
        out = []

        def sample(mask, spacing):
            """Jittered grid points that fall on the mask."""
            g = np.arange(spacing / 2, TILE, spacing)
            gx, gy = np.meshgrid(g, g)
            px = gx.ravel() + rng.uniform(-0.38, 0.38, gx.size) * spacing
            py = gy.ravel() + rng.uniform(-0.38, 0.38, gx.size) * spacing
            col = np.clip(px.astype(int), 0, m - 1)
            row = np.clip((TILE - py).astype(int), 0, m - 1)
            ok = mask[row, col]
            return np.column_stack([e + px[ok], n + py[ok]])

        free = ~blocked & ~ndimage.binary_dilation(road_1m, iterations=1)
        dense = self._mask(self.plant, self.trees["plant"], box, tr, (m, m)) & free
        if dense.any():
            p = sample(dense, cfg["complex_spacing_m"])
            out.append(np.column_stack([p, np.full(len(p), 1.0)]))
        thin = self._mask(self.sparse, self.trees["sparse"], box, tr, (m, m)) & free & ~dense
        if thin.any():
            p = sample(thin, cfg["park_spacing_m"])
            out.append(np.column_stack([p, np.full(len(p), 1.0)]))

        # street trees: the strip of sidewalk 0.5-1.5 m behind the kerb, one tree per bucket of the spacing
        if walk.any() and car.any():
            d = ndimage.distance_transform_edt(~car) * roads.CELL
            strip = (walk & (d >= 0.75) & (d <= 1.6))[pad:-pad, pad:-pad]
            rr, cc = np.nonzero(strip)
            if len(rr):
                x = e + (cc + 0.5) * roads.CELL
                y = n + TILE - (rr + 0.5) * roads.CELL
                col = np.clip(((x - e) / CELL).astype(int), 0, m - 1)
                row = np.clip(((n + TILE - y) / CELL).astype(int), 0, m - 1)
                ok = ~near_building[row, col]
                x, y = x[ok], y[ok]
                s = cfg["street_spacing_m"]
                bucket = np.floor(x / s).astype(np.int64) * 1000003 + np.floor(y / s).astype(np.int64)
                order = rng.permutation(len(x))
                _, first = np.unique(bucket[order], return_index=True)
                pick = order[first]
                pts = np.column_stack([x[pick], y[pick]])
                if len(pts) > 1:                             # neighbours in adjacent buckets closer than 0.7 spacing: one goes
                    pairs = cKDTree(pts).query_pairs(0.7 * s, output_type="ndarray")
                    drop = np.zeros(len(pts), bool)
                    for a, b in pairs:
                        if not drop[a] and not drop[b]:
                            drop[b] = True
                    pts = pts[~drop]
                out.append(np.column_stack([pts, np.full(len(pts), 2.0)]))

        # mapped trees
        if len(self.nodes):
            inside = (self.nodes[:, 0] >= e) & (self.nodes[:, 0] < e + TILE) & (self.nodes[:, 1] >= n) & (self.nodes[:, 1] < n + TILE)
            if inside.any():
                out.append(np.column_stack([self.nodes[inside], np.zeros(inside.sum())]))
        for kk in (self.trees["rows"].query(box, predicate="intersects") if len(self.row_lines) else []):
            line = self.row_lines[int(kk)]
            pts = np.array([line.interpolate(dd).coords[0] for dd in np.arange(0.0, line.length + 0.1, 7.0)])
            inside = (pts[:, 0] >= e) & (pts[:, 0] < e + TILE) & (pts[:, 1] >= n) & (pts[:, 1] < n + TILE)
            if inside.any():
                out.append(np.column_stack([pts[inside], np.zeros(inside.sum())]))
        if not out:
            return np.zeros((0, 3))
        pts = np.vstack(out)
        # nothing on a carriageway or inside a building, whatever the source
        col = np.clip(((pts[:, 0] - e) / CELL).astype(int), 0, m - 1)
        row = np.clip(((n + TILE - pts[:, 1]) / CELL).astype(int), 0, m - 1)
        car_1m = car[pad:-pad, pad:-pad].reshape(m, 2, m, 2).any(axis=(1, 3))
        return pts[~car_1m[row, col] & ~near_building[row, col]]

    def rows(self, e, n):
        """Trees of tile (e, n) as float32 rows for the web / Blender instancer, in the WEB world frame:
        x, y (base height), z, height, crown radius, colour index (0-5 broadleaf greens, 6-7 conifer), spin (rad),
        kind (0 mapped, 1 planted, 2 street). Species, size and colour are generic, seeded by the tile."""
        from stg.config import E0, N0
        pts = self.positions(e, n)
        k = len(pts)
        if not k:
            return np.zeros((0, 8), np.float32)
        rng = np.random.default_rng(int(e) * 7919 + int(n) + 17)
        ground = self.ground.at(pts[:, 0], pts[:, 1]) - 0.25
        street = pts[:, 2] == 2
        height = np.where(street, rng.uniform(6.0, 9.5, k), rng.uniform(5.0, 12.0, k))
        conifer = (rng.random(k) < 0.14) & ~street
        radius = np.where(conifer, height * rng.uniform(0.16, 0.22, k), height * rng.uniform(0.26, 0.36, k))
        colour = np.where(conifer, len(GREENS) + rng.integers(len(CONIFER), size=k), rng.integers(len(GREENS), size=k))
        return np.column_stack([pts[:, 0] - E0, ground, -(pts[:, 1] - N0), height, radius, colour,
                                rng.uniform(0, 2 * np.pi, k), pts[:, 2]]).astype(np.float32)


PALETTE = [list(map(float, c)) for c in np.vstack([GREENS, CONIFER])]
FIELDS = ["x", "y", "z", "height", "crown_radius", "colour_index", "spin", "kind"]
