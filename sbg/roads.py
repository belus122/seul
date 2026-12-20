"""Road occupancy from the road model's own tile meshes (data/roads/tiles/<tile>_lod0.npz), as 0.5 m rasters.

Three layers per 2 km road tile:
    carriageway  asphalt at ground level (main roads, ramps, junction areas)
    sidewalk     sidewalk surfaces at ground level
    deck_z       underside-relevant height of elevated roads and bridges (NaN where there is none); a building
                 under a deck is only a conflict if it reaches the deck, so the height is kept, not just a flag
Tunnels and underpasses are below ground and are not occupancy.
"""
import numpy as np
import shapely
from rasterio import features
from rasterio.transform import from_origin

from srg import palette
from stg.config import ROOT, TILE_SIZE

from .config import ROAD_MASKS

CELL = 0.5
N = int(TILE_SIZE / CELL)
ROADS = ROOT / "data" / "roads" / "tiles"
CACHE = ROAD_MASKS
_GROUND = [palette.C[c] for c in ("ROAD_MAIN", "ROAD_RAMP", "ROAD_INTERCHANGE")]
_DECK = [palette.C[c] for c in ("ROAD_ELEVATED", "ROAD_BRIDGE")]
_ASPHALT, _SIDEWALK = palette.M["asphalt"], palette.M["sidewalk"]


def road_tile_id(e, n):
    return f"E{int(e // 1000):d}_N{int(n // 1000):d}"


def _raster(tris_xy, values=None):
    if not len(tris_xy):
        return None
    polys = shapely.polygons(tris_xy)
    ok = shapely.area(polys) > 1e-6
    transform = from_origin(0.0, TILE_SIZE, CELL, CELL)
    if values is None:
        return features.rasterize(((g, 1) for g in polys[ok]), out_shape=(N, N), transform=transform, fill=0,
                                  dtype="uint8")
    order = np.argsort(values[ok])                 # later shapes overwrite: the highest deck wins
    return features.rasterize(((g, float(v)) for g, v in zip(polys[ok][order], values[ok][order])),
                              out_shape=(N, N), transform=transform, fill=np.nan, dtype="float32")


def build_mask(tile):
    """Rasterise one road tile (id like 'E202_N544'); returns the cache path or None if the tile has no roads."""
    if not (ROADS / "index.json").exists():
        # a road build removes the tiles and writes index.json last: without it a missing tile does not mean
        # "no roads here", and every overlap would silently read as clear
        raise RuntimeError(f"{ROADS} has no index.json: the road tiles are being rebuilt. Run again when the road build has finished.")
    src = ROADS / f"{tile}_lod0.npz"
    if not src.exists():
        return None
    out = CACHE / f"{tile}.npz"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    d = np.load(src)
    v, t, coll, mat = d["v"].astype(np.float64), d["t"], d["coll"], d["mat"]
    xy = v[:, :2][t]                               # (n, 3, 2) tile-local metres, y north
    ground = np.isin(coll, _GROUND)
    car = _raster(xy[ground & (mat == _ASPHALT)])
    walk = _raster(xy[mat == _SIDEWALK])           # sidewalks are filed under ROAD_ACCESSORIES
    deck = np.isin(coll, _DECK) & (mat == _ASPHALT)
    deck_z = _raster(xy[deck], v[:, 2][t][deck].min(axis=1))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, carriageway=car if car is not None else np.zeros((N, N), np.uint8),
                        sidewalk=walk if walk is not None else np.zeros((N, N), np.uint8),
                        deck_z=deck_z if deck_z is not None else np.full((N, N), np.nan, np.float32))
    return out


class Occupancy:
    """Overlap of footprints with the road layers. Masks are loaded per road tile on demand."""

    def __init__(self):
        self._tiles = {}

    def _tile(self, tid):
        if tid not in self._tiles:
            path = build_mask(tid)
            self._tiles[tid] = dict(np.load(path)) if path else None
            if len(self._tiles) > 12:
                self._tiles.pop(next(iter(self._tiles)))
        return self._tiles[tid]

    def window(self, c0, r0, c1, r1):
        """(carriageway, sidewalk) boolean arrays for a block of global 0.5 m cells: columns c0..c1 count east
        from easting 0, rows r0..r1 count SOUTH from northing 0 (row = -northing / CELL). Tiles without roads
        are empty."""
        car = np.zeros((r1 - r0, c1 - c0), bool)
        walk = np.zeros_like(car)
        e0, e1, n0, n1 = c0 * CELL, c1 * CELL, -r1 * CELL, -r0 * CELL
        for te in np.arange(e0 // TILE_SIZE, (e1 - 1e-9) // TILE_SIZE + 1) * TILE_SIZE:
            for tn in np.arange(n0 // TILE_SIZE, (n1 - 1e-9) // TILE_SIZE + 1) * TILE_SIZE:
                m = self._tile(road_tile_id(te, tn))
                if m is None:
                    continue
                tc0, tr0 = int(round(te / CELL)), int(round(-(tn + TILE_SIZE) / CELL))     # the tile's first column and row
                a0, a1 = max(c0, tc0), min(c1, tc0 + N)
                b0, b1 = max(r0, tr0), min(r1, tr0 + N)
                if a1 <= a0 or b1 <= b0:
                    continue
                car[b0 - r0:b1 - r0, a0 - c0:a1 - c0] = m["carriageway"][b0 - tr0:b1 - tr0, a0 - tc0:a1 - tc0] > 0
                walk[b0 - r0:b1 - r0, a0 - c0:a1 - c0] = m["sidewalk"][b0 - tr0:b1 - tr0, a0 - tc0:a1 - tc0] > 0
        return car, walk & ~car

    def shifts(self, poly, reach):
        """Road overlap of a footprint for every shift by whole cells up to 'reach' cells in x and y.

        Returns (carriageway_m2, sidewalk_m2), each (2 reach + 1, 2 reach + 1): element [reach - j, reach + i] is
        the overlap after moving the footprint i cells east and j cells north. Because a shift by whole cells
        moves the footprint's raster exactly, these are the values the validator will measure afterwards."""
        from scipy.signal import correlate2d
        x0, y0, x1, y1 = poly.bounds
        c0, c1 = int(np.floor(x0 / CELL)), int(np.ceil(x1 / CELL))
        r0, r1 = int(np.floor(-y1 / CELL)), int(np.ceil(-y0 / CELL))
        transform = from_origin(c0 * CELL, -r0 * CELL, CELL, CELL)
        mask = features.rasterize([(poly, 1)], out_shape=(r1 - r0, c1 - c0), transform=transform, fill=0, dtype="uint8")
        car, walk = self.window(c0 - reach, r0 - reach, c1 + reach, r1 + reach)
        k = mask.astype(np.float32)
        return (correlate2d(car.astype(np.float32), k, mode="valid") * CELL * CELL,
                correlate2d(walk.astype(np.float32), k, mode="valid") * CELL * CELL)

    def overlap(self, poly):
        """{'carriageway_m2', 'sidewalk_m2', 'deck_m2', 'deck_min_z', 'depth_m'} for one footprint.

        depth_m: how far the footprint reaches into the carriageway (largest inscribed distance, from the
        overlap area and its perimeter share; 0 when there is no overlap)."""
        x0, y0, x1, y1 = poly.bounds
        out = {"carriageway_m2": 0.0, "sidewalk_m2": 0.0, "deck_m2": 0.0, "deck_min_z": None, "depth_m": 0.0}
        for te in np.arange(x0 // TILE_SIZE, x1 // TILE_SIZE + 1) * TILE_SIZE:
            for tn in np.arange(y0 // TILE_SIZE, y1 // TILE_SIZE + 1) * TILE_SIZE:
                m = self._tile(road_tile_id(te, tn))
                if m is None:
                    continue
                c0, c1 = int(max((x0 - te) / CELL, 0)), int(min((x1 - te) / CELL + 1, N))
                r0, r1 = int(max((tn + TILE_SIZE - y1) / CELL, 0)), int(min((tn + TILE_SIZE - y0) / CELL + 1, N))
                if c1 <= c0 or r1 <= r0:
                    continue
                transform = from_origin(te + c0 * CELL, tn + TILE_SIZE - r0 * CELL, CELL, CELL)
                inside = features.rasterize([(poly, 1)], out_shape=(r1 - r0, c1 - c0), transform=transform, fill=0,
                                            dtype="uint8").astype(bool)
                car = inside & (m["carriageway"][r0:r1, c0:c1] > 0)
                out["carriageway_m2"] += float(car.sum()) * CELL * CELL
                out["sidewalk_m2"] += float((inside & (m["sidewalk"][r0:r1, c0:c1] > 0) & ~car).sum()) * CELL * CELL
                dz = m["deck_z"][r0:r1, c0:c1]
                deck = inside & np.isfinite(dz)
                if deck.any():
                    out["deck_m2"] += float(deck.sum()) * CELL * CELL
                    z = float(dz[deck].min())
                    out["deck_min_z"] = z if out["deck_min_z"] is None else min(out["deck_min_z"], z)
                if car.any():
                    from scipy import ndimage
                    out["depth_m"] = max(out["depth_m"], float(ndimage.distance_transform_edt(car).max()) * CELL)
        return out
