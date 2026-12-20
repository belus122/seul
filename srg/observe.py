"""Official spot heights that lie on roads.

The 1:5,000 map's spot heights are often placed on road surfaces. Those on bridge decks
are the only measured elevations of elevated structures the project has; those on
ground-level roads check how well the modelled profile follows the real road.
"""
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from stg import shp
from stg.config import CFG, EPSG, ROOT


def road_spots(net, st, terrain, seed=20261215, holdout=0.3):
    """Spot heights inside a modelled road footprint.

    Returns dict with arrays: station (nearest station), z (spot height), struct, deck (bridge spot at least
    2 m above the ground = on the deck), held (deck spots kept out of the solve for validation).
    """
    src = CFG["contour_source"]
    z, names = shp.open_zip(ROOT / src["zip"])
    xy = shp.read_points(z.read(names[src["spot"] + ".shp"]))
    h = shp.read_dbf(z.read(names[src["spot"] + ".dbf"]), ["NUME"])["NUME"]
    e, n = Transformer.from_crs(src["epsg"], EPSG, always_xy=True).transform(xy[:, 0], xy[:, 1])
    pts = np.column_stack([e, n])
    half = np.repeat(np.array([e["half_width"] for e in net.edges]), np.diff(st["ptr"]))
    struct = np.repeat(np.array([e["struct"] for e in net.edges], object), np.diff(st["ptr"]))
    dist, i = cKDTree(st["xy"]).query(pts)
    off = np.abs(((pts - st["xy"][i]) * st["nrm"][i]).sum(1))
    along = np.abs(((pts - st["xy"][i]) * st["tan"][i]).sum(1))
    on = (off < half[i] - 0.5) & (along < 9.0) & np.isfinite(h)
    pts, h, i = pts[on], h[on], i[on]
    ground = terrain.sample(terrain.top, pts)
    deck = (struct[i] == "bridge") & (h - ground > 2.0)
    held = deck & (np.random.default_rng(seed).random(len(h)) < holdout)
    return {"xy": pts, "station": i, "z": h, "struct": struct[i], "deck": deck, "held": held, "ground": ground}
