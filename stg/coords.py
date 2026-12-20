"""Coordinate Engine.

One horizontal frame for everything: EPSG:5186 easting/northing in metres.
Three derived frames, all pure translations / axis relabels of it (no scaling):

    TM       (E, N, H)                      survey frame, metres
    Blender  (x, y, z) = (E-E0, N-N0, H)    Z up, +Y north
    World    (x, y, z) = (E-E0, H, -(N-N0)) three.js / glTF, Y up, -Z north

Blender's glTF exporter (+Y up) maps (x, y, z) -> (x, z, -y), which is exactly
Blender -> World above, so a mesh built in the Blender frame lands in the web
world frame with no extra transform.

Argument order is always (lon, lat) / (easting, northing) = (x, y). Inputs are
range-checked so a swapped lat/lon or a degrees-for-metres mix-up fails loudly
instead of producing a plausible-looking wrong position.
"""
import numpy as np
from pyproj import Transformer

from .config import CFG, EPSG, E0, N0

_fwd = Transformer.from_crs(4326, EPSG, always_xy=True)
_inv = Transformer.from_crs(EPSG, 4326, always_xy=True)
_R = CFG["valid_lonlat_range"]
_X = CFG["master_extent"]
_TM_MARGIN = 100_000.0  # metres around the master extent still accepted as "plausibly TM"


def _check_lonlat(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if not (np.all((lon >= _R["lon_min"]) & (lon <= _R["lon_max"]))
            and np.all((lat >= _R["lat_min"]) & (lat <= _R["lat_max"]))):
        raise ValueError(
            f"lon/lat outside Korea range (lon {_R['lon_min']}..{_R['lon_max']}, "
            f"lat {_R['lat_min']}..{_R['lat_max']}). Swapped axes or not degrees?")
    return lon, lat


def _check_tm(e, n):
    e, n = np.asarray(e, float), np.asarray(n, float)
    if not (np.all((e > _X["e_min"] - _TM_MARGIN) & (e < _X["e_max"] + _TM_MARGIN))
            and np.all((n > _X["n_min"] - _TM_MARGIN) & (n < _X["n_max"] + _TM_MARGIN))):
        raise ValueError("easting/northing far outside the project area. "
                         "Swapped axes, degrees passed as metres, or wrong CRS?")
    return e, n


def lonlat_to_tm(lon, lat):
    """WGS84/GRS80 degrees -> EPSG:5186 (easting, northing) metres."""
    lon, lat = _check_lonlat(lon, lat)
    return _fwd.transform(lon, lat)


def tm_to_lonlat(e, n):
    e, n = _check_tm(e, n)
    return _inv.transform(e, n)


def tm_to_blender(e, n, h):
    e, n = _check_tm(e, n)
    return e - E0, n - N0, np.asarray(h, float)


def blender_to_tm(x, y, z):
    return np.asarray(x, float) + E0, np.asarray(y, float) + N0, np.asarray(z, float)


def tm_to_world(e, n, h):
    """EPSG:5186 + height -> three.js world (x east, y up, z south)."""
    e, n = _check_tm(e, n)
    return e - E0, np.asarray(h, float), -(n - N0)


def world_to_tm(x, y, z):
    return np.asarray(x, float) + E0, N0 - np.asarray(z, float), np.asarray(y, float)


def lonlat_to_world(lon, lat, h=0.0):
    e, n = lonlat_to_tm(lon, lat)
    return tm_to_world(e, n, h)


def world_to_lonlat(x, y, z):
    e, n, h = world_to_tm(x, y, z)
    lon, lat = tm_to_lonlat(e, n)
    return lon, lat, h
