"""Mathematical verification of the Coordinate Engine. Run: python -m tests.test_coords

Checks pyproj's EPSG:5186 against an independent Krueger-series Transverse
Mercator written here from the defining parameters, so a wrong EPSG code,
axis order or false origin cannot pass unnoticed.
"""
import math

import numpy as np
from pyproj import Geod

from stg import coords
from stg.config import CFG, E0, N0

# EPSG:5186 defining parameters (GRS80)
A_AXIS, INV_F = 6378137.0, 298.257222101
LAT0, LON0, K0, FE, FN = 38.0, 127.0, 1.0, 200000.0, 600000.0


def krueger_tm(lon_deg, lat_deg):
    f = 1.0 / INV_F
    n = f / (2.0 - f)
    big_a = A_AXIS / (1.0 + n) * (1.0 + n**2 / 4.0 + n**4 / 64.0)
    alpha = (n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16, 13 * n**2 / 48 - 3 * n**3 / 5, 61 * n**3 / 240)
    c = 2.0 * math.sqrt(n) / (1.0 + n)

    def conformal_t(lat):
        s = math.sin(lat)
        return math.sinh(math.atanh(s) - c * math.atanh(c * s))

    def xi_eta(lat, dlon):
        t = conformal_t(lat)
        return math.atan2(t, math.cos(dlon)), math.atanh(math.sin(dlon) / math.sqrt(1.0 + t * t))

    def series(xi, eta):
        x = eta + sum(a * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, a in enumerate(alpha, 1))
        y = xi + sum(a * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, a in enumerate(alpha, 1))
        return x, y

    xi, eta = xi_eta(math.radians(lat_deg), math.radians(lon_deg - LON0))
    x, y = series(xi, eta)
    _, y0 = series(*xi_eta(math.radians(LAT0), 0.0))
    return FE + K0 * big_a * x, FN + K0 * big_a * (y - y0)


def main():
    rng = np.random.default_rng(826)
    results = {}

    # 1. Projection origin maps exactly to the false origin.
    e, n = coords.lonlat_to_tm(LON0, LAT0)
    results["origin_error_m"] = math.hypot(e - FE, n - FN)
    assert results["origin_error_m"] < 1e-6

    # 2. pyproj vs independent Krueger series over the Seoul area.
    lon = rng.uniform(126.70, 127.25, 2000)
    lat = rng.uniform(37.38, 37.75, 2000)
    e, n = coords.lonlat_to_tm(lon, lat)
    ref = np.array([krueger_tm(a, b) for a, b in zip(lon, lat)])
    results["max_diff_vs_independent_tm_m"] = float(np.max(np.hypot(e - ref[:, 0], n - ref[:, 1])))
    assert results["max_diff_vs_independent_tm_m"] < 1e-4

    # 3. lon/lat -> TM -> lon/lat round trip (reported in metres on the ground).
    lon2, lat2 = coords.tm_to_lonlat(e, n)
    results["max_roundtrip_error_m"] = float(np.max(np.hypot((lon2 - lon) * 88_000, (lat2 - lat) * 111_000)))
    assert results["max_roundtrip_error_m"] < 1e-6

    # 4. TM <-> world and TM <-> Blender are exact inverses; handedness is right.
    h = rng.uniform(0, 840, e.size)
    x, y, z = coords.tm_to_world(e, n, h)
    e2, n2, h2 = coords.world_to_tm(x, y, z)
    results["max_world_roundtrip_m"] = float(np.max(np.abs(np.r_[e2 - e, n2 - n, h2 - h])))
    assert results["max_world_roundtrip_m"] < 1e-9
    bx, by, bz = coords.tm_to_blender(e, n, h)
    # Blender glTF exporter (+Y up): (x, y, z) -> (x, z, -y) must equal the world frame.
    assert np.allclose(np.c_[bx, bz, -by], np.c_[x, y, z], atol=1e-9)
    # A point north-east of and above the origin: +x east, +y up, -z north.
    wx, wy, wz = coords.tm_to_world(E0 + 100, N0 + 100, 50)
    assert wx > 0 and wy > 0 and wz < 0
    # Right-handed: east x up = south (+z in three.js).
    assert np.allclose(np.cross([1, 0, 0], [0, 1, 0]), [0, 0, 1])

    # 5. Grid distance vs ellipsoidal geodesic distance (projection scale distortion).
    geod = Geod(ellps="GRS80")
    i, j = rng.integers(0, e.size, 500), rng.integers(0, e.size, 500)
    keep = i != j
    _, _, d_geo = geod.inv(lon[i[keep]], lat[i[keep]], lon[j[keep]], lat[j[keep]])
    d_grid = np.hypot(e[i[keep]] - e[j[keep]], n[i[keep]] - n[j[keep]])
    results["max_scale_distortion_ppm"] = float(np.max(np.abs(d_grid / d_geo - 1.0)) * 1e6)
    assert results["max_scale_distortion_ppm"] < 15.0

    # 6. Axis / unit mix-ups are rejected.
    for bad in (lambda: coords.lonlat_to_tm(37.5665, 126.9780),      # lat, lon swapped
                lambda: coords.lonlat_to_tm(198056.0, 551885.0),     # metres as degrees
                lambda: coords.tm_to_world(551885.0, 198056.0, 0),   # N, E swapped
                lambda: coords.tm_to_world(126.9780, 37.5665, 0)):   # degrees as metres
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("axis/unit mix-up was not rejected")
    results["axis_unit_guards"] = "4/4 rejected"

    # 7. Known landmark sanity (Seoul City Hall) lands near the world origin.
    x, _, z = coords.lonlat_to_world(126.9780, 37.5665)
    results["city_hall_world_xz_m"] = [round(float(x), 2), round(float(z), 2)]
    assert abs(x) < 500 and abs(z) < 500

    for k, v in results.items():
        print(f"{k:32s} {v}")
    print("ALL COORDINATE CHECKS PASSED")
    return results


if __name__ == "__main__":
    main()
