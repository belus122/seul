"""Horizontal alignment: a smooth centreline through every original vertex, sampled into stations.

The curve is a centripetal Catmull-Rom spline. It passes exactly through each OSM
vertex (so positions are preserved) and is tangent-continuous across the node where
a road simply continues into its next piece. Stations are placed densely on bends and
sparsely on straights so that the chord error stays below a tolerance.

Station arrays (all edges concatenated, `ptr[i]:ptr[i+1]` = edge i):
    xy (N, 2)   s (N,) distance along the edge   tan (N, 2) unit tangent   curv (N,) signed 1/R (+ = left turn)
"""
import numpy as np

from .config import R

A = R["alignment"]


def _catmull_rom(p, before, after, step):
    """Dense polyline (m, 2) through the points p, about `step` apart, including every point of p."""
    q = np.vstack([before, p, after])
    knots = np.concatenate([[0.0], np.cumsum(np.maximum(np.hypot(*np.diff(q, axis=0).T), 1e-6) ** 0.5)])
    out = [p[:1]]
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = q[i:i + 4]
        t0, t1, t2, t3 = knots[i:i + 4]
        n = max(int(np.ceil(np.hypot(*(p2 - p1)) / step)), 1)
        t = t1 + (t2 - t1) * np.arange(1, n + 1)[:, None] / n
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        c[-1] = p2                                  # exact original vertex
        out.append(c)
    return np.vstack(out)


def _stations(dense):
    """Adaptive stations on a dense polyline: spacing = sqrt(8 * tolerance * radius), clamped."""
    seg = np.hypot(*np.diff(dense, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    heading = np.unwrap(np.arctan2(*np.diff(dense, axis=0).T[::-1]))
    mid = (s[:-1] + s[1:]) / 2
    if len(heading) > 2:
        curv_mid = np.gradient(heading, mid)
        k = np.ones(5) / 5
        curv_mid = np.convolve(np.pad(curv_mid, 2, mode="edge"), k, mode="valid")
    else:
        curv_mid = np.zeros(len(heading))
    curv = np.interp(s, mid, curv_mid)
    spacing = np.clip(np.sqrt(8.0 * A["chord_tolerance_m"] / np.maximum(np.abs(curv), 1e-9)),
                      A["min_spacing_m"], A["max_spacing_m"])
    count = np.concatenate([[0.0], np.cumsum((1.0 / spacing[:-1] + 1.0 / spacing[1:]) / 2 * seg)])
    n = max(int(np.ceil(count[-1])), 1)
    at = np.interp(np.arange(n + 1) * count[-1] / n, count, s)
    at[0], at[-1] = 0.0, s[-1]
    xy = np.column_stack([np.interp(at, s, dense[:, 0]), np.interp(at, s, dense[:, 1])])
    xy[0], xy[-1] = dense[0], dense[-1]
    h = np.interp(at, mid, heading) if len(heading) > 1 else np.full(len(at), heading[0])
    return xy, at, np.column_stack([np.cos(h), np.sin(h)]), np.interp(at, s, curv)


def build(net):
    """Stations for every edge of the network. Returns a dict of concatenated arrays (see module doc)."""
    partners = net.partners(A["through_angle_deg"])
    xy, s, tan, curv, ptr = [], [], [], [], [0]
    for i, e in enumerate(net.edges):
        p = e["xy"]
        phantom = []
        for end, own in ((0, p[0] + (p[0] - p[1])), (1, p[-1] + (p[-1] - p[-2]))):
            other = partners.get((i, end))
            if other is None:
                phantom.append(own)                         # no continuation: extend straight
            else:
                oxy = net.edges[other[0]]["xy"]
                phantom.append(oxy[1] if other[1] == 0 else oxy[-2])
        e_xy, e_s, e_tan, e_curv = _stations(_catmull_rom(p, phantom[0], phantom[1], A["dense_step_m"]))
        xy.append(e_xy), s.append(e_s), tan.append(e_tan), curv.append(e_curv)
        ptr.append(ptr[-1] + len(e_xy))
        e["length_smooth"] = float(e_s[-1])
    xy, tan = np.vstack(xy), np.vstack(tan)
    return {"xy": xy, "s": np.concatenate(s), "tan": tan, "nrm": np.column_stack([-tan[:, 1], tan[:, 0]]),
            "curv": np.concatenate(curv), "ptr": np.asarray(ptr), "edge": np.repeat(np.arange(len(net.edges)), np.diff(ptr)),
            "partners": partners}


def vertex_deviation(net, st):
    """Largest distance from any original OSM vertex to the station polyline of its edge (position check)."""
    worst, total, count = 0.0, 0.0, 0
    for i, e in enumerate(net.edges):
        line = st["xy"][st["ptr"][i]:st["ptr"][i + 1]]
        a, b = line[:-1], line[1:]
        ab = b - a
        for p in e["xy"]:
            t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            d = float(np.hypot(*(a + ab * t[:, None] - p).T).min())
            worst, total, count = max(worst, d), total + d, count + 1
    return {"vertices": count, "max_m": round(worst, 4), "mean_m": round(total / max(count, 1), 4)}
