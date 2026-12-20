"""Road network: OSM ways -> graph of edges split at junction nodes.

Nothing is moved or re-drawn here. Every edge keeps its OSM way id, its node ids
and the original vertices (projected to EPSG:5186), so the network's coordinates
and connections are exactly those of the source.

An edge's geometry runs in the direction of travel for one-way roads, so
"left" is the median side and "right" the outer side (traffic keeps right).
"""
import json
from collections import Counter, defaultdict

import numpy as np
from pyproj import Transformer

from stg.config import EPSG, ROOT

from .config import CLASSES, R

STRUCT_RANK = {"tunnel": -1, "ground": 0, "bridge": 1}


def _num(value, default=None):
    try:
        return float(str(value).split(";")[0].replace("m", "").strip())
    except (TypeError, ValueError):
        return default


def _structure(tags):
    if tags.get("tunnel") not in (None, "no"):
        return "tunnel"
    if tags.get("bridge") not in (None, "no"):
        return "bridge"
    return "ground"


class Network:
    """edges: list of dicts.  node_xy: {node id: (E, N)}.  node_ends: {node id: [(edge index, 0 | 1)]}."""

    def __init__(self, edges, node_xy):
        self.edges, self.node_xy = edges, node_xy
        self.node_ends = defaultdict(list)
        for i, e in enumerate(edges):
            self.node_ends[e["a"]].append((i, 0))
            self.node_ends[e["b"]].append((i, 1))

    def end_direction(self, i, end, reach=6.0):
        """Unit vector pointing from the node into edge i (end 0 = start, 1 = finish)."""
        xy = self.edges[i]["xy"] if end == 0 else self.edges[i]["xy"][::-1]
        d = np.hypot(*(xy - xy[0]).T)
        k = min(int(np.searchsorted(d, reach)), len(xy) - 1) or 1
        v = xy[k] - xy[0]
        return v / max(np.hypot(*v), 1e-9)

    def partners(self, max_angle_deg):
        """{(edge, end): (edge, end)} - for every edge end, the edge end at the same node that continues
        it most directly (deflection below max_angle_deg). Not exclusive: a ramp and the carriageway it
        leaves may both name the same upstream edge."""
        limit = -np.cos(np.radians(max_angle_deg))
        out = {}
        for node, ends in self.node_ends.items():
            if len(ends) < 2:
                continue
            dirs = [self.end_direction(i, end) for i, end in ends]
            for a, (ia, ea) in enumerate(ends):
                best, score = None, limit
                for b, (ib, eb) in enumerate(ends):
                    if a == b:
                        continue
                    dot = float(dirs[a] @ dirs[b])
                    # one-way roads only continue in the direction of travel (a start joins a finish)
                    if self.edges[ia]["oneway"] and self.edges[ib]["oneway"] and ea == eb:
                        continue
                    if dot < score:
                        best, score = (ib, eb), dot
                if best is not None:
                    out[(ia, ea)] = best
        return out


def load(window=None, margin=300.0):
    """Build the network. window = (e_min, n_min, e_max, n_max) keeps only ways touching it (+ margin)."""
    feats = json.loads((ROOT / R["source"]["file"]).read_text(encoding="utf-8"))["features"]
    to_tm = Transformer.from_crs(4326, EPSG, always_xy=True)
    ways = []
    for f in feats:
        tags = f["properties"]
        cls = tags.get("highway")
        if cls not in CLASSES or tags.get("area") == "yes":
            continue
        if "only_service" in CLASSES[cls] and tags.get("service") not in CLASSES[cls]["only_service"]:
            continue
        lonlat = np.asarray(f["geometry"]["coordinates"], float)
        e, n = to_tm.transform(lonlat[:, 0], lonlat[:, 1])
        xy, nodes = np.column_stack([e, n]), list(tags["_nodes"])
        if window is not None and not np.any((xy[:, 0] > window[0] - margin) & (xy[:, 0] < window[2] + margin)
                                             & (xy[:, 1] > window[1] - margin) & (xy[:, 1] < window[3] + margin)):
            continue
        oneway = tags.get("oneway") in ("yes", "-1", "1", "true") or cls.endswith("_link") or cls == "motorway" \
            or tags.get("junction") == "roundabout"
        if tags.get("oneway") == "no":
            oneway = False
        if tags.get("oneway") == "-1":
            xy, nodes = xy[::-1], nodes[::-1]
        ways.append((tags, cls, xy, nodes, oneway))

    use = Counter()
    for _, _, _, nodes, _ in ways:
        use.update(nodes)
        use[nodes[0]] += 1          # way ends are always graph nodes
        use[nodes[-1]] += 1
    edges, node_xy = [], {}
    for tags, cls, xy, nodes, oneway in ways:
        c = CLASSES[cls]
        lanes_tag = _num(tags.get("lanes"))
        lanes = int(lanes_tag) if lanes_tag and 1 <= lanes_tag <= 14 else c["lanes_oneway" if oneway else "lanes_twoway"]
        struct = _structure(tags)
        expressway = cls in ("motorway", "trunk", "motorway_link", "trunk_link")
        margin_m = R["edge_margin"][struct if struct != "ground" else ("ground_expressway" if expressway else "ground_urban")]
        carriageway = lanes * c["lane_w"] + c["shoulder_l"] + c["shoulder_r"]
        common = dict(way=tags["osm_id"], cls=cls, link=cls.endswith("_link"), rank=c["rank"], expressway=expressway,
                      minor=bool(c.get("minor", False)), roundabout=tags.get("junction") in ("roundabout", "circular"),
                      lanes=lanes, lanes_from_tag=bool(lanes_tag), oneway=bool(oneway), struct=struct,
                      layer=int(_num(tags.get("layer"), 0) or 0), name=tags.get("name", ""), ref=tags.get("ref", ""),
                      bridge_name=tags.get("bridge:name", ""), tunnel_name=tags.get("tunnel:name", ""),
                      lane_w=c["lane_w"], shoulder_l=c["shoulder_l"], shoulder_r=c["shoulder_r"],
                      carriageway=carriageway, half_width=carriageway / 2 + margin_m, margin=margin_m,
                      grade_max=c["grade_max"], smooth_len=c["smooth_len"], maxspeed=_num(tags.get("maxspeed"), c["speed"]))
        cuts = [0] + [k for k in range(1, len(nodes) - 1) if use[nodes[k]] > 1] + [len(nodes) - 1]
        for part, (k0, k1) in enumerate(zip(cuts[:-1], cuts[1:])):
            seg = xy[k0:k1 + 1]
            keep = np.concatenate([[True], np.hypot(*np.diff(seg, axis=0).T) > 0.05])   # drop duplicate vertices
            seg = seg[keep]
            if len(seg) < 2 or nodes[k0] == nodes[k1]:
                if len(seg) < 3:
                    continue                                   # zero-length piece
            node_xy[nodes[k0]], node_xy[nodes[k1]] = tuple(xy[k0]), tuple(xy[k1])
            edges.append(dict(common, id=len(edges), part=part, a=nodes[k0], b=nodes[k1], xy=seg,
                              length=float(np.hypot(*np.diff(seg, axis=0).T).sum())))
    return Network(edges, node_xy)


def summary(net):
    km = defaultdict(float)
    for e in net.edges:
        km[e["cls"]] += e["length"] / 1000
        km["struct_" + e["struct"]] += e["length"] / 1000
    degree = Counter(len(v) for v in net.node_ends.values())
    return {"edges": len(net.edges), "nodes": len(net.node_ends), "km_total": round(sum(e["length"] for e in net.edges) / 1000, 1),
            "km": {k: round(v, 1) for k, v in sorted(km.items())}, "node_degree": dict(sorted(degree.items())),
            "lanes_from_tag_km": round(sum(e["length"] for e in net.edges if e["lanes_from_tag"]) / 1000, 1)}
