"""Assembly: turns the solved network into meshes, collection by collection.

    strips   plain road between junctions        -> pavement + edge structures + deck / vault + markings
    patches  junction zones (merged footprints)  -> one pavement surface + edge structures along its outline
    points   piers, abutments, portals, lights

What the terrain has to do around the roads (cuts, embankments, backfill over tunnels, exact holes
at portals) is decided by srg.earthwork before anything is built, so edge structures, wing walls
and skirts are built against the terrain as it will actually be meshed.
"""
import json
from collections import defaultdict

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import affinity

from . import earthwork
from . import structures as S
from . import surface
from .config import R

G = R["geometry"]
J = G["junction_rebuild"]


def junction_overrides():
    """Junction ids (smallest OSM node id of the zone, "J<id>" or <id>) that keep the legacy generator
    (config/junction_overrides.json; docs/roads/JUNCTION_RECONSTRUCTION_PLAN.md P8)."""
    from stg.config import ROOT
    path = ROOT / "config" / "junction_overrides.json"
    if not path.exists():
        return set()
    ids = json.loads(path.read_text(encoding="utf-8")).get("legacy", [])
    return {int(str(v).lstrip("J")) for v in ids}


def _runs(flags):
    """[(start, end_exclusive, value)] for consecutive equal values."""
    flags = np.asarray(flags)
    cut = np.flatnonzero(flags[1:] != flags[:-1]) + 1
    bounds = np.concatenate([[0], cut, [len(flags)]])
    return [(int(a), int(b), flags[a]) for a, b in zip(bounds[:-1], bounds[1:])]


def tunnel_types(m):
    """Per edge: is this tunnel bored (arch) or a cut-and-cover box? Decided per connected tunnel."""
    net = m.net
    parent = list(range(len(net.edges)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ends in net.node_ends.values():
        tun = [i for i, _ in ends if net.edges[i]["struct"] == "tunnel"]
        for i in tun[1:]:
            parent[find(i)] = find(tun[0])
    cover = defaultdict(float)
    for i, e in enumerate(net.edges):
        if e["struct"] == "tunnel":
            a, b = m.rng(i)
            cover[find(i)] = max(cover[find(i)], float((m.info["ground"][a:b] - m.z[a:b]).max()))
    return {i: cover[find(i)] >= G["tunnel_bored_cover_m"] for i, e in enumerate(net.edges) if e["struct"] == "tunnel"}


class Assembly:
    def __init__(self, m, terrain, noise_lines=None):
        self.m, self.terrain, self.b = m, terrain, S.Builder()
        self.k0, self.k1, self.groups, self.zone_fills, self.legs = surface.find_zones(m)
        self.pending = defaultdict(list)                 # junction id -> markings waiting for its surface
        # junction outlines first: the terrain fit, the kerbs beside every road and the junction markings use them
        self.outlines, self.zone_errors = {}, {}
        for gid, pieces in self.groups.items():
            kind = surface.zone_kind(m, pieces)
            try:
                outline = surface.zone_outline(m, pieces, kind, self.zone_fills.get(gid, ()), self.k0, self.k1)
            except Exception as err:                     # one bad junction must not stop the city: it is
                outline = None                           # reported (junction_surface_missing) and left open
                self.zone_errors[gid] = f"{type(err).__name__}: {err}"
            self.outlines[gid] = (kind, outline)
        self._pavement_index()
        self.junctions, self.issues = [], []             # per junction: type and mesh measures; found defects
        self.legacy = junction_overrides()               # junction ids kept on the legacy generator
        self.generator, self.changed, self.under = {}, defaultdict(list), set()
        self.new_marks = {}                              # junction id -> centres of the new generator's markings
        self.crosswalk_log = []                          # (x, y, across x, across y, half length across, junction id)
        self.kerb_runs = []                              # footprints of kerbs / sidewalks / islands (srg.checks)
        self.bored = tunnel_types(m)
        info = m.info
        self.eff = earthwork.effective_struct(m, self.k0, self.k1, self.groups)
        self.ends = earthwork.structure_ends(m, self.eff)
        self.trench = earthwork.approach_trenches(m, info["trench"], self.ends, self.bored)
        self.wall = earthwork.wall_flags(m, self.eff)
        self.work = earthwork.Earthwork(self)
        self.noise = shapely.unary_union(noise_lines) if noise_lines else None
        self.holes = []
        self.no_skirt = None                             # portal holes: their own surfaces replace the skirts
        self.exposed = []                                # (edge, first, last station) of tubes built as exposed boxes
        self.sink = None                                 # TileWriter: pieces are flushed to it in batches
        self.stats = defaultdict(int)
        self._building_index()
        on_water = defaultdict(float)
        for i, e in enumerate(m.net.edges):
            a, b = m.rng(i)
            on_water[i] = float(info["wet"][a:b].mean())
        self.on_water = on_water

    # ---------------------------------------------------------------- pavement footprints
    def _pavement_index(self):
        """Footprints of every pavement surface (strips in pieces of 8 stations, junction outlines) with their
        height range, in an STRtree: what lies beside a road edge (side_gap) and what a kerb or a marking must
        not overlap (srg.checks)."""
        m = self.m
        geoms, zr = [], []
        for i in range(len(m.net.edges)):
            k0, k1 = int(self.k0[i]), int(self.k1[i])
            for a in range(k0, k1, 8):
                c = min(a + 8, k1)
                idx = np.arange(m.ptr[i] + a, m.ptr[i] + c + 1)
                z = np.concatenate([m.left(idx)[:, 2], m.right(idx)[:, 2]])
                geoms.append(surface.ribbon(m, i, a, c))
                zr.append((z.min(), z.max()))
        for gid, (kind, outline) in self.outlines.items():
            if outline is None:
                continue
            pieces = self.groups[gid]
            for p in outline["parts"]:
                ring = np.asarray(p.exterior.coords)[:-1]
                x0, y0, x1, y1 = p.bounds                 # and a coarse grid inside: a surface on a crest or in a sag
                gx, gy = np.meshgrid(np.arange(x0 + 3.0, x1, 6.0), np.arange(y0 + 3.0, y1, 6.0))
                gx, gy = gx.ravel(), gy.ravel()
                ok = shapely.contains_xy(p, gx, gy) if len(gx) else np.zeros(0, bool)
                z = surface.zone_height(m, pieces, np.vstack([ring, np.column_stack([gx[ok], gy[ok]])]))
                geoms.append(p)
                zr.append((z.min(), z.max()))
        self.pave_geom = np.array(geoms, dtype=object)
        self.pave_z = np.array(zr, float).reshape(-1, 2)
        self.pave_tree = shapely.STRtree(self.pave_geom)

    def _building_index(self):
        """Footprints of the buildings the heritage layer models (output/heritage/footprints.json: measured OSM
        outlines, EPSG:5186) with their height range: the face a sidewalk or verge stops at. Without the file
        the road layer is built as before."""
        self.bld_tree, self.bld_geom, self.bld_z, self.bld_meta = None, None, None, []
        found = surface.load_buildings()
        if found is None:
            return
        self.bld_geom, self.bld_z, self.bld_meta = found
        self.bld_tree = shapely.STRtree(self.bld_geom)
        self.stats["buildings_respected"] = len(self.bld_meta)
        self.stats["carriageway_narrowed_at_buildings"] = int(getattr(self.m, "building_narrowed", 0))

    def building_room(self, ch, ou, d):
        """Outward offsets d (per vertex) of a pavement edge cut back to the face of a building standing at this
        level: a sidewalk or verge (a standard width, an estimate) stops at the wall of a measured footprint instead
        of running into the building. A deck above the roof or a tunnel below does not count. The carriageway
        itself is never moved or narrowed here; one that reaches a building is reported (srg.checks).
        The strip between two vertices is tested whole (surface.building_faces), not a ray at each vertex: the
        outer edge is straight between them, and a building corner between two vertices would stand in it."""
        d = np.array(np.broadcast_to(np.asarray(d, float), (len(ch),)))
        if self.bld_tree is None or len(ch) < 2:
            return d
        seg = np.flatnonzero(np.maximum(d[:-1], d[1:]) > 0.02)
        if not len(seg):
            return d
        face = surface.building_faces(self.bld_tree, self.bld_geom, self.bld_z, ch[seg], ch[seg + 1],
                                      ou[seg], ou[seg + 1], np.maximum(d[seg], d[seg + 1]))
        room = np.maximum(face - G["building_gap_m"], 0.0)
        lim = np.full(len(d), np.inf)                          # both ends of a strip piece stay clear of its building
        np.minimum.at(lim, seg, room)
        np.minimum.at(lim, seg + 1, room)
        new = np.minimum(d, lim)
        self.stats["roadside_cut_at_buildings"] += int((new < d - 0.01).sum())
        return new

    def pavement_at(self, xy, z, tol):
        """For points (n, 2) with heights z: does a pavement surface lie there (within tol in height)?"""
        hit = np.zeros(len(xy), bool)
        if not len(xy):
            return hit
        pts = shapely.points(xy)
        pi, gi = self.pave_tree.query(pts, predicate="intersects")
        ok = (self.pave_z[gi, 0] - tol <= z[pi]) & (z[pi] <= self.pave_z[gi, 1] + tol)
        hit[pi[ok]] = True
        return hit

    def side_gap(self, chain, out):
        """Free distance from each vertex of a pavement edge outward to the next pavement at about the same
        level (another carriageway, a parallel road, a junction), up to side_gap_reach_m; inf if none."""
        reach = G["side_gap_reach_m"]
        u = out / np.maximum(np.hypot(*out.T), 1e-9)[:, None]
        p0 = chain[:, :2] + u * 0.03
        rays = shapely.linestrings(np.stack([p0, chain[:, :2] + u * reach], 1))
        ri, gi = self.pave_tree.query(rays, predicate="intersects")
        gap = np.full(len(chain), np.inf)
        if not len(ri):
            return gap
        z = chain[ri, 2]
        ok = (self.pave_z[gi, 0] - 1.5 <= z) & (z <= self.pave_z[gi, 1] + 1.5)
        ri, gi = ri[ok], gi[ok]
        if len(ri):
            d = shapely.distance(shapely.points(p0[ri]), shapely.intersection(rays[ri], self.pave_geom[gi])) + 0.03
            np.minimum.at(gap, ri, d)
        return gap

    def zone_points(self):
        """Sample points of the junction surfaces (a 3 m grid inside and the outline 0.3 m in) with their heights:
        {"xy", "z", "deck" (the junction lies on a deck), "gid"}. Junctions inside tunnels are left out. The
        terrain fit keeps the ground under these (srg.earthwork) and srg.checks verifies it."""
        if getattr(self, "_zone_pts", None) is not None:
            return self._zone_pts
        m = self.m
        rows = defaultdict(list)
        for gid, (kind, outline) in self.outlines.items():
            if outline is None:
                continue
            pieces = self.groups[gid]
            structs = {m.net.edges[p[0]]["struct"] for p in pieces}
            struct = structs.pop() if len(structs) == 1 else "ground"
            if struct == "tunnel":
                continue
            for poly in outline["parts"]:
                inner = poly.buffer(-0.3)
                if inner.is_empty:
                    continue
                x0, y0, x1, y1 = inner.bounds
                gx, gy = np.meshgrid(np.arange(x0 + 1.5, x1, 3.0), np.arange(y0 + 1.5, y1, 3.0))
                gx, gy = gx.ravel(), gy.ravel()
                ok = shapely.contains_xy(inner, gx, gy)
                P = np.vstack([shapely.get_coordinates(inner.boundary), np.column_stack([gx[ok], gy[ok]])])
                rows["xy"].append(P)
                rows["z"].append(surface.zone_height(m, pieces, P))
                rows["deck"].append(np.full(len(P), struct == "bridge"))
                rows["gid"].append(np.full(len(P), gid, np.int64))
        self._zone_pts = {k: np.concatenate(v) if k != "xy" else np.vstack(v) for k, v in rows.items()} if rows else \
            {"xy": np.zeros((0, 2)), "z": np.zeros(0), "deck": np.zeros(0, bool), "gid": np.zeros(0, np.int64)}
        return self._zone_pts

    # ---------------------------------------------------------------- terrain samplers
    def ground(self, xy):
        return self.terrain.sample(self.terrain.top, np.asarray(xy))

    def conformed(self, xy):
        """The fitted terrain exactly as its mesh will have it (falls back to the raw terrain before the fit)."""
        if self.work.height is None:
            return self.ground(xy)
        return self.work.exact(xy)

    # ---------------------------------------------------------------- classification
    def coll(self, i):
        e = self.m.net.edges[i]
        if e["struct"] == "tunnel":
            return "ROAD_TUNNEL" if self.bored[i] else "ROAD_UNDERPASS"
        if e["struct"] == "bridge":
            return "ROAD_BRIDGE" if self.on_water[i] > 0.3 else "ROAD_ELEVATED"
        return "ROAD_RAMP" if e["link"] else "ROAD_MAIN"

    def side_kind(self, i, side, open_road=False):
        """Edge structure on one side of edge i. open_road: the edge is built as open road here (a tunnel or
        bridge edge inside a junction zone that mixes structures), so it gets the edges of a ground road."""
        e = self.m.net.edges[i]
        if e["struct"] != "ground" and not open_road:
            return e["struct"]
        if e["minor"]:
            return "minor"
        if e["expressway"]:
            return "median" if (side == "L" and e["oneway"]) else "guard"
        if e["link"] or (side == "L" and e["oneway"]):
            return "kerb"
        return "walk"

    # ---------------------------------------------------------------- edge structures along a chain
    GAP_KINDS = ("kerb", "walk", "minor", "guard", "median")

    def furnish(self, chain, out, kinds, edges, closed=False, wall_h=None, trench=None, coll=None, wall=None):
        """chain (n,3) with the pavement on its left; kinds / edges per vertex. Splits into runs of one kind.

        Beside an at-grade edge the free width to the next pavement (side_gap) decides what is built:
        under median_joint_m nothing (the two surfaces meet at a painted line), up to median_island_max_m on the
        median side a raised island filling the gap to its middle, elsewhere kerb and sidewalk / verge at most
        half the gap wide; the skirt never runs past the middle of the gap either."""
        b = self.b
        kinds = list(kinds)
        ring_xy = np.vstack([chain[:, :2], chain[:1, :2]]) if closed else chain[:, :2]
        self._line = shapely.LineString(ring_xy) if len(ring_xy) >= 2 else None    # the pavement edge being furnished
        gap = np.full(len(chain), np.inf)
        measure = np.array([k in self.GAP_KINDS for k in kinds])
        if trench is not None:
            measure &= ~np.asarray(trench, bool)
        if measure.any():
            gap[measure] = self.side_gap(chain[measure], out[measure])
        kinds = ["joint" if (k in ("kerb", "walk", "minor") and g < G["median_joint_m"]) else k for k, g in zip(kinds, gap)]
        key = np.array([f"{k}|{'t' if (trench is not None and trench[j]) else ''}" for j, k in enumerate(kinds)])
        runs = _runs(key)
        whole = closed and len(runs) == 1
        for a, c, _ in runs:
            hi = min(c + 1, len(chain))
            if whole:
                sl = slice(0, len(chain))
            else:
                if hi - a < 2:
                    continue
                sl = slice(a, hi)
            ch, ou, kind, i = chain[sl], out[sl], kinds[a], int(edges[a])
            half = np.maximum(gap[sl] / 2 - 0.02, 0.0)
            if kind == "joint":
                self.stats["edge_runs_joint"] += 1
                continue
            outer = S.DECIM
            if outer is not None and len(outer[0]) == len(chain):       # carry the strip's LOD masks into this run
                S.set_decimation(tuple(S.keep_ends(mk[sl]) for mk in outer))
            elif outer is None:
                S.set_decimation((S.simplify(ch, G["lod1_tolerance_m"]), S.simplify(ch, G["lod2_tolerance_m"])))
            in_trench = trench is not None and bool(trench[a])
            if kind == "bridge":
                S.bridge_edge(b, coll or self.coll(i), ch, ou, whole)
                if self.noise is not None:
                    self._noise(ch, ou, G["parapet_height_m"], True)
            elif kind == "tunnel":
                S.tunnel_edge(b, coll or self.coll(i), ch, ou, wall_h if wall_h is not None else G["tunnel_wall_m"], whole)
            elif in_trench:
                S.trench_wall(b, self.conformed, ch, ou, whole)
            else:
                island = half <= G["median_island_max_m"] / 2
                if kind == "median":
                    S.median_barrier(b, ch, ou, whole)
                    o, h = 0.0, 0.0
                    if island.any():                         # paved median strip up to the middle of the gap
                        o = self._off_pavement(ch, ou, np.where(island, half, 0.0))
                        S.median_fill(b, ch, ou, o, whole)
                        self._kerb_edge(ch, ou, o, 0.02, "ROAD_BARRIER")
                elif kind == "guard":
                    S.guardrail(b, ch, ou, whole)
                    o, h = 0.0, 0.0
                    if self.noise is not None:
                        self._noise(ch, ou, 0.0, False)
                elif kind == "minor":                         # back street: the carriageway simply meets the ground
                    o, h = 0.0, 0.0
                else:
                    nominal = G["sidewalk_width_m"] if kind == "walk" else 0.6
                    width = np.minimum(nominal, half) if kind == "walk" else np.where(island, half, np.minimum(nominal, half))
                    along = S.chain_length(ch)
                    if not whole:
                        width = S.limit_rate(width, along, G["kerb_width_rate"])    # no jogs in the back of the sidewalk
                    if self._line is not None:
                        width = S.clear_offset(self._line, ch, ou, width)       # nor a fold inside a tight kerb return
                    width = self.building_room(ch, ou, width)                   # nor into a building's wall
                    # a run that ends where no kerb follows (a back street's mouth, a joint) comes down to the pavement
                    ramp = np.ones(len(ch))
                    follows = lambda j: 0 <= j < len(kinds) and kinds[j] in ("kerb", "walk")
                    if not whole:
                        if a > 0 and not follows(a - 1):
                            ramp *= np.clip(along / G["kerb_ramp_m"], 0.0, 1.0)
                        if c < len(chain) and not follows(c):
                            ramp *= np.clip((along[-1] - along) / G["kerb_ramp_m"], 0.0, 1.0)
                    # the outer edge as it will be built (width x ramp) never lies on another pavement
                    width = self._off_pavement(ch, ou, width * ramp) / np.maximum(ramp, 1e-6)
                    o, h = S.kerb_and_sidewalk(b, ch, ou, kind == "walk", whole, width, ramp)
                    self._kerb_edge(ch, ou, o, h)
                room = np.maximum(half - o, 0.0)
                wl_run = None if wall is None else np.asarray(wall)[sl]
                if whole:
                    ch, ou = np.vstack([ch, ch[:1]]), np.vstack([ou, ou[:1]])
                    wl_run = None if wl_run is None else np.r_[wl_run, wl_run[:1]]
                    room = np.r_[room, room[:1]]
                    o = o if np.isscalar(o) else np.r_[o, o[:1]]
                    h = h if np.isscalar(h) else np.r_[h, h[:1]]
                self._skirt(ch, ou, o, h, wl_run, room)
            S.set_decimation(outer)
            self.stats[f"edge_runs_{kind}"] += 1

    def _off_pavement(self, ch, ou, o):
        """Outward offsets of a kerb, sidewalk or median strip, cut back (halved up to four times, then to
        nothing) where its outer edge would lie on another pavement at this level: a sharp gore nose, a road
        passing close behind the kerb that the free-width rays missed. The same test as the kerb_over_pavement
        check, applied while building."""
        o = np.array(np.broadcast_to(np.asarray(o, float), (len(ch),)))
        some = np.flatnonzero(o > 0.02)                      # pavement right behind the edge: no kerb at all there
        if len(some):
            # (within 10 cm of a point 15 cm out: the pavement that closes a gore leaves a strip's end corner
            # almost along the kerb's own first line, neither clearly under it nor clear of it)
            probe = shapely.points(ch[some, :2] + ou[some] * 0.15)
            pi, gi = self.pave_tree.query(probe, predicate="dwithin", distance=0.10)
            z = ch[some[pi], 2]
            level = (self.pave_z[gi, 0] - 0.5 <= z) & (z <= self.pave_z[gi, 1] + 0.5)
            touching = some[np.unique(pi[level])]
            o[touching] = 0.0
            self.stats["kerb_cut_back_off_pavement"] += len(touching)
        for step in range(5):
            wide = np.flatnonzero(o > 0.05)
            if not len(wide):
                break
            on = wide[self.pavement_at(ch[wide, :2] + ou[wide] * o[wide, None], ch[wide, 2], 0.5)]
            if not len(on):
                break
            o[on] = o[on] * 0.5 if step < 4 else 0.0
            self.stats["kerb_cut_back_off_pavement"] += len(on) if step == 0 else 0
        return o

    def clear_of_pavement(self, ch, ou, d):
        """Outward offsets d (per vertex) of a pavement edge, cut back to where the offset point is as far from
        every other pavement at about this level as from its own edge: the middle of the free ground between
        two roads, the bisector of an inside corner."""
        d = np.array(np.broadcast_to(np.asarray(d, float), (len(ch),)))
        for _ in range(4):
            big = np.flatnonzero(d > 0.08)
            if not len(big):
                break
            pts = shapely.points(ch[big, :2] + ou[big] * d[big, None])
            pi, gi = self.pave_tree.query(pts, predicate="dwithin", distance=float(d[big].max()))
            if not len(pi):
                break
            z = ch[big[pi], 2]
            ok = (self.pave_z[gi, 0] - 1.5 <= z) & (z <= self.pave_z[gi, 1] + 1.5)
            pi, gi = pi[ok], gi[ok]
            dist = np.full(len(big), np.inf)
            np.minimum.at(dist, pi, shapely.distance(pts[pi], self.pave_geom[gi]))
            cut = dist < d[big] - 0.03
            if not cut.any():
                break
            d[big[cut]] = (dist[cut] + d[big[cut]]) / 2          # exact for a parallel edge; converges at a corner
        return d

    def _island(self, ring):
        """A traffic island: a hole in an intersection's pavement (ring: its closed outline with heights, pavement
        on the left) built as a kerb all round with one flat top - paved when small, planted when large - so the
        island is closed whatever its shape. False if the hole is too large to be one (a block of land)."""
        poly = shapely.Polygon(ring[:, :2])
        if not poly.is_valid or poly.area > G["island_cap_max_m2"]:
            return False
        k, top = G["kerb_height_m"], 0.22
        out = S.outward(ring, closed=True)
        inner = shapely.Polygon(ring[:, :2] + out * top)
        if not inner.is_valid or inner.area < 0.2 or not poly.contains(inner):
            inner, top = poly, 0.0                           # too thin for a kerb's top: a plain raised slab
        S.sweep(self.b, "ROAD_ACCESSORIES", ring, out, [(0.0, k, 0.0, 0.0, "kerb", 1)] + ([(top, k, 0.0, k, "kerb", 1)] if top else []), True)
        xy = surface._cdt(inner).reshape(-1, 2)
        if not len(xy):
            return True
        _, near = cKDTree(ring[:, :2]).query(xy)             # the top follows the pavement edge beside it
        verts = np.column_stack([xy, ring[near, 2] + k + (0.03 if top else 0.0)])
        tris = np.arange(len(verts)).reshape(-1, 3)
        u, v = verts[tris[:, 1], :2] - verts[tris[:, 0], :2], verts[tris[:, 2], :2] - verts[tris[:, 0], :2]
        flip = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0
        tris[flip] = tris[flip][:, ::-1]
        self.b.add("ROAD_ACCESSORIES", "sidewalk" if poly.area <= G["island_paved_max_m2"] else "verge", verts, tris, 1)
        self.stats["traffic_islands"] += 1
        return True

    def _kerb_edge(self, ch, ou, o, h, coll="ROAD_ACCESSORIES"):
        """Remember the footprint of a kerb / sidewalk / island run (checked against other pavement and other
        kerbs in srg.checks): inner edge, outer edge, height of the outer edge, the collection it is built in."""
        o = np.broadcast_to(o, (len(ch),))
        # (in full precision: 32-bit floats round these coordinates to 16 mm, enough to push the sliver at a
        # kerb's tapered end across the checks' 5 cm threshold and onto the pavement it ends at)
        self.kerb_runs.append((ch[:, :2].astype(float), ch[:, :2] + ou * o[:, None], (ch[:, 2] + h).astype(np.float32), coll))

    def _skirt(self, ch, ou, o, h, wall, room=None):
        """Skirt along a run, left out where a portal hole's own surfaces (apron, backfill) take its place."""
        keep = np.ones(len(ch), bool)
        if self.no_skirt is not None:
            keep = ~shapely.contains_xy(self.no_skirt, ch[:, 0], ch[:, 1])
        o = np.broadcast_to(np.asarray(o, float), (len(ch),))
        h = np.broadcast_to(np.asarray(h, float), (len(ch),))
        for a, c, flag in _runs(keep):
            hi = min(c + 1, len(ch)) if flag else c
            if flag and hi - a >= 2:
                S.skirt(self.b, self.conformed, ch[a:hi], ou[a:hi], o[a:hi], h[a:hi], wall=None if wall is None else wall[a:hi],
                        room=None if room is None else room[a:hi], line=self._line,
                        clear=lambda c, u, d: self.building_room(c, u, self.clear_of_pavement(c, u, d)))

    def _noise(self, chain, out, base_h, bridge):
        near = shapely.distance(shapely.points(chain[:, :2]), self.noise) < G["noise_barrier_snap_m"]
        for a, c, flag in _runs(near):
            if flag and c - a >= 2:
                S.noise_barrier(self.b, chain[a:c], out[a:c], base_h, bridge)
                self.stats["noise_barrier_m"] += int(S.chain_length(chain[a:c])[-1])

    # ---------------------------------------------------------------- strips
    def strips(self):
        m, b = self.m, self.b
        for i, e in enumerate(m.net.edges):
            if self.sink is not None and i % 500 == 499:
                self.sink.flush(b)
            k0, k1 = int(self.k0[i]), int(self.k1[i])
            if k0 >= k1:
                continue
            coll = self.coll(i)
            idx = np.arange(m.ptr[i] + k0, m.ptr[i] + k1 + 1)
            centre = np.column_stack([m.xy[idx], m.z[idx]])
            masks = (S.simplify(centre, G["lod1_tolerance_m"]), S.simplify(centre, G["lod2_tolerance_m"]))
            S.set_decimation(masks)
            S.loft(b, coll, "asphalt_tunnel" if e["struct"] == "tunnel" else "asphalt", m.right(idx), m.left(idx),
                   1 if e["minor"] else 2, uv_planar=True)        # back streets are not drawn at the far LOD
            self.stats["strip_edges"] += 1
            left, right = m.left(idx), m.right(idx)
            wall_h = None
            if e["struct"] == "bridge":
                S.deck_underside(b, coll, m, idx)
            elif e["struct"] == "tunnel":
                bored = self.bored[i]
                wall_h = S.tunnel_vault(b, coll, m, idx, bored)
                self.stats["tunnel_equipment"] += S.tunnel_equipment(b, m, i, bored, wall_h)
                if bored:                                  # arch meets the flat ceiling of an enclosed junction section
                    a_i, n_i = m.ptr[i], m.ptr[i + 1] - m.ptr[i]
                    for k, nb in ((k0, k0 - 1), (k1, k1 + 1)):
                        if 0 <= nb < n_i and self.eff[a_i + nb] == "tunnel" and (k == k0 and k0 > 0 or k == k1 and k1 < n_i - 1):
                            S.bulkhead(b, coll, m, a_i + k, G["tunnel_wall_m"])
                            self.stats["tunnel_bulkheads"] += 1
            ends = (self.approach.get((i, 0)), self.approach.get((i, 1)))
            if not e["minor"] and not any(c is not None and c["interior"] for c in ends):
                S.lane_lines(b, m, i, k0, k1, ends=ends)
            for chain, out, side in ((right, -m.nrm[idx], "R"), (left[::-1], m.nrm[idx][::-1], "L")):
                S.set_decimation(masks if side == "R" else (masks[0][::-1], masks[1][::-1]))
                order = idx if side == "R" else idx[::-1]
                self.furnish(chain, out, [self.side_kind(i, side)] * len(idx), np.full(len(idx), i), False,
                             wall_h, self.trench[order], wall=self.wall[order])
            S.set_decimation(None)

    # ---------------------------------------------------------------- patches
    def patches(self):
        m, b = self.m, self.b
        for count, (gid, pieces) in enumerate(self.groups.items()):
            if self.sink is not None and count % 400 == 399:
                self.sink.flush(b)
            kind, outline = self.outlines[gid]
            try:
                pt = None if outline is None else surface.zone_mesh(m, pieces, outline)
            except Exception as err:
                pt = None
                self.zone_errors[gid] = f"{type(err).__name__}: {err}"
            edges = sorted({p[0] for p in pieces})
            if pt is None:
                self.stats["patch_failed"] += 1
                i0, k_a, k_b = pieces[0]
                st = m.ptr[i0] + (k_a + k_b) // 2
                self._issue("junction_surface_missing", gid, self.coll(i0), m.xy[st], 1)
                if gid in self.zone_errors and self.issues:
                    self.issues[-1]["error"] = self.zone_errors[gid]
                continue
            structs = {m.net.edges[i]["struct"] for i in edges}
            struct = structs.pop() if len(structs) == 1 else "ground"
            if struct == "tunnel":
                coll = "ROAD_TUNNEL" if any(self.bored[i] for i in edges) else "ROAD_UNDERPASS"
            elif struct == "bridge":
                coll = "ROAD_INTERCHANGE" if kind == "merge" else self.coll(edges[0])
            else:
                coll = "ROAD_INTERCHANGE" if (kind == "merge" or any(m.net.edges[i]["link"] for i in edges)) else "ROAD_MAIN"
            verts, tris = pt["verts"], pt["tris"]
            mat = "asphalt_tunnel" if struct == "tunnel" else "asphalt"
            far_lod = 1 if all(m.net.edges[i]["minor"] for i in edges) else 2
            b.add(coll, mat, verts, tris, 0)                                    # close-up: refined surface
            b.add(coll, mat, pt["verts_far"], pt["tris_far"], far_lod, lod_min=1)  # far: the outline's own triangles
            self.stats[f"patch_{kind}"] += 1
            jtype = self.jtype.get(gid, "other")
            self.stats[f"junction_{jtype}"] += 1
            wall_h = G["tunnel_wall_m"]
            if struct == "bridge":
                b.add(coll, "concrete_dark", pt["verts_far"] - [0, 0, G["deck_slab_m"]], pt["tris_far"][:, ::-1], 1)
            elif struct == "tunnel":
                b.add(coll, "tunnel_lining", pt["verts_far"] + [0, 0, wall_h], pt["tris_far"][:, ::-1], 2)
            try:                                         # one junction's markings must not stop the city
                surface_z = self._zone_surface(pieces, pt)
                inside = shapely.unary_union(outline["parts"]).buffer(-0.12)
                # lane lines stay 12 cm inside the surface (a line hugging a kerb return would stick out over
                # it), except at the strips' end lines, which they run up to
                joins = [shapely.LineString([c[0][:2], c[1][:2]]) for c, j in zip(outline["cuts"], outline["joins"]) if j]
                line_area = inside
                if joins:
                    whole_surface = shapely.unary_union(outline["parts"]).buffer(0.03)
                    line_area = shapely.union(inside, shapely.intersection(shapely.unary_union(joins).buffer(0.4), whole_surface))
                shapely.prepare(line_area)
                ribs = self._patch_markings(pieces, surface_z, line_area)
                partners = m.st["partners"]
                for i_edge, shapes, mat_name, lod, on_strip in self.pending.pop(gid, []):   # approach markings lying on this surface
                    # not on pavement that belongs to a more important road (a turning link drawn inside a carriageway)
                    own = {i_edge} | {partners[(i_edge, end)][0] for end in (0, 1) if (i_edge, end) in partners}
                    own |= {cfg["pair"][0] for cfg in (self.approach.get((i_edge, 0)), self.approach.get((i_edge, 1)))
                            if cfg is not None and cfg["pair"] is not None}
                    taken = [rib for j, rib in ribs.items() if j not in own and self._rank(j) > self._rank(i_edge)]
                    area = shapely.difference(inside, shapely.unary_union(taken)) if taken else inside
                    whole = [q for shp in shapes for q in S.to_map(m, i_edge, shp)]
                    polys = [shapely.intersection(q, area) for q in whole]
                    if sum(q.area for q in polys) < 0.7 * sum(q.area for q in whole):
                        self.stats["approach_marking_dropped"] += 1         # mostly off its surface: none of it,
                        continue                                            # nor its part on the strip
                    if on_strip:
                        S.paint(b, m, i_edge, on_strip, mat_name, lod)
                    S.paint_xy(b, [q for q in polys if not q.is_empty], surface_z, mat_name, lod)
                shapely.prepare(inside)
                if self.generator.get(gid) == "new" and struct == "ground":
                    self._turn_guides(gid, surface_z, inside)
            except Exception as err:
                self.zone_errors[gid] = f"markings: {type(err).__name__}: {err}"
                self._issue("junction_marking_error", gid, coll, np.asarray(outline["parts"][0].representative_point().coords[0]), 1)
                self.issues[-1]["error"] = self.zone_errors[gid]
            self._measure_patch(gid, kind, jtype, coll, pieces, outline, pt)
            # outline -> chains between the cross-sections where plain strips attach
            cut_norm = {}
            for i, ka, kb in pieces:
                for k in (ka, kb):
                    st = m.ptr[i] + k
                    cut_norm[tuple(np.round(m.left(np.array([st]))[0, :2], 2))] = (m.nrm[st], "L")
                    cut_norm[tuple(np.round(m.right(np.array([st]))[0, :2], 2))] = (-m.nrm[st], "R")
            seg = np.array([[c[0][:2], c[1][:2]] for c in pt["cuts"]]).reshape(-1, 2, 2)
            for ring, hole in zip(pt["rings"], pt["holes"]):
                n = len(ring)
                if n < 3:
                    continue
                # a ring edge lies on a strip's end line when both its ends do (the end line may be split)
                j_on, _ = surface._on_segments(ring[:, :2], seg)
                is_cut = (j_on >= 0) & (j_on == np.roll(j_on, -1))
                out = S.outward(ring, closed=True)
                kinds, src = self._classify(ring[:, :2], pieces, struct)
                # a hole in an intersection is a traffic island - unless back streets surround it: a block of land
                kerbed = np.mean([k != "minor" for k in kinds]) >= 0.5
                if hole and struct == "ground" and not is_cut.any() and kerbed and self._island(ring):
                    continue
                trench = self._flag_at(ring[:, :2], src, self.trench) if struct == "ground" else None
                wall = self._flag_at(ring[:, :2], src, self.wall) if struct == "ground" else None
                if not is_cut.any():
                    self.furnish(ring, out, kinds, src, True, wall_h, trench, coll if struct != "ground" else None, wall)
                    continue
                start = int(np.flatnonzero(is_cut)[0]) + 1          # walk the ring starting just after a cut
                order = (np.arange(n) + start) % n
                seg_cut = is_cut[order]
                a = 0
                for j in range(n):
                    if seg_cut[j]:
                        sel = order[a:j + 1]
                        a = j + 1
                        if len(sel) < 2:
                            continue
                        o = out[sel].copy()
                        for end, v in ((0, sel[0]), (-1, sel[-1])):  # meet the adjoining strip's structure exactly
                            hit = cut_norm.get(tuple(np.round(ring[v, :2], 2)))
                            if hit is not None:
                                o[end] = hit[0]
                        self.furnish(ring[sel], o, [kinds[v] for v in sel], src[sel], False, wall_h,
                                     None if trench is None else trench[sel], coll if struct != "ground" else None,
                                     None if wall is None else wall[sel])

    # ---------------------------------------------------------------- junction types, approaches, checks
    def _issue(self, kind, gid, coll, xy, value, **extra):
        """Record a defect: type, junction id, the Blender object it ends up in (collection + tile), place; extra
        ids (building=OSM ref) go into the record as they are."""
        from stg.config import CFG, TILE_SIZE
        from stg.tiling import tile_id
        ext = CFG["master_extent"]
        tx = ext["e_min"] + np.floor((xy[0] - ext["e_min"]) / TILE_SIZE) * TILE_SIZE
        ty = ext["n_min"] + np.floor((xy[1] - ext["n_min"]) / TILE_SIZE) * TILE_SIZE
        self.stats[f"issue_{kind}"] += 1
        if len(self.issues) < 50000:
            self.issues.append({"type": kind, "junction": None if gid is None else int(gid), "object": f"{coll}_{tile_id(tx, ty)}",
                                "easting": round(float(xy[0]), 1), "northing": round(float(xy[1]), 1),
                                "value": round(float(value), 3), **extra})

    def _arms(self, legs):
        """Directions (away from the junction) of its legs, legs of the two carriageways of one road merged:
        [(unit vector, [legs])]."""
        m = self.m
        out = []
        for i, k, step in legs:
            st = m.ptr[i] + k
            d = m.tan[st] * (1.0 if step == 1 else -1.0)
            for arm in out:
                if arm[0] @ d > np.cos(np.radians(30)):
                    arm[1].append((i, k, step))
                    break
            else:
                out.append([d, [(i, k, step)]])
        return out

    def _junction_type(self, kind, pieces, legs):
        """cross, cross_large (a crossing with 3+ lanes per direction on some arm), T, Y, asymmetric,
        roundabout, complex (5+ arms), elevated_connection / underpass_connection (a bridge / tunnel meets
        an at-grade road in the zone), expressway_junction (split or join on a motorway / trunk main line),
        ramp merge / diverge (other one-way splits), ramp terminal, bend (2 arms), end."""
        m = self.m
        edges = {p[0] for p in pieces}
        structs = {m.net.edges[i]["struct"] for i in edges}
        if len(structs) > 1:
            return "elevated_connection" if "bridge" in structs else "underpass_connection"
        if any(m.net.edges[i].get("roundabout") for i in edges):
            return "roundabout"
        if kind == "merge":
            main = any(m.net.edges[i]["cls"] in ("motorway", "trunk") for i in edges)
            return "expressway_junction" if main else "ramp_merge_diverge"
        arms = self._arms(legs)
        n = len(arms)
        if n <= 1:
            return "end"
        if n == 2:
            return "bend"
        if any(m.net.edges[i]["link"] for i in edges):
            return "ramp_terminal"
        if n >= 5:
            return "complex"
        d = np.array([a[0] for a in arms])
        straight = [(p, q) for p in range(n) for q in range(p + 1, n) if d[p] @ d[q] < np.cos(np.radians(150))]
        if n == 4:
            if len(straight) < 2:
                return "asymmetric"
            per_dir = [m.net.edges[i]["lanes"] / (1 if m.net.edges[i]["oneway"] else 2) for i in edges]
            return "cross_large" if max(per_dir) >= J["large_lanes_per_direction"] else "cross"
        if not straight:
            return "Y"
        p, q = straight[0]
        stem = d[3 - p - q]
        return "T" if abs(stem @ d[p]) < np.cos(np.radians(60)) else "asymmetric"

    def junction_plan(self):
        """Junction types, and the markings of the approaches to crossings (surface.crossing_layout): per leg
        (edge, end) of a crossing node, measured back from the leg's mouth line (the road is clear of the
        crossing roads there; the two carriageways of a divided road share one line): a crosswalk, a stop line
        across the lanes running in, lane arrows by the turns the junction allows, and solid lane lines before
        the stop line, as far as the edge is long enough. Lane lines end at the stop line (or the crosswalk, or
        the mouth line); everywhere else they simply run on (_patch_markings)."""
        m, net = self.m, self.m.net
        self.approach, self.jtype = {}, {}
        self.zone_of_end, self.zone_approaches = {}, defaultdict(list)
        for gid, pieces in self.groups.items():
            for i, ka, kb in pieces:
                if ka == 0:
                    self.zone_of_end[(i, 0)] = gid
                if kb == m.ptr[i + 1] - m.ptr[i] - 1:
                    self.zone_of_end[(i, 1)] = gid
        bridges = [i for i, e in enumerate(net.edges) if e["struct"] == "bridge"]
        deck = shapely.STRtree([shapely.buffer(shapely.LineString(net.edges[i]["xy"]), net.edges[i]["half_width"])
                                for i in bridges]) if bridges else None
        for gid, (kind, outline) in self.outlines.items():
            if outline is None:
                continue
            pieces, legs = self.groups[gid], outline["legs"]
            jt = self.jtype[gid] = self._junction_type(kind, pieces, legs)
            edges = {p[0] for p in pieces}
            if deck is not None and all(net.edges[i]["struct"] == "ground" for i in edges):
                pt = outline["parts"][0].representative_point()
                if any(bridges[h] not in edges for h in deck.query(pt, predicate="intersects")):
                    self.under.add(gid)                   # an at-grade junction under a viaduct
            self.generator[gid] = "new" if (jt in J["types"] and gid not in self.legacy) else "legacy"
        for key in self.legs:
            gid = self.zone_of_end.get(key)
            if gid is not None and self.outlines[gid][1] is not None:
                self.zone_approaches[gid].append(key)
        # The crossing a leg belongs to: its node, and the nodes joined to it by edges too short for a crosswalk
        # (the inside of a divided or staggered crossing). One zone can run on through several crossings - side
        # streets every 30 m along one road - and the turns out of an approach, and the guide lines across the
        # crossing, belong to its own crossing: taken over the whole zone, a left turn was drawn to a side street
        # 75 m and two stop lines further on.
        root = {}

        def find(node):
            root.setdefault(node, node)
            while root[node] != node:
                root[node] = root[root[node]]
                node = root[node]
            return node
        for i in self._ring_links():
            for end in (0, 1):
                self.legs[(i, end)]["interior"] = True
        for (i, end), leg in self.legs.items():
            far = self.legs.get((i, 1 - end))
            if end == 0 and far is not None and ((not leg["crosswalk"] and not far["crosswalk"]) or leg["interior"]):
                root[find(leg["node"])] = find(far["node"])
        self.crossing = {key: find(leg["node"]) for key, leg in self.legs.items()}
        for gid, keys in self.zone_approaches.items():
            for i, end in keys:
                leg, e = self.legs[(i, end)], net.edges[i]
                a, c = m.rng(i)
                s_node, sign = (0.0, 1.0) if end == 0 else (float(m.s[c - 1]), -1.0)
                at = lambda d, s_node=s_node, sign=sign, d0=leg["d0"]: s_node + sign * (d0 + d)   # from the mouth line back
                inbound = (not e["oneway"]) or end == 1
                into = -net.end_direction(i, end)
                moves = set()
                for j, end_j in keys:                     # the ways out of the crossing, as turns from this approach
                    if j == i or self.legs[(j, end_j)]["interior"] or (net.edges[j]["oneway"] and end_j != 0):
                        continue
                    if self.crossing[(j, end_j)] != self.crossing[(i, end)]:
                        continue
                    d = net.end_direction(j, end_j)
                    turn = np.degrees(np.arctan2(into[0] * d[1] - into[1] * d[0], into @ d))
                    if abs(turn) <= 30:
                        moves.add("S")
                    elif 30 < turn <= 150:
                        moves.add("L")
                    elif -150 <= turn < -30:
                        moves.add("R")
                lay, budget = leg["lay"], leg["budget"]
                crosswalk = leg["crosswalk"] and not leg["interior"]
                stop = crosswalk and leg["kind"] == "signal" and inbound and not e["minor"] and budget >= lay["stop"][1] + 1.0
                arrows = stop and bool(moves) and budget >= lay["arrow"][1] + 1.5
                reach = lay["stop"][1] if stop else (lay["cross"][1] + 0.5 if crosswalk else 0.0)
                self.approach[(i, end)] = {
                    "gid": gid, "end": end, "sign": sign, "at": at, "inbound": inbound, "moves": moves, "minor": e["minor"],
                    "lay": lay, "interior": leg["interior"], "pair": leg["pair"], "crosswalk": crosswalk, "stop": stop,
                    "arrows": arrows, "clip": at(reach),
                    "solid": tuple(sorted((at(lay["stop"][1]), at(lay["stop"][1] + lay["solid"])))) if stop else None}
                if crosswalk and leg["wide"]:
                    self.changed[gid].append("crosswalk_6m")

    def _ring_links(self):
        """Edges that lie inside one crossing although they are long enough for a crosswalk: the one-way turning
        roadways between the three nodes of a triangular junction, the links between two divided roads that
        cross. They are the edges of one zone, between its crossing nodes, that close a ring around ground
        which is all pavement of that zone. (A ring around a block, an island or a pier is a round of separate
        crossings and keeps its markings.) Without this every such link got a crosswalk, a stop line and solid
        lane lines of its own, inside the junction."""
        net = self.m.net
        ring = set()
        for gid, keys in self.zone_approaches.items():
            ends = set(keys)
            links = {i for i, end in keys if end == 0 and (i, 1) in ends and not self.legs[(i, 0)]["interior"]}
            while True:                                         # drop the links that end at a node no other link reaches
                count = defaultdict(int)
                for i in links:
                    for end in (0, 1):
                        count[self.legs[(i, end)]["node"]] += 1
                loose = {i for i in links if min(count[self.legs[(i, end)]["node"]] for end in (0, 1)) < 2}
                if not loose:
                    break
                links -= loose
            if len({self.legs[(i, end)]["node"] for i in links for end in (0, 1)}) < 3:
                continue
            surface_poly = shapely.unary_union(self.outlines[gid][1]["parts"])
            for cell in shapely.get_parts(shapely.polygonize([shapely.LineString(net.edges[i]["xy"]) for i in links])):
                if cell.area > 1.0 and shapely.intersection(cell, surface_poly).area >= 0.98 * cell.area:
                    rim = cell.exterior.buffer(0.5)
                    ring |= {i for i in links if rim.contains(shapely.LineString(net.edges[i]["xy"]))}
        self.stats["junction_ring_links"] = len(ring)
        return ring

    def approach_markings(self):
        """Crosswalks, stop lines and lane arrows of all approaches (junction_plan)."""
        for (i, end), cfg in self.approach.items():
            if cfg["crosswalk"]:
                self._approach_markings(i, cfg)

    def _paint_edge(self, i, cfg, shapes, lod):
        """Paint markings given in edge i's frame (s, offset): the part on the edge's own strip onto the strip,
        the rest onto the junction surface it lies on (when that surface is built, patches)."""
        m = self.m
        k0, k1 = int(self.k0[i]), int(self.k1[i])
        shapes = [g for g in shapes if not g.is_empty]
        if not shapes:
            return
        on_strip = []
        if k0 < k1:
            a = m.ptr[i]
            box = shapely.box(m.s[a + k0], -1e3, m.s[a + k1], 1e3)
            on_strip = [shapely.intersection(g, box) for g in shapes]
            shapes = [shapely.difference(g, box) for g in shapes]
        shapes = [g for g in shapes if not g.is_empty and g.area > 1e-4]
        if shapes:                                           # painted with its surface, whole or not at all
            self.pending[cfg["gid"]].append((i, shapes, "marking_white", lod, on_strip))
        elif on_strip:
            S.paint(self.b, m, i, on_strip, "marking_white", lod)

    def _approach_markings(self, i, cfg):
        """Crosswalk, stop line and lane arrows of one approach (junction_plan), on the surface they lie on."""
        m, e = self.m, self.m.net.edges[i]
        a, c = m.rng(i)
        at, bar, lay = cfg["at"], G["crosswalk_bar_m"], cfg["lay"]
        station = lambda s: np.array([a + int(np.clip(np.searchsorted(m.s[a:c], s), 0, c - a - 1))])
        left_fn, right_fn = S.lane_edges(m, i)
        c0, c1 = lay["cross"]
        st = station(at((c0 + c1) / 2))
        left, right = float(left_fn(st)[0]), float(right_fn(st)[0])
        box = lambda d0, d1, o0, o1: shapely.box(min(at(d0), at(d1)), min(o0, o1), max(at(d0), at(d1)), max(o0, o1))
        # the crosswalk of a divided road runs on across the paved median to meet the other carriageway's
        reach_left = left
        mate = cfg["pair"]
        if mate is not None and self.approach.get(mate, {}).get("crosswalk"):
            j = mate[0]
            sj = self.approach[mate]["at"]((c0 + c1) / 2)
            pj = S.edge_xy(m, j, np.array([sj]), np.array([0.0]))[0]
            pi = S.edge_xy(m, i, np.array([at((c0 + c1) / 2)]), np.array([0.0]))[0]
            stj = np.array([m.ptr[j] + int(np.clip(np.searchsorted(m.s[m.ptr[j]:m.ptr[j + 1]], sj), 0, m.ptr[j + 1] - m.ptr[j] - 1))])
            gap = float((pj - pi) @ m.nrm[st[0]]) - float(m.wl[stj[0]]) - float(m.wl[st[0]])
            if 0.0 < gap <= G["median_island_max_m"]:
                reach_left = float(m.wl[st[0]]) + gap / 2
        bars = [box(c0, c1, o, min(o + bar, reach_left)) for o in np.arange(right + 0.15, reach_left - 0.5 * bar, 2 * bar)]
        self._paint_edge(i, cfg, bars, 1)
        self.stats["crosswalks"] += 1
        mid = S.edge_xy(m, i, np.array([at((c0 + c1) / 2)]), np.array([(right + reach_left) / 2]))[0]
        self.crosswalk_log.append((mid[0], mid[1], *m.nrm[st[0]], (reach_left - right) / 2, cfg["gid"]))
        if not cfg["stop"]:
            return
        n = e["lanes"]

        def lanes_at(left, right):
            """Inbound lanes (left to right in the direction of travel) and the span of the stop line."""
            pos = lambda f: left + (right - left) * f
            if e["oneway"]:
                return [(pos(j / n), pos((j + 1) / n)) for j in range(n)], (right, left)
            centre = n // 2
            if cfg["end"] == 1:                                  # travelling +s: the right half
                return [(pos(j / n), pos((j + 1) / n)) for j in range(centre, n)], (right, pos(centre / n) - 0.2)
            return [(pos((j + 1) / n), pos(j / n)) for j in range(centre - 1, -1, -1)], (pos(centre / n) + 0.2, left)
        s0, s1 = lay["stop"]
        st = station(at((s0 + s1) / 2))
        left, right = float(left_fn(st)[0]), float(right_fn(st)[0])
        _, span = lanes_at(left, right)
        self._paint_edge(i, cfg, [box(s0, s1, span[0], span[1])], 1)
        self.stats["stop_lines"] += 1
        a0, a1 = lay["arrow"]
        k = station(at((a0 + a1) / 2))                           # lanes where the arrows stand (a road may narrow)
        lanes, _ = lanes_at(min(left, float(left_fn(k)[0])), max(right, float(right_fn(k)[0])))
        if not cfg["arrows"] or not lanes:
            return
        shapes = []
        for lane_moves, (o_a, o_b) in zip(self._lane_moves(cfg["moves"], len(lanes)), lanes):
            if not lane_moves or abs(o_b - o_a) < 2.5:              # no room for an arrow in a narrowed lane
                continue
            shape = S.arrow(lane_moves, a1 - a0, abs(o_b - o_a) / 2 - 0.3)
            base, mid = at(a1), (o_a + o_b) / 2
            if cfg["end"] == 1:                                  # travel +s: u -> +s, v (left) -> +offset
                shapes.append(affinity.affine_transform(shape, [1, 0, 0, 1, base, mid]))
            else:                                                # travel -s: u -> -s, v (left) -> -offset
                shapes.append(affinity.affine_transform(shape, [-1, 0, 0, -1, base, mid]))
            self.stats["lane_arrows"] += 1
        self._paint_edge(i, cfg, shapes, 0)

    @staticmethod
    def _lane_moves(moves, n):
        """Arrows per lane (left to right): left turns from the left lane, right turns from the right lane,
        straight on in between (and shared with the outer lanes when only two are there)."""
        order = [mv for mv in ("L", "S", "R") if mv in moves]
        if n == 1:
            return [order]
        lanes = [["S"] if "S" in moves else [] for _ in range(n)]
        if "L" in moves:
            lanes[0] = ["L"] + (["S"] if ("S" in moves and n == 2) else [])
        if "R" in moves:
            lanes[-1] = (["S"] if "S" in moves else []) + ["R"]
        for k in range(n):
            if not lanes[k]:
                lanes[k] = ["L"] if (k < n / 2 and "L" in moves) else (["R"] if "R" in moves else order[:1])
        return lanes

    def _level_mix(self, pieces):
        """Largest height difference between two roads of a zone where their footprints lie on each other."""
        m = self.m
        ribs = [(i, ka, kb, surface.ribbon(m, i, ka, kb)) for i, ka, kb in pieces if kb > ka]
        worst = 0.0
        for a in range(len(ribs)):
            for b in range(a + 1, len(ribs)):
                (i, ka, kb, ra), (j, kc, kd, rb) = ribs[a], ribs[b]
                if i == j or not ra.intersects(rb):
                    continue
                shared = shapely.intersection(ra, rb)
                if shared.is_empty or shared.area < 1.0:
                    continue
                pts = shapely.get_coordinates(shared)
                zi, zj = surface.project(m, i, pts, ka, kb)[0], surface.project(m, j, pts, kc, kd)[0]   # each road's own surface
                worst = max(worst, float(np.abs(zi - zj).max()))
        return worst

    def _measure_patch(self, gid, kind, jtype, coll, pieces, outline, pt):
        """Mesh measures of one junction surface, recorded per junction, with defects as issues: triangles
        folded over or twisted steeply, slivers, strip end lines not fully met by the surface (a gap), and a
        crease where a strip meets it."""
        m = self.m
        verts, tris = pt["verts"], pt["tris"]
        p = verts[tris]
        nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        nz = nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)
        e = [np.linalg.norm(p[:, (k + 1) % 3, :2] - p[:, k, :2], axis=1) for k in range(3)]
        u, v = p[:, 1, :2] - p[:, 0, :2], p[:, 2, :2] - p[:, 0, :2]
        area2 = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        es = np.sort(np.stack(e), axis=0)                    # the smallest angle lies between the two longer sides
        min_angle = np.degrees(np.arcsin(np.clip(area2 / np.maximum(es[1] * es[2], 1e-12), 0.0, 1.0)))
        centre = np.asarray(outline["parts"][0].representative_point().coords[0])
        rec = {"id": int(gid), "type": jtype, "kind": kind, "arms": len(self._arms(outline["legs"])), "legs": len(outline["legs"]),
               "easting": round(float(centre[0]), 1), "northing": round(float(centre[1]), 1), "triangles": int(len(tris)),
               "slivers": int((min_angle < 3.0).sum()), "generator": self.generator.get(gid, "legacy"),
               "changed": sorted(set(self.changed.get(gid, []))), "under_structure": gid in self.under}
        self.junctions.append(rec)
        if (nz <= 0).any():
            self._issue("junction_folded_faces", gid, coll, p[nz <= 0][0].mean(0), int((nz <= 0).sum()))
        steep = nz < np.cos(np.radians(20))
        if steep.any():
            self._issue("junction_steep_faces", gid, coll, p[steep][0].mean(0), int(steep.sum()))
        if rec["slivers"]:
            self._issue("junction_slivers", gid, coll, p[min_angle < 3.0][0].mean(0), rec["slivers"])
        # every strip end line is met along its whole length, with no crease across it
        seg = np.array([[c[0][:2], c[1][:2]] for c in outline["cuts"]]).reshape(-1, 2, 2)
        covered = np.zeros(len(seg))
        for ring in pt["rings"]:
            j, _ = surface._on_segments(ring[:, :2], seg)
            on = (j >= 0) & (j == np.roll(j, -1))
            np.add.at(covered, j[on], np.hypot(*(np.roll(ring[:, :2], -1, 0)[on] - ring[on, :2]).T))
        length = np.hypot(*(seg[:, 1] - seg[:, 0]).T)
        # roads of the zone that lie above one another (a road diving into an underpass below a road that joins
        # it at the node before): one surface cannot be right for both. Recorded as its own defect; a strip
        # end line not met there is part of it, not a plain seam gap
        for part in outline["parts"]:
            if not part.is_valid:                            # a self-intersecting outline (none are expected)
                self._issue("junction_outline_invalid", gid, coll, np.asarray(part.representative_point().coords[0]), 1)
        mix = self._level_mix(pieces)
        rec["level_mix_m"] = round(mix, 2)
        if mix > G["level_mix_m"]:
            # beside a structure: a tunnel or bridge mapped shorter than the road it carries or covers. Away
            # from any: streets forking on a slope, which share one warped surface
            built = any(m.near_structure[p[0]] for p in pieces)
            self._issue("junction_level_mix" if built else "junction_slope_mix", gid, coll, centre, mix)
        flagged = np.flatnonzero((length - covered > 0.02) & np.array(outline["joins"], bool))
        if len(flagged):
            edge = shapely.unary_union([shapely.LineString(np.vstack([r[:, :2], r[:1, :2]])) for r in pt["rings"]]).buffer(0.02)
        for c in flagged:
            # the part of the end line the surface does not meet is a gap only if it is open: where another
            # road's pavement lies on both sides of it at this level (two strips side by side past the zone),
            # there is nothing to fall through
            d = seg[c][1] - seg[c][0]
            across = np.array([-d[1], d[0]]) / max(length[c], 1e-9)
            z0, z1 = outline["cuts"][c][0][2], outline["cuts"][c][1][2]
            open_m = 0.0
            for piece in shapely.get_parts(shapely.LineString(seg[c]).difference(edge)):
                if piece.geom_type != "LineString" or piece.length < 0.02:
                    continue
                n = max(int(piece.length / 0.1), 1)
                pts = np.array([piece.interpolate((k + 0.5) / n, normalized=True).coords[0] for k in range(n)])
                zc = z0 + (z1 - z0) * ((pts - seg[c][0]) @ d) / max(length[c] ** 2, 1e-9)
                paved = self.pavement_at(pts + across * 0.15, zc, 0.5) & self.pavement_at(pts - across * 0.15, zc, 0.5)
                open_m += piece.length * float((~paved).mean())
            if open_m > 0.02:
                self._issue("junction_seam_gap_level_mix" if mix > G["level_mix_m"] else "junction_seam_gap", gid, coll,
                            seg[c].mean(0), open_m)
        # the pavement edge runs on from each strip into the surface: an outline that leaves a strip's end
        # corner sideways, along the end line, is a step in the edge of the road (a notch or a tooth). The
        # pavement that closes a narrow gap between two roads of the zone (zone_outline) ends at the strips
        # with such a step by design, never wider than the closing itself
        closing = 2.0 * (G["fillet_merge_m"] if kind == "merge" else G["zone_close_m"]) + 0.05
        for ring in pt["rings"]:
            j, _ = surface._on_segments(ring[:, :2], seg)
            for c in np.flatnonzero(np.array(outline["joins"], bool)):
                across = (seg[c][1] - seg[c][0]) / max(length[c], 1e-9)
                for corner in seg[c]:
                    if tuple(np.round(corner, 2).tolist()) in m.fold_corners:
                        continue                             # the inside corner of a tight bend
                    for v in np.flatnonzero(np.hypot(*(ring[:, :2] - corner).T) < 0.005):
                        for nb in ((v - 1) % len(ring), (v + 1) % len(ring)):
                            d = ring[nb, :2] - ring[v, :2]
                            side = abs(float(d @ across))
                            if j[nb] != c and side > closing and side > 2.0 * abs(float(d[0] * across[1] - d[1] * across[0])):
                                self._issue("junction_edge_step", gid, coll, corner, side)
        for i, k, step in outline["legs"]:
            st = m.ptr[i] + k
            nb = st - 1 if step == -1 else st + 1
            if not (m.ptr[i] <= nb < m.ptr[i + 1]):
                continue
            along = np.r_[m.tan[st], (m.z[nb] - m.z[st]) / (m.s[nb] - m.s[st])]      # the strip's plane at its end
            across = np.r_[m.nrm[st], m.cross[st]]
            sn = np.cross(along, across)
            sn = sn / np.linalg.norm(sn) * np.sign(sn[2] or 1.0)
            j, _ = surface._on_segments(verts[:, :2], np.array([[m.left(np.array([st]))[0, :2], m.right(np.array([st]))[0, :2]]]))
            touch = (j[tris] >= 0).sum(1) >= 2
            if touch.any():
                pn = nrm[touch] / np.maximum(np.linalg.norm(nrm[touch], axis=1, keepdims=True), 1e-12)
                ang = np.degrees(np.arccos(np.clip(np.abs(pn @ sn), 0, 1))).max()
                if ang > 10.0:
                    self._issue("junction_crease", gid, coll, m.xy[st], ang)

    def _classify(self, pts, pieces, struct):
        """Which road edge (and which side of it) does each outline point belong to?"""
        m = self.m
        best = np.full(len(pts), np.inf)
        kinds = np.empty(len(pts), object)
        src = np.zeros(len(pts), int)
        for i in sorted({p[0] for p in pieces}):
            _, off, outside = surface.project(m, i, pts, 0, m.ptr[i + 1] - m.ptr[i] - 1)
            half = m.net.edges[i]["half_width"]
            score = outside + np.abs(np.abs(off) - half) * 0.5       # on this edge's own boundary line
            better = score < best
            best[better] = score[better]
            src[better] = i
            for side, sel in (("L", better & (off >= 0)), ("R", better & (off < 0))):
                kinds[sel] = self.side_kind(i, side, open_road=True) if struct == "ground" else struct
        if struct == "ground":
            # on a kerb return (off both roads' edges) the sidewalk of the road that has one wraps the corner
            rank = {"walk": 3, "kerb": 2, "minor": 1}
            curve = best > 0.3
            for i in sorted({p[0] for p in pieces}):
                _, off, outside = surface.project(m, i, pts[curve], 0, m.ptr[i + 1] - m.ptr[i] - 1)
                near = outside < best[curve] + 2.0
                for idx, o_i in zip(np.flatnonzero(curve)[near], off[near]):
                    k = self.side_kind(i, "L" if o_i >= 0 else "R", open_road=True)
                    if rank.get(k, 0) > rank.get(kinds[idx], 0):
                        kinds[idx] = k
        return list(kinds), src

    def _flag_at(self, pts, src, flag):
        """Per-point station flag (nearest station of the point's source edge)."""
        m = self.m
        out = np.zeros(len(pts), bool)
        for i in np.unique(src):
            a, b = m.rng(i)
            sel = src == i
            d = np.hypot(pts[sel, None, 0] - m.xy[None, a:b, 0], pts[sel, None, 1] - m.xy[None, a:b, 1])
            out[sel] = flag[a + d.argmin(1)]
        return out

    def _rank(self, i):
        """Which of two marked roads sharing pavement keeps its markings there: not a ramp, more lanes, higher class."""
        e = self.m.net.edges[i]
        return (not e["link"], e["lanes"], -e["rank"], -i)

    def _tangent_near(self, i, xy):
        """Unit tangent of edge i at its station nearest to a point."""
        m = self.m
        a, c = m.rng(i)
        return m.tan[a + int(np.hypot(*(m.xy[a:c] - xy).T).argmin())]

    def _patch_markings(self, pieces, surface_z, inside):
        """Lane lines on a junction surface. Every marked road keeps its lines across the surface: past the mouths
        of back streets, through a split or a join, round a bend. They stop only where the road's approach to a
        crossing ends (junction_plan: stop line, crosswalk or mouth line), on an edge inside a crossing, and
        where two marked roads share pavement:
          * a road crossing this one (over 50 deg): no lines on the shared pavement;
          * a road running alongside into or out of this one (a split, a join, two roads side by side): the
            shared pavement carries the lines of the more important road (not a ramp, more lanes, higher
            class) and that road's edge lines are left open along it, where the other one leaves or joins."""
        m, net = self.m, self.m.net
        partners = m.st["partners"]
        ribs = {}
        for i, ka, kb in pieces:
            if kb > ka and not net.edges[i]["minor"]:
                r = surface.ribbon(m, i, ka, kb)
                ribs[i] = shapely.union(ribs[i], r) if i in ribs else r
        if not ribs:
            return ribs
        rank = self._rank
        outside = lambda j, xy: surface.project(m, j, xy, 0, m.ptr[j + 1] - m.ptr[j] - 1)[2]
        for i, ka, kb in pieces:
            if i not in ribs or kb <= ka:
                continue
            ends = (self.approach.get((i, 0)), self.approach.get((i, 1)))
            if any(c is not None and c["interior"] for c in ends):
                continue
            if net.edges[i]["link"] and self.k0[i] >= self.k1[i] and any(c is not None for c in ends):
                continue                                    # a short turning link lying wholly inside a crossing
            mates = {partners[(i, end)][0] for end in (0, 1) if (i, end) in partners}
            clear, yield_to, opened = [], [], []
            for j, rib in ribs.items():
                if j == i or j in mates:
                    continue
                shared = shapely.intersection(ribs[i], rib)
                if shared.is_empty or shared.area < 0.5:
                    continue
                at = np.asarray(shared.representative_point().coords[0])
                if abs(self._tangent_near(i, at) @ self._tangent_near(j, at)) < np.cos(np.radians(50)):
                    clear.append(j)
                elif rank(j) > rank(i):
                    yield_to.append(j)
                else:
                    opened.append(j)

            def keep(xy, clear=clear, yield_to=yield_to):
                ok = shapely.contains_xy(inside, xy[:, 0], xy[:, 1])          # never off the junction surface
                for j in clear:
                    ok &= outside(j, xy) > 0.3
                for j in yield_to:
                    ok &= outside(j, xy) > 0.0
                return ok

            def keep_edge(xy, keep=keep, opened=opened):
                ok = keep(xy)
                for j in opened:
                    ok &= outside(j, xy) > 0.2
                return ok
            # close-up only: beyond 700 m a 15 cm line on a junction surface is not seen, and the strips' own
            # lines carry the middle distance
            S.lane_lines(self.b, m, i, ka, kb, keep=keep, keep_edge=keep_edge, surface=surface_z, ends=ends, lod_solid=0)
        return ribs

    def _zone_surface(self, pieces, pt):
        """xy -> height on the junction's own triangles (blended road surfaces just off them)."""
        m = self.m
        verts, tris = pt["verts"], pt["tris"]
        a, c, d = verts[tris[:, 0], :2], verts[tris[:, 1], :2], verts[tris[:, 2], :2]
        det = (c[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (c[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])

        def surface_z(xy):
            w1 = ((xy[:, None, 0] - a[None, :, 0]) * (d[None, :, 1] - a[None, :, 1])
                  - (xy[:, None, 1] - a[None, :, 1]) * (d[None, :, 0] - a[None, :, 0])) / det[None]
            w2 = ((c[None, :, 0] - a[None, :, 0]) * (xy[:, None, 1] - a[None, :, 1])
                  - (c[None, :, 1] - a[None, :, 1]) * (xy[:, None, 0] - a[None, :, 0])) / det[None]
            inside = np.minimum(np.minimum(w1, w2), 1 - w1 - w2)
            j = inside.argmax(1)
            r = np.arange(len(xy))
            w1, w2 = w1[r, j], w2[r, j]
            z = verts[tris[j, 0], 2] * (1 - w1 - w2) + verts[tris[j, 1], 2] * w1 + verts[tris[j, 2], 2] * w2
            off = inside[r, j] <= -0.05                      # just off the triangles: the blended road surfaces
            if off.any():
                z[off] = surface.zone_height(m, pieces, xy[off])
            return z
        return surface_z

    def _travel_lane(self, i, s, plus):
        """Map points (travel-left edge, travel-right edge) across the innermost lane (next to the centre line or
        the median) of edge i at the distance s along it, travelling +s (plus) or -s; None if no such lane."""
        m, e = self.m, self.m.net.edges[i]
        n = e["lanes"]
        a, c = m.rng(i)
        k = int(np.clip(np.searchsorted(m.s[a:c], s), 1, c - a - 1)) + a
        f = float(np.clip((s - m.s[k - 1]) / max(m.s[k] - m.s[k - 1], 1e-9), 0.0, 1.0))
        left_fn, right_fn = S.lane_edges(m, i)
        lerp = lambda v: v[0] * (1 - f) + v[1] * f
        st = np.array([k - 1, k])
        left, right = float(lerp(left_fn(st))), float(lerp(right_fn(st)))
        if e["oneway"]:
            if not plus:
                return None
            span = (0.0, 1.0 / n)
        else:
            if n < 2:
                return None
            mid = n // 2
            span = (mid / n, (mid + 1) / n) if plus else (mid / n, (mid - 1) / n)
        xy, nrm = lerp(m.xy[st]), lerp(m.nrm[st])
        return [xy + nrm * (left + (right - left) * x) for x in span]

    def _turn_guides(self, gid, surface_z, inside):
        """New generator: left-turn guide lines (dashed, white) across the junction, from the innermost inbound
        lane of each approach with a stop line and a left turn, at its mouth line, to the innermost outbound
        lane of the leg it turns into, at that leg's mouth line. Dashes that would leave the junction surface
        are left out."""
        m, net = self.m, self.m.net
        keys = self.zone_approaches.get(gid, [])
        half_w, (dash, gap) = J["guide_width_m"] / 2, J["guide_dash_m"]
        shapes, seen = [], set()

        def heading(i, end, s):
            """Unit vector pointing away from the junction along edge i at the distance s."""
            a, c = m.rng(i)
            k = a + int(np.clip(np.searchsorted(m.s[a:c], s), 0, c - a - 1))
            return m.tan[k] * (1.0 if end == 0 else -1.0)
        for i, end in keys:
            cfg = self.approach[(i, end)]
            if not cfg["stop"] or "L" not in cfg["moves"]:
                self.stats[f"guide_skip_{'stop' if not cfg['stop'] else 'L'}"] += 1
                continue
            s_src = cfg["at"](0.0)
            into = -heading(i, end, s_src)
            best, score = None, 1e9
            for j, end_j in keys:
                other = self.approach[(j, end_j)]
                if j == i or other["minor"] or other["interior"] or (net.edges[j]["oneway"] and end_j != 0):
                    continue
                if self.crossing[(j, end_j)] != self.crossing[(i, end)]:
                    continue                                    # a leg of another crossing in the same zone
                d = heading(j, end_j, other["at"](0.0))
                turn = np.degrees(np.arctan2(into[0] * d[1] - into[1] * d[0], into @ d))
                if 30 < turn <= 150 and abs(turn - 90) < score:
                    best, score = (j, end_j, d), abs(turn - 90)
            if best is None:
                self.stats["guide_skip_no_target"] += 1
                continue
            j, end_j, away = best
            src = self._travel_lane(i, s_src, plus=(end == 1))
            dst = self._travel_lane(j, self.approach[(j, end_j)]["at"](0.0), plus=(end_j == 0))
            if src is None or dst is None:
                self.stats["guide_skip_no_lane"] += 1
                continue
            for p0, p1 in zip(src, dst):
                chord = float(np.hypot(*(p1 - p0)))
                if not J["guide_chord_m"][0] <= chord <= J["guide_chord_m"][1]:
                    self.stats["guide_skip_chord"] += 1
                    continue
                c0, c1 = p0 + into * 0.4 * chord, p1 - away * 0.4 * chord       # cubic Bezier, tangent at both mouths
                t = np.linspace(0.0, 1.0, max(int(chord * 4), 8))[:, None]
                curve = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1
                line = shapely.LineString(curve)
                s = gap / 2
                while s + dash <= line.length - gap / 2:
                    # one dash = one quad (two triangles): over 1 m the curve is straight to well under a centimetre
                    q0, q1 = (np.asarray(line.interpolate(x).coords[0]) for x in (s, s + dash))
                    s += dash + gap
                    u = (q1 - q0) / max(float(np.hypot(*(q1 - q0))), 1e-9)
                    n_ = np.array([-u[1], u[0]]) * half_w
                    key = tuple(np.round(np.r_[q0, q1], 1))
                    if key in seen or key[2:] + key[:2] in seen:
                        continue                                # the same dash from another lane pair
                    seen.add(key)
                    poly = shapely.Polygon([q0 - n_, q1 - n_, q1 + n_, q0 + n_])
                    if inside.contains(poly):
                        shapes.append(poly)
                    else:
                        self.stats["guide_dash_off_surface"] += 1
        if shapes:
            self.new_marks[gid] = S.paint_xy(self.b, shapes, surface_z, "marking_white", 0)
            self.changed[gid].append("turn_guide_lines")
            self.stats["turn_guide_dashes"] += len(shapes)

    # ---------------------------------------------------------------- point structures
    def points(self):
        m, b, net = self.m, self.b, self.m.net
        tree = cKDTree(m.xy)
        struct_of_node = defaultdict(set)
        for node, ends in net.node_ends.items():
            for i, _ in ends:
                struct_of_node[node].add(net.edges[i]["struct"])

        def blocked(xy, deck_z, own):
            """Does a road below occupy this spot?"""
            for j in tree.query_ball_point(xy, 30.0):
                ej = m.st["edge"][j]
                if ej == own or m.struct[j] == "tunnel" or m.z[j] > deck_z - 3.0:
                    continue
                d = xy - m.xy[j]
                if abs(d @ m.nrm[j]) < max(m.wl[j], m.wr[j]) + 1.2 and abs(d @ m.tan[j]) < 9.0:
                    return True
            return False

        done_nodes = set()
        for i, e in enumerate(net.edges):
            if self.sink is not None and i % 2000 == 1999:
                self.sink.flush(b)
            a, c = m.rng(i)
            n = c - a
            if e["struct"] == "bridge":
                length = m.s[c - 1]
                span = G["pier_span_ramp_m"] if e["link"] else G["pier_span_m"]
                count = max(int(round(length / span)), 1)
                spots = [(length * j / count, None) for j in range(1, count)]
                for node, at in ((e["a"], 0.0), (e["b"], length)):
                    if struct_of_node[node] == {"bridge"} and node not in done_nodes:
                        done_nodes.add(node)
                        spots.append((at, node))
                in_strip = lambda s_at: self.k0[i] < self.k1[i] and m.s[a + self.k0[i]] <= s_at <= m.s[a + self.k1[i]]
                deck = self.eff[a:c] == "bridge"
                for s_at, node in spots:
                    if not deck[int(np.clip(np.searchsorted(m.s[a:c], s_at), 0, n - 1))]:
                        continue                                # built as open road here (mixed junction zone)
                    for shift in (0.0, 6.0, -6.0, 12.0, -12.0):
                        s_try = float(np.clip(s_at + shift, 0.0, length))
                        xy = np.array([np.interp(s_try, m.s[a:c], m.xy[a:c, 0]), np.interp(s_try, m.s[a:c], m.xy[a:c, 1])])
                        z = float(np.interp(s_try, m.s[a:c], m.z[a:c]))
                        if not blocked(xy, z, i):
                            break
                    else:
                        self.stats["piers_skipped_road_below"] += 1
                        continue
                    k = int(np.clip(np.searchsorted(m.s[a:c], s_try), 0, n - 1))
                    width = m.wl[a + k] + m.wr[a + k]
                    girder = in_strip(s_try) and width >= 2 * (G["girder_inset_m"] + G["girder_taper_m"]) + 1.0
                    soffit = z - (G["girder_depth_m"] if girder else G["deck_slab_m"])
                    base = float(min(self.terrain.sample(self.terrain.dem, xy[None])[0], self.conformed(xy[None])[0]))
                    if S.pier(b, xy, m.tan[a + k], width, soffit, base, m.cross[a + k]):
                        self.stats["piers"] += 1
                    else:
                        self.stats["piers_skipped_low"] += 1
            if e["expressway"] and e["struct"] != "tunnel":
                length = m.s[c - 1]
                for s_at in np.arange(G["light_spacing_m"] / 2, length, G["light_spacing_m"]):
                    k = int(np.clip(np.searchsorted(m.s[a:c], s_at), 1, n - 1))
                    f = (s_at - m.s[a + k - 1]) / max(m.s[a + k] - m.s[a + k - 1], 1e-6)
                    st0, st1 = a + k - 1, a + k
                    xy = m.xy[st0] * (1 - f) + m.xy[st1] * f
                    nr = m.nrm[st0] * (1 - f) + m.nrm[st1] * f
                    wr = m.wr[st0] * (1 - f) + m.wr[st1] * f
                    z = m.z[st0] * (1 - f) + m.z[st1] * f - (m.cross[st0] * (1 - f) + m.cross[st1] * f) * wr
                    p = xy - nr * (wr - 0.15)
                    b.instances.append(("light", float(p[0]), float(p[1]), float(z), float(np.arctan2(nr[1], nr[0]))))
                    self.stats["lights"] += 1
        # abutments where a deck begins or ends (at the first / last station that is actually built as deck)
        for st_idx, direction, i in self.ends["abutments"]:
            S.abutment(b, m, st_idx, direction, -G["deck_slab_m"], self.conformed)
            self.stats["abutments"] += 1
        # tubes the terrain cannot cover: exposed cut-and-cover box
        for i, r0, r1 in getattr(self, "exposed", []):
            idx = np.arange(m.ptr[i] + r0, m.ptr[i] + r1 + 1)
            S.tube_box(b, self.coll(i), m, idx, S.crown(float((m.wl[idx] + m.wr[idx]).mean() / 2), self.bored[i]), self.conformed)
            self.stats["tube_box_runs"] += 1
        # portals: head walls, wing walls, aprons and backfill (srg.earthwork)
        self.work.build_portals(b, self.coll)
        self.stats["portals"] = len(self.work.portals)
        self.stats["wing_walls"] = int(self.work.stats["wing_walls"])
        self.stats["open_tunnel_ends"] = len(self.ends["open_tunnel_ends"])

    # ---------------------------------------------------------------- what the terrain must give way to
    def fit_terrain(self):
        """Fitted terrain (srg.earthwork) and the polygons cut out of the terrain mesh: open cuts towards
        underpasses (U-type trench between retaining walls) and the works in front of and behind portals."""
        m = self.m
        self.work.fit()
        polys = []
        for i, e in enumerate(m.net.edges):
            a, c = m.rng(i)
            flag = self.trench[a:c] & (self.eff[a:c] == "ground")
            if not flag.any():
                continue
            for s0, s1, f in _runs(flag):
                lo, hi = max(s0 - 1, 0), min(s1, c - a - 1)
                if f and hi > lo:
                    polys.append(surface.ribbon(m, i, lo, hi, 0.5))
        self.exposed = self.work.exposed_tubes()          # tube stations the terrain cannot cover
        for i, r0, r1 in self.exposed:
            if r1 > r0:
                polys.append(surface.ribbon(m, i, r0, r1, G["tunnel_shell_m"]))
        portal_holes = self.work.build_zones()
        if portal_holes:
            self.no_skirt = shapely.unary_union(portal_holes)
            shapely.prepare(self.no_skirt)
        union = shapely.unary_union([shapely.make_valid(p) for p in polys + portal_holes]) if polys or portal_holes else shapely.Polygon()
        union = union.buffer(0.02, join_style="mitre").buffer(-0.02, join_style="mitre")   # no slivers where holes meet
        self.holes = [p for p in shapely.get_parts(union) if p.geom_type == "Polygon" and p.area > 1.0]
        self.stats["terrain_holes"] = len(self.holes)
        self.stats["terrain_hole_area_m2"] = int(sum(p.area for p in self.holes))
        for k, v in self.work.stats.items():
            self.stats[k] = int(v)
        return self.work.height, self.holes


def build(m, terrain, noise_lines=None, sink=None):
    asm = Assembly(m, terrain, noise_lines)
    asm.sink = sink
    asm.stats["junction_cluster_links"] = int(getattr(m, "cluster_links", 0))
    asm.stats["junction_reach_carried"] = int(getattr(m, "reach_carried", 0))
    asm.stats["crossing_joins_free"] = int(getattr(m, "joins_free", 0))
    asm.stats["crossing_joins_kept"] = int(getattr(m, "joins_kept", 0))
    asm.stats["crossing_pairs_continued"] = int(getattr(m, "pairs_continued", 0))
    asm.stats["edge_points_unfolded"] = int(getattr(m, "unfolded", 0))
    asm.fit_terrain()
    asm.junction_plan()
    asm.strips()
    asm.approach_markings()
    asm.patches()
    asm.points()
    if sink is not None:
        sink.flush(asm.b)
    return asm
