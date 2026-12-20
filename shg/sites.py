"""Site assembly: registry item -> OSM geometry -> models -> web tiles, per-site files, manifest, registry.

Ownership of buildings: a building whose footprint contains the official point of a single-building item (e.g.
국보 근정전), or carries its name, belongs to that item: the item's official description gives its roof form,
bays and storeys. A site item with a boundary (e.g. 사적 경복궁) contains every building inside it; its site file
holds all of them, but each building is modelled once.

Every model piece is a 'feature' with a key; the web tiles carry a feature table so a click can be traced back to
the registry item, its OSM element and the provenance of each value.
"""
import json
import re
import shutil
import time
from collections import defaultdict

import numpy as np
import shapely
import shapely.ops
from shapely import affinity
from shapely.geometry import LineString, Polygon

from stg.config import E0, N0
from . import ancient, glb, khs, modern, nature, osm, props, registry, terrain, textures, timber, tombs, walls
from .config import H, OUT, SITES
from .mesh import Builder

TILE = 250.0
LOD_DISTANCES = [450.0, 1600.0, 6000.0]
MAX_PIECE_M = 200.0
CONTEXT_RE = re.compile(H["context_names"])
MODERN_RE = re.compile(H["modern_names"])
OSM_ROOF = {"hipped-and-gabled": "paljak", "half-hipped": "paljak", "hipped": "ujingak", "gabled": "matbae",
            "pyramidal": "pyramid"}
WALL_SITE_WORDS = [("풍납", "KHS-13-11"), ("몽촌", "KHS-13-297"), ("탕춘", "KHS-13-573"), ("아차산", "KHS-13-234"),
                   ("호암", "KHS-13-343"), ("한양도성", "KHS-13-10"), ("서울성곽", "KHS-13-10"), ("서울 성곽", "KHS-13-10")]
TIMBER_KINDS = {"palace", "shrine", "altar", "temple", "royal_tomb", "hanok", "city_gate"}
BUILDING_KINDS = ("timber", "modern", "arch", "pit_house", "context")       # feature kinds that are buildings


def bl(geom):
    return affinity.translate(geom, -E0, -N0)


class World:
    """All OSM features in the Blender frame, sorted by role, with spatial indexes."""

    def __init__(self):
        feats = {}
        for name in ("heritage", "features"):
            try:
                for f in osm.load(name):
                    f.geom = bl(f.geom)
                    feats[f.ref] = f
            except FileNotFoundError:
                print(f"  (no osm_{name}.json)")
        self.f = feats
        polys = lambda f: f.geom.geom_type in ("Polygon", "MultiPolygon")
        self.buildings = [f for f in feats.values() if polys(f) and "building" in f.tags and f.geom.area >= 4.0]
        # an outline drawn round a whole compound and tagged as a building (OSM w184444070, 운현궁's wall line)
        # holds separate buildings round open courts: it is not one building - modelled, it would roof every
        # building inside it. An outline whose inner pieces fill it (a gate drawn inside its 행각, 숭례문's
        # parts, 집옥재 with its attached halls) or a small one is a real building and stays.
        mc = H["match"]
        pts = shapely.STRtree([f.geom.representative_point() for f in self.buildings])
        self.compounds = []
        for f in self.buildings:
            if f.geom.area < mc["compound_min_m2"]:
                continue
            inner = [self.buildings[j].geom for j in pts.query(f.geom, predicate="contains")
                     if self.buildings[j] is not f and self.buildings[j].geom.area < 0.5 * f.geom.area]
            if len(inner) >= mc["compound_min_buildings"] and \
                    shapely.unary_union(inner).intersection(f.geom).area < mc["compound_max_cover"] * f.geom.area:
                self.compounds.append(f)
        drop = {id(f) for f in self.compounds}
        self.buildings = [f for f in self.buildings if id(f) not in drop]
        self.parts = [f for f in feats.values() if polys(f) and "building:part" in f.tags]
        self.tombs = [f for f in feats.values() if polys(f) and f.tags.get("historic") == "tomb"]
        lines = lambda f: f.geom.geom_type in ("LineString", "MultiLineString")
        self.walls = [f for f in feats.values() if lines(f)
                      and (f.tags.get("barrier") in ("wall", "city_wall") or f.tags.get("historic") == "citywalls"
                           or re.search(r"한양도성|서울성곽|토성|산성", f.name) and "highway" not in f.tags)]
        self.embankments = [f for f in feats.values() if lines(f) and f.tags.get("man_made") == "embankment"
                            and not f.name and f.geom.length > 150]
        self.castles = [f for f in feats.values() if f.geom.geom_type in ("Polygon", "MultiPolygon")
                        and f.tags.get("historic") == "castle" and f.tags.get("castle_type") != "palace"]
        # candidate site boundaries: named areas that are not buildings, tombs or water, and big enough to hold a site
        self.areas = [f for f in feats.values() if polys(f) and f.name and "building" not in f.tags
                      and f.tags.get("historic") != "tomb" and f.geom.area >= 1500]
        self.nodes = [f for f in feats.values() if f.type == "node" and f.name]
        self.b_tree = shapely.STRtree([f.geom for f in self.buildings])
        self.a_tree = shapely.STRtree([f.geom for f in self.areas]) if self.areas else None

    def buildings_in(self, poly):
        idx = self.b_tree.query(poly, predicate="intersects")
        out = []
        for i in idx:
            b = self.buildings[i]
            if poly.contains(b.geom.representative_point()):
                out.append(b)
        return out

    def buildings_near(self, xy, r):
        idx = self.b_tree.query(shapely.Point(xy).buffer(r))
        return [self.buildings[i] for i in idx]

    def areas_near(self, xy, r):
        if self.a_tree is None:
            return []
        return [self.areas[i] for i in self.a_tree.query(shapely.Point(xy).buffer(r))]


def largest(geom):
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    return geom


BUSINESS_KEYS = ("shop", "amenity", "office", "craft", "brand", "healthcare")


def place_named(item_name, b):
    """True for an OSM building that only borrows the item's name as a place name: a business whose name holds
    the whole official name and more ('옥바 독립문점', a café beside 독립문). Name similarity alone rates it a
    full match. The site's own facilities ('흥인지문 관리소', context_names) are not such businesses."""
    a, n = osm.norm(item_name), osm.norm(b.name)
    return bool(a) and a in n and len(n) > len(a) and any(k in b.tags for k in BUSINESS_KEYS) \
        and not CONTEXT_RE.search(b.name)


def _osm_number(value, pattern):
    nums = [float(m) for m in re.findall(pattern, str(value or ""))]
    return max(nums) if nums else None


def era_mismatch(item, b):
    """Why OSM building b cannot be a modern-era item's building, or None (config match.era_check): an owner's
    newer tower that kept the name (동아일보사 w223166193 beside the 1926 사옥) is not the listed building."""
    ec = H["match"].get("era_check")
    if not ec or not item.get("year") or not (item["category"] == "F" or item["class"][0] == "등록문화유산"):
        return None
    levels = _osm_number(b.tags.get("building:levels"), r"\d+(?:\.\d+)?")
    if levels and item["year"] < ec["max_levels_before_year"] and levels > ec["max_levels"]:
        return f"{levels:g} floors in OSM; a building of {item['year']} has at most {ec['max_levels']}"
    start = _osm_number(b.tags.get("start_date"), r"(?<!\d)\d{4}(?!\d)")
    if start and start > item["year"] + ec["max_years_after"]:
        return f"OSM start_date {start:.0f}, item built {item['year']}"
    return None


# --------------------------------------------------------------------------------------------- matching

def resolve_sites(world, reg):
    """For every registry item: boundary, member buildings, own building, match method."""
    recs = khs.load()
    plan = {}
    owner = {}                                   # building ref -> item id
    # pass 1: single-building items (their own footprint)
    for item in reg:
        if not item["tm"]:
            continue
        xy = np.array(item["tm"]) - [E0, N0]
        cfg = SITES.get(item["id"], {})
        p = shapely.Point(xy)
        mcode = item["class"][2]
        own, method, rejected = None, None, {}
        building_like = mcode in H["match"]["building_mcodes"] or item["designation"] in ("국보", "보물") and \
            item["class"][0] == "유적건조물"
        cands = world.buildings_near(xy, H["match"]["search_m"])
        named = sorted(((osm.similarity(item["name"], b.name), -b.geom.distance(p), b) for b in cands if b.name),
                       key=lambda x: (x[0], x[1]), reverse=True)
        for sim, neg_d, b in named:
            if sim < max(H["match"]["min_name_similarity"], 0.6):
                break
            if place_named(item["name"], b) and not b.geom.contains(p):
                continue
            why = era_mismatch(item, b)
            if why:
                rejected[b.ref] = dict(osm=b.ref, name=b.name, reason=why)
                continue
            # a short generic OSM name inside a long official name ('본관', '기념관', a temple name inside a statue's
            # name) only counts when the official point is on that building
            short = osm.norm(b.name)
            generic = short in osm.norm(item["name"]) and len(short) < 0.5 * len(osm.norm(item["name"]))
            if -neg_d < (15 if generic else 80):
                own, method = b, "osm_name"
                break
        if own is None and building_like and cfg.get("kind") not in ("palace", "shrine", "royal_tomb", "city_wall",
                                                                     "earthwork", "fortress", "prehistoric", "ancient_tombs",
                                                                     "altar", "temple"):
            # an artefact kept inside a museum is not that museum: buildings listed as exhibit_buildings (optional)
            # never become an item's own building through the official point alone
            inside = [b for b in cands if b.geom.contains(p) and b.ref not in H["match"].get("exhibit_buildings", ())]
            for b in inside:
                why = era_mismatch(item, b)
                if why:
                    rejected[b.ref] = dict(osm=b.ref, name=b.name, reason=why)
            inside = [b for b in inside if b.ref not in rejected]
            if inside:
                own, method = min(inside, key=lambda b: b.geom.area), "point_in_footprint"
        if own is not None and own.ref not in owner:
            owner[own.ref] = item["id"]
        plan[item["id"]] = dict(item=item, xy=xy, cfg=cfg, own=own, method=method, boundary=None, members=[],
                                rejected=rejected)
    # pass 2: site boundaries and their members
    for iid, pl in plan.items():
        cfg, xy = pl["cfg"], pl["xy"]
        if not cfg:
            continue
        bnd, bsrc = None, None
        if cfg.get("boundary") and cfg["boundary"] in world.f:
            g = world.f[cfg["boundary"]].geom
            if g.geom_type == "LineString" and g.is_closed:          # a palace wall drawn as one closed way
                g = Polygon(g.coords)
            if g.geom_type in ("Polygon", "MultiPolygon"):
                bnd, bsrc = g, f"osm {cfg['boundary']}"
        if bnd is None and cfg.get("boundary_name"):
            pat = re.compile(cfg["boundary_name"])
            cands = [a for a in world.areas_near(xy, cfg.get("radius_m", 300)) if pat.search(a.name)]
            if cands:
                a = max(cands, key=lambda a: (a.geom.contains(shapely.Point(xy)), a.geom.area))
                bnd, bsrc = a.geom, f"osm {a.ref} ({a.name})"
        if bnd is None and cfg.get("radius_m") and cfg.get("kind") not in ("city_wall", "earthwork", "modern", "city_gate",
                                                                            "fortress"):
            cands = [a for a in world.areas_near(xy, cfg["radius_m"]) if osm.similarity(pl["item"]["name"], a.name) >= 0.6]
            if cands:
                a = max(cands, key=lambda a: a.geom.area)
                bnd, bsrc = a.geom, f"osm {a.ref} ({a.name}, name match)"
        if bnd is None and cfg.get("kind") == "royal_tomb" and iid in H["tombs"]:
            circle = shapely.Point(xy).buffer(cfg.get("radius_m", 400))
            refs = [m["osm"] for m in H["tombs"][iid]["mounds"] if m["osm"] in world.f]
            parts = [world.f[r].geom.buffer(140) for r in refs]
            parts += [b.geom.buffer(70) for b in world.buildings_near(xy, cfg.get("radius_m", 400))
                      if "정자각" in b.name or b.tags.get("building") == "temple"]
            if parts:
                bnd = shapely.unary_union(parts).intersection(circle)
                bsrc = "synthetic: 140 m around the mounds + 70 m around the shrine (no OSM site polygon; not a site boundary)"
                pl["synthetic"] = True
        if bnd is not None:
            bnd = bnd.buffer(0)
            pl["boundary"], pl["boundary_source"] = bnd, bsrc
            pl["members"] = world.buildings_in(bnd.buffer(1.0))
        elif cfg.get("kind") in ("modern", "hanok", "city_gate"):
            # no boundary: buildings named like the item near its point, plus the one under the point
            r = cfg.get("radius_m", 100)
            p = shapely.Point(xy)
            ms = [b for b in world.buildings_near(xy, r) if b.name and osm.similarity(pl["item"]["name"], b.name) >= 0.5
                  and not (place_named(pl["item"]["name"], b) and not b.geom.contains(p))]
            ms += [b for b in world.buildings_near(xy, 5) if b.geom.contains(p)]
            if not ms:
                near = sorted(world.buildings_near(xy, 15), key=lambda b: b.geom.distance(p))
                if near:
                    ms.append(near[0])
                    pl["method"] = pl["method"] or "nearest_footprint_15m"
            if pl["own"] is not None:
                ms.append(pl["own"])
            for b in ms:
                why = era_mismatch(pl["item"], b)
                if why:
                    pl["rejected"][b.ref] = dict(osm=b.ref, name=b.name, reason=why)
            pl["members"] = list({b.ref: b for b in ms if b.ref not in pl["rejected"]}.values())
        for b in pl["members"]:
            owner.setdefault(b.ref, iid)
    return plan, owner


# --------------------------------------------------------------------------------------------- building specs

def site_kind(pl):
    cfg = pl["cfg"]
    if cfg.get("kind"):
        return cfg["kind"]
    item = pl["item"]
    cat = item["category"]
    if cat == "F" or item["class"][0] == "등록문화유산":
        return "modern"
    if item["class"][2] == "주거건축":
        return "hanok"
    if item["class"][1] == "종교신앙":
        return "temple"
    return "palace" if cat in ("A",) else "generic"


def timber_spec(b, owner_item, container_kind):
    """Roof form, bays, storeys... for one traditional building, with the source of each value."""
    src = {}
    facts = {}
    if owner_item is not None:
        rec = khs.load().get(owner_item["id"])
        if rec is not None:
            facts = khs.building_facts(rec["content"])
    name = b.name or ""
    ov = H["buildings"].get(name) or next((v for k, v in H["buildings"].items()
                                           if k != "note" and isinstance(v, dict) and len(k) >= 2 and k in name), {})
    spec = {}
    for key in ("roof", "storeys", "bays"):
        if key in facts:
            spec[key] = facts[key]["value"]
            src[key] = "official: " + facts[key]["source"][:90]
        elif key in ov:
            spec[key] = ov[key]
            src[key] = "config: " + ov.get("source", "override")
    for key in ("wolldae", "dapo", "pavilion", "stone_pillars", "gate", "gate_base", "gate_base_h"):
        if key in ov:
            spec[key] = ov[key]
            src[key] = "config: " + ov.get("source", "override")
    if "bays_front" in ov and "bays" not in spec:
        spec["bays_front"] = ov["bays_front"]
        src["bays"] = "config: " + ov.get("source", "")
    if "roof" not in spec and b.tags.get("roof:shape") in OSM_ROOF:
        spec["roof"] = OSM_ROOF[b.tags["roof:shape"]]
        src["roof"] = "osm roof:shape"
    poly = largest(b.geom)
    _, _, L, D, _ = timber.mrr_frame(poly)
    gateish = name.endswith("문") or b.tags.get("building") in ("gate", "gatehouse", "city_gate") or \
        b.tags.get("historic") == "city_gate"
    if "storeys" not in spec and gateish and b.tags.get("building:levels") in ("2",):
        spec["storeys"] = 2
        src["storeys"] = "osm building:levels"
    storeys = int(spec.get("storeys", 1))
    if "roof" not in spec:
        if "정자각" in name:
            spec["roof"] = "matbae"
        elif gateish:
            spec["roof"] = "ujingak" if storeys >= 2 else "matbae"
        elif re.search(r"재실|수복방|수라간|전사청|행각|월랑", name) or L / max(D, 0.1) > 3.2:
            spec["roof"] = "matbae"
        else:
            spec["roof"] = "paljak"
        src["roof"] = "default by building type (estimate)"
    if "정자각" in name or (container_kind == "royal_tomb" and b.tags.get("building") == "temple"):
        spec["jeongjagak"] = True
    if gateish and container_kind not in ("city_gate",) and "gate_base" not in spec:
        spec["gate"] = True
    if spec.get("bays_front"):
        nf = spec.pop("bays_front")
        spec["bays"] = [nf, max(1, int(round((D - 3) / 3.0)))]
    pav = spec.get("pavilion") or (re.search(r"정$|루$|각$", name) and poly.area < 90 and "비각" not in name
                                   and spec["roof"] in ("paljak", "hexagonal", "octagonal"))
    spec["pavilion"] = bool(pav)
    spec["floors"] = storeys
    spec["roofs"] = 2 if storeys >= 2 and not spec["pavilion"] and spec["roof"] in ("paljak", "ujingak") else 1
    if spec["roof"] in ("hexagonal", "octagonal"):
        spec["roofs"] = 1
    if "dapo" not in spec:
        spec["dapo"] = bool(name.endswith("전") and poly.area > 250)
    spec["role"] = "hall" if name.endswith("전") else "house"
    return spec, src


# --------------------------------------------------------------------------------------------- the build

class Collector:
    def __init__(self):
        self.features = {}               # key -> metadata
        self.chunks = defaultdict(list)  # key -> [Chunk]
        self.anchor = {}                 # key -> (x, y) for tiling
        self.instances = []              # [kind, x, y, z, heading, scale, site id]
        self.site_keys = defaultdict(set)

    def add(self, key, builder, meta, anchor, sites):
        if key in self.features:
            for s in sites:
                self.site_keys[s].add(key)
            return
        for c in builder.chunks:
            c.feature = key
        self.chunks[key] += builder.chunks
        self.features[key] = meta
        self.anchor[key] = anchor
        for s in sites:
            self.site_keys[s].add(key)


def split_line(line, max_len=MAX_PIECE_M):
    n = max(1, int(np.ceil(line.length / max_len)))
    return [shapely.ops.substring(line, line.length * k / n, line.length * (k + 1) / n) for k in range(n)]


def build(only=None, verbose=True):
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    reg = registry.build()
    reg_by_id = {r["id"]: r for r in reg}
    world = World()
    plan, owner = resolve_sites(world, reg)
    C = Collector()
    status = {}

    def item_of(iid):
        return reg_by_id.get(iid)

    def do_building(b, container_id, kind):
        """Model one OSM building (once), owned by owner[b.ref] or the container."""
        oid = owner.get(b.ref, container_id)
        key = f"{oid}|{b.ref}"
        sites = {container_id, oid}
        if key in C.features:
            C.add(key, None, None, None, sites)
            return key
        poly = largest(b.geom)
        if not poly.is_valid or poly.area < 4:
            return None
        name = b.name or ""
        B = Builder(feature=key)
        meta = dict(item=oid, site=container_id, osm=b.ref, name=name)
        own_item = item_of(oid) if oid != container_id or plan.get(oid, {}).get("own") is b else None
        style_key = name if name in modern.STYLES else plan.get(container_id, {}).get("cfg", {}).get("code")
        if CONTEXT_RE.search(name) and kind != "modern":
            meta.update(kind="context", model=modern.building(B, poly, b.tags, context=True))
        elif kind == "prehistoric":
            circ = 4 * np.pi * poly.area / max(poly.length, 1e-9) ** 2
            if poly.area < 90 and circ > 0.6:
                meta.update(kind="pit_house", model=ancient.pit_house(B, poly))
            else:
                meta.update(kind="context", model=modern.building(B, poly, b.tags, context=True))
        else:
            facts, rec = {}, None
            if own_item is not None:
                rec = khs.load().get(own_item["id"])
                facts = khs.building_facts(rec["content"]) if rec else {}
            facts_roof = facts.get("roof")
            # a building counted in bays (칸) is a traditional timber building, even on a modern site (우정총국);
            # so is a house the official text calls a 한옥 (1930s urban hanok, 해공신익희가옥);
            # a roof form alone (대한의원 '우진각') only sets the roof of a modern building
            hanok_house = own_item is not None and own_item["class"][2] == "주거건축" and rec is not None \
                and "한옥" in rec["content"]
            traditional = "bays" in facts or (facts_roof is not None and (kind != "modern" or hanok_house))
            modern_like = kind == "modern" or MODERN_RE.search(name) or \
                b.tags.get("building") in ("greenhouse", "church", "cathedral", "train_station", "commercial", "office") or \
                b.tags.get("building:material") in ("brick", "stone", "concrete")
            if kind == "modern" and iid_arch(oid):
                h = modern.parse_m(b.tags.get("height")) or H["arch_monuments"][oid]["height_m"]
                meta.update(kind="arch", model=modern.arch_monument(B, poly, h))
            elif modern_like and not traditional:
                tags = dict(b.tags)
                if facts_roof and "roof:shape" not in tags:
                    tags["roof:shape"] = {"ujingak": "hipped", "paljak": "hipped", "matbae": "gabled"}.get(facts_roof["value"], "hipped")
                m = modern.building(B, poly, tags, style_key=style_key)
                if m and facts_roof and "roof:shape" not in b.tags:
                    m["sources"]["roof"] = "official: " + facts_roof["source"][:90]
                meta.update(kind="modern", model=m)
            elif kind in TIMBER_KINDS or kind in ("generic", "modern") or traditional:
                spec, src = timber_spec(b, own_item, kind)
                core, thin = timber.split_thick(poly) if (spec.get("gate_base") or b.tags.get("historic") == "city_gate") else (poly, [])
                m = timber.building(B, core, spec)
                for tp in thin:
                    walls.thin_polygon_wall(B, tp)
                meta.update(kind="timber", spec={k: v for k, v in spec.items()}, sources=src, model=m,
                            split_walls=len(thin))
            else:
                meta.update(kind="modern", model=modern.building(B, poly, b.tags, style_key=style_key))
        c = np.array(poly.centroid.coords[0])
        C.add(key, B, meta, c, sites)
        return key

    def iid_arch(oid):
        return oid in H.get("arch_monuments", {})

    # ---------------------------------------------------------------- sites with buildings
    for iid, pl in plan.items():
        if only and pl["cfg"].get("code") not in only and iid not in only:
            continue
        kind = site_kind(pl)
        members = list(pl["members"])
        if pl["own"] is not None and pl["own"] not in members:
            members.append(pl["own"])
        if not members and kind not in ("royal_tomb", "earthwork", "city_wall", "ancient_tombs", "fortress"):
            continue
        t0 = time.time()
        keys = [k for k in (do_building(b, iid, kind) for b in members) if k]
        status[iid] = dict(buildings=len(keys))
        if verbose and (pl["cfg"] or len(keys) > 3):
            print(f"  {pl['item']['name']}: {len(keys)} buildings ({time.time() - t0:.1f}s)")

    # ---------------------------------------------------------------- walls inside sites (담장)
    wall_tree = shapely.STRtree([w.geom for w in world.walls])
    used_walls = set()
    for iid, pl in plan.items():
        if pl["boundary"] is None or (only and pl["cfg"].get("code") not in only):
            continue
        kind = site_kind(pl)
        if kind not in ("palace", "shrine", "altar", "temple", "royal_tomb", "hanok"):
            continue
        area = pl["boundary"].buffer(3)
        n = 0
        for i in wall_tree.query(area, predicate="intersects"):
            w = world.walls[i]
            if w.tags.get("barrier") != "wall":
                continue
            g = w.geom.intersection(area)
            for k, part in enumerate(g.geoms if hasattr(g, "geoms") else [g]):
                if part.geom_type != "LineString" or part.length < 2:
                    continue
                for j, piece in enumerate(split_line(part)):
                    key = f"{iid}|{w.ref}#{k}.{j}"
                    B = Builder(feature=key)
                    m = walls.garden_wall(B, piece, "palace_wall" if kind in ("palace", "shrine", "altar") else "garden_wall")
                    C.add(key, B, dict(item=iid, site=iid, osm=w.ref, kind="wall", model=m), np.array(piece.interpolate(0.5, normalized=True).coords[0]), {iid})
                    n += 1
            used_walls.add(w.ref)
        status.setdefault(iid, {})["walls"] = n

    # ---------------------------------------------------------------- city / fortress walls and earthworks
    named_hy = [w for w in world.walls if re.search("한양도성|서울성곽|서울 성곽", w.name)]
    hy_union = shapely.unary_union([w.geom for w in named_hy]) if named_hy else None
    centre = np.array(hy_union.centroid.coords[0]) if hy_union is not None else None
    wall_sites = {k: plan[k] for k in plan if site_kind(plan[k]) in ("city_wall", "earthwork", "fortress")}
    for w in world.walls:
        if w.tags.get("barrier") == "wall" or w.ref in used_walls:
            continue
        site = next((sid for word, sid in WALL_SITE_WORDS if word in w.name), None)
        if site is None and hy_union is not None and w.geom.distance(hy_union) < 1500:
            site = "KHS-13-10"
        if site is None:
            near = [(w.geom.distance(shapely.Point(pl["xy"])), sid) for sid, pl in wall_sites.items()]
            near = [x for x in near if x[0] < 1200]
            site = min(near)[1] if near else "OSM-walls"
        if only and plan.get(site, {}).get("cfg", {}).get("code") not in only:
            continue
        kind = site_kind(plan[site]) if site in plan else "fortress"
        for k, part in enumerate(w.geom.geoms if hasattr(w.geom, "geoms") else [w.geom]):
            for j, piece in enumerate(split_line(part)):
                key = f"{site}|{w.ref}#{k}.{j}"
                B = Builder(feature=key)
                render = plan[site]["cfg"].get("wall_render") if site in plan else None
                if kind == "earthwork" or render == "earthwork":
                    width = plan[site]["cfg"].get("wall_width_m", 40.0 if site == "KHS-13-11" else 30.0) if site in plan else 30.0
                    m = walls.earthwork(B, piece, width)
                    if render == "earthwork":
                        m["note"] = plan[site]["cfg"].get("wall_note", "")
                    fk = "earthwork"
                else:
                    m = walls.fortress_wall(B, piece, "city_wall" if site == "KHS-13-10" else "fortress",
                                            centre if site == "KHS-13-10" else None)
                    fk = "city_wall"
                C.add(key, B, dict(item=site, site=site, osm=w.ref, name=w.name, kind=fk, model=m),
                      np.array(piece.interpolate(0.5, normalized=True).coords[0]), {site})
        status.setdefault(site, {}).setdefault("wall_lines", 0)
        status[site]["wall_lines"] += 1

    # unnamed embankments inside an earthwork site's radius: taken as its rampart (unverified match)
    for sid, pl in wall_sites.items():
        if site_kind(pl) != "earthwork" or (only and pl["cfg"].get("code") not in only):
            continue
        if any(re.search(w, "|".join(x.name for x in world.walls)) for w, s_ in WALL_SITE_WORDS if s_ == sid):
            named = [x for x in world.walls if any(w in x.name for w, s_ in WALL_SITE_WORDS if s_ == sid)]
            if named:
                continue
        circle = shapely.Point(pl["xy"]).buffer(pl["cfg"].get("radius_m", 800))
        for e in world.embankments:
            if not circle.contains(e.geom.interpolate(0.5, normalized=True)):
                continue
            for j, piece in enumerate(split_line(e.geom)):
                key = f"{sid}|{e.ref}#0.{j}"
                B = Builder(feature=key)
                m = walls.earthwork(B, piece, 30.0)
                m["match"] = "unnamed OSM embankment inside the site radius, taken as the rampart (unverified)"
                C.add(key, B, dict(item=sid, site=sid, osm=e.ref, kind="earthwork", model=m),
                      np.array(piece.interpolate(0.5, normalized=True).coords[0]), {sid})
            status.setdefault(sid, {}).setdefault("wall_lines", 0)
            status[sid]["wall_lines"] += 1
    for sid, pl in wall_sites.items():
        if site_kind(pl) != "fortress" or (only and pl["cfg"].get("code") not in only):
            continue
        circle = shapely.Point(pl["xy"]).buffer(max(pl["cfg"].get("radius_m", 300), 300))
        for c in world.castles:
            if not circle.intersects(c.geom) or osm.similarity(pl["item"]["name"], c.name) < 0.5:
                continue
            key = f"{sid}|{c.ref}"
            B = Builder(feature=key)
            m = walls.thin_polygon_wall(B, largest(c.geom), "fortress")
            m["note"] = "OSM historic=castle 도형을 성벽 면으로 압출(복원 구간으로 보임, 미검증)"
            C.add(key, B, dict(item=sid, site=sid, osm=c.ref, name=c.name, kind="city_wall", model=m),
                  np.array(largest(c.geom).centroid.coords[0]), {sid})
            owner[c.ref] = sid
            status.setdefault(sid, {})["castle_polygons"] = status.get(sid, {}).get("castle_polygons", 0) + 1

    # city gates standing on the walls but without their own registry item (숙정문, 혜화문, 광희문, 홍지문 ...)
    for b in world.buildings:
        if b.tags.get("historic") != "city_gate" or b.ref in owner:
            continue
        if hy_union is None or b.geom.distance(hy_union) > 80:
            site = "KHS-13-573" if "탕춘" in b.name or "홍지문" in b.name else None
        else:
            site = "KHS-13-10"
        if site is None or (only and plan.get(site, {}).get("cfg", {}).get("code") not in only):
            continue
        owner[b.ref] = site
        do_building(b, site, "city_gate")

    # ---------------------------------------------------------------- royal tombs
    for iid, tcfg in H["tombs"].items():
        pl = plan.get(iid)
        if pl is None or (only and pl["cfg"].get("code") not in only):
            continue
        area = pl["boundary"] if pl["boundary"] is not None else shapely.Point(pl["xy"]).buffer(pl["cfg"].get("radius_m", 400))
        mounds = []
        tomb_polys = [t for t in world.tombs if t.geom.intersects(area.buffer(50))]
        for mc in tcfg["mounds"]:
            ref = mc["osm"]
            if ref in world.f:
                g = world.f[ref].geom
            else:
                cands = sorted(tomb_polys, key=lambda t: t.geom.distance(shapely.Point(pl["xy"])))
                taken = {m["ref"] for m in mounds}
                cands = [t for t in cands if t.ref not in taken]
                if not cands:
                    continue
                g, ref = cands[0].geom, cands[0].ref
            g = largest(g)
            mounds.append(dict(name=mc["name"], xy=np.array(g.centroid.coords[0]), radius=float(np.sqrt(g.area / np.pi)),
                               cfg=mc, ref=ref))
        shrines = [np.array(largest(b.geom).centroid.coords[0]) for b in world.buildings_in(area.buffer(80))
                   if "정자각" in b.name or b.tags.get("building") == "temple"]
        rec = khs.load().get(iid)
        facts = khs.tomb_facts(rec["content"]) if rec else {}
        # one feature per group of mounds (쌍릉 / 동원이강릉 hills far apart stream with their own tile)
        groups = []
        for m in mounds:
            for g in groups:
                if min(np.linalg.norm(m["xy"] - o["xy"]) for o in g) < 22:
                    g.append(m)
                    break
            else:
                groups.append([m])
        n_inst = 0
        for k, g in enumerate(groups):
            key = f"{iid}|tombs#{k}"
            B = Builder(feature=key)
            inst, meta = tombs.build_site(B, iid, g, shrines, facts)
            C.add(key, B, dict(item=iid, site=iid, kind="royal_tomb", name=" · ".join(m["name"] for m in g), mounds=meta,
                               source=tcfg["source"]), np.mean([m["xy"] for m in g], axis=0), {iid})
            for r in inst:
                C.instances.append(r + [iid])
            n_inst += len(inst)
        status.setdefault(iid, {}).update(mounds=len(mounds), sculptures=n_inst, shrines=len(shrines))
        if verbose:
            print(f"  {pl['item']['name']}: {len(mounds)} mounds, {n_inst} sculptures, {len(shrines)} shrine(s)")

    # ---------------------------------------------------------------- ancient tombs (석촌동 stepped, 방이동 mounds)
    for iid, pl in plan.items():
        if site_kind(pl) != "ancient_tombs" or (only and pl["cfg"].get("code") not in only):
            continue
        area = pl["boundary"] if pl["boundary"] is not None else shapely.Point(pl["xy"]).buffer(pl["cfg"].get("radius_m", 250))
        n = 0
        for t in world.tombs:
            if not area.buffer(20).intersects(t.geom):
                continue
            g = largest(t.geom)
            key = f"{iid}|{t.ref}"
            B = Builder(feature=key)
            rect = g.minimum_rotated_rectangle
            square = g.area / max(rect.area, 1e-9) > 0.9 and 4 * np.pi * g.area / g.length ** 2 < 0.85
            m = ancient.stepped_tomb(B, g) if square else ancient.earth_mound(B, np.array(g.centroid.coords[0]),
                                                                             float(np.sqrt(g.area / np.pi)))
            C.add(key, B, dict(item=iid, site=iid, osm=t.ref, name=t.name, kind="ancient_tomb", model=m),
                  np.array(g.centroid.coords[0]), {iid})
            n += 1
        status.setdefault(iid, {})["ancient_tombs"] = n

    # ---------------------------------------------------------------- ground surfaces and trees
    for iid, pl in plan.items():
        if pl["boundary"] is None or (only and pl["cfg"].get("code") not in only):
            continue
        kind = site_kind(pl)
        gk = pl["cfg"].get("ground", "none")
        bnd = largest(pl["boundary"]) if pl["boundary"].geom_type == "MultiPolygon" else pl["boundary"]
        foot = shapely.unary_union([largest(b.geom) for b in pl["members"]]) if pl["members"] else shapely.Polygon()
        drape = None
        if gk in ("palace", "temple"):
            drape = foot.buffer(28).intersection(bnd).difference(foot.buffer(0.3))
            mat = "soil"
        elif gk == "tomb":
            ms = [shapely.Point(m) for m in [np.array(t.geom.centroid.coords[0]) for t in world.tombs if bnd.buffer(30).intersects(t.geom)]]
            lawn = shapely.unary_union([m.buffer(38) for m in ms]) if ms else shapely.Polygon()
            drape = lawn.union(foot.buffer(20)).intersection(bnd).difference(foot.buffer(0.3))
            mat = "grass"
        elif gk == "grass":
            drape = bnd.difference(foot.buffer(0.3))
            mat = "grass"
        if drape is not None and not drape.is_empty:
            water = [f.geom for f in world.areas_near(pl["xy"], 2000) if f.tags.get("natural") == "water"]
            if water:
                drape = drape.difference(shapely.unary_union(water))
            drape = drape.simplify(0.5)
            # one drape feature per tile so it streams with the buildings
            x0, y0, x1, y1 = drape.bounds
            for tx in range(int(np.floor(x0 / TILE)), int(np.floor(x1 / TILE)) + 1):
                for ty in range(int(np.floor(y0 / TILE)), int(np.floor(y1 / TILE)) + 1):
                    cell = shapely.box(tx * TILE, ty * TILE, (tx + 1) * TILE, (ty + 1) * TILE)
                    part = drape.intersection(cell)
                    if part.is_empty or part.area < 25:
                        continue
                    key = f"{iid}|ground@{tx}_{ty}"
                    B = Builder(feature=key)
                    nature.drape(B, part if part.geom_type in ("Polygon", "MultiPolygon") else part.buffer(0), mat)
                    C.add(key, B, dict(item=iid, site=iid, kind="ground", material=mat), np.array(part.representative_point().coords[0]), {iid})
        avoid_parts = [foot.buffer(2)]
        if drape is not None and not drape.is_empty:
            avoid_parts.append(drape)
        inst, tmeta = nature.trees(iid, bnd, shapely.unary_union(avoid_parts), gk)
        for r in inst:
            C.instances.append(r + [iid])
        status.setdefault(iid, {})["trees"] = len(inst)

    print(f"modelled {len(C.features)} features, {len(C.instances)} instances in {time.time() - t_start:.0f}s")
    return reg, plan, owner, C, status, world


# --------------------------------------------------------------------------------------------- export

def tile_of(xy):
    return int(np.floor(xy[0] / TILE)), int(np.floor(xy[1] / TILE))


def tile_name(t):
    return f"H{t[0]}_{t[1]}"


def export(reg, plan, owner, C, status, world, tex_info):
    for sub in ("tiles", "sites", "props"):
        if (OUT / sub).exists():
            shutil.rmtree(OUT / sub)
    (OUT / "tiles" / "instances").mkdir(parents=True)
    for lod in (0, 1, 2):
        (OUT / "tiles" / f"lod{lod}").mkdir(parents=True)
    (OUT / "sites").mkdir()
    (OUT / "props").mkdir()

    # --- web tiles
    by_tile = defaultdict(list)
    for key, xy in C.anchor.items():
        by_tile[tile_of(xy)].append(key)
    tiles = []
    tris_total = {0: 0, 1: 0, 2: 0}
    for t, keys in sorted(by_tile.items()):
        name = tile_name(t)
        feats = [dict(key=k, **{kk: vv for kk, vv in C.features[k].items() if kk in ("item", "site", "osm", "name", "kind")}) for k in keys]
        origin = (t[0] * TILE, t[1] * TILE, 0.0)
        info = dict(id=name, x=t[0] * TILE, z=-(t[1] + 1) * TILE, lods=[], triangles={})
        for lod in (0, 1, 2):
            chunks = [c for k in keys for c in C.chunks[k] if lod in c.lods]
            if not chunks:
                continue
            n = glb.write(OUT / "tiles" / f"lod{lod}" / f"{name}.glb", chunks, origin, tex_info, "../../textures/",
                          name, {"tile": name, "lod": lod}, feats)
            info["lods"].append(lod)
            info["triangles"][str(lod)] = n
            tris_total[lod] += n
        zs = [c.v[:, 2] for k in keys for c in C.chunks[k] if 0 in c.lods]
        if zs:
            z = np.concatenate(zs)
            info["h_min"], info["h_max"] = round(float(z.min()), 1), round(float(z.max()), 1)
        if info["lods"]:
            tiles.append(info)
    # instances per tile
    inst_tiles = defaultdict(list)
    for kind, x, y, z, heading, scale, site in C.instances:
        inst_tiles[tile_of((x, y))].append([kind, round(x - E0 * 0, 2), round(y, 2), round(z, 2), round(heading, 3), round(scale, 3), site])
    for t, items in inst_tiles.items():
        name = tile_name(t)
        world_items = [[k, round(x, 2), round(z, 2), round(-y, 2), round(h - np.pi / 2, 3), s, site] for k, x, y, z, h, s, site in items]
        (OUT / "tiles" / "instances" / f"{name}.json").write_text(json.dumps(world_items, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        entry = next((ti for ti in tiles if ti["id"] == name), None)
        if entry is None:
            entry = dict(id=name, x=t[0] * TILE, z=-(t[1] + 1) * TILE, lods=[], triangles={})
            tiles.append(entry)
        entry["instances"] = len(items)

    # --- prop prototypes
    prop_files = {}
    for kind in props.KINDS:
        prop_files[kind] = {}
        for lod in (0, 1):
            B = props.build(kind, lod)
            for c in B.chunks:
                c.feature = kind
            fn = f"{kind}_lod{lod}.glb"
            glb.write(OUT / "props" / fn, B.chunks, (0.0, 0.0, 0.0), tex_info, "../textures/", kind, {"prop": kind},
                      [dict(key=kind, kind=kind)])
            prop_files[kind][f"lod{lod}"] = fn

    # --- per-site files (LOD 0, all features of the site, for Blender and standalone use)
    sites_out = []
    reg_ids = {r["id"] for r in reg}
    for iid, keys in sorted(C.site_keys.items()):
        if iid not in plan and iid not in reg_ids and iid != "OSM-walls":
            continue
        pl = plan.get(iid)
        code = pl["cfg"].get("code") if pl and pl["cfg"] else iid.replace("KHS-", "khs_").replace("-", "_")
        chunks = [c for k in keys for c in C.chunks[k] if 0 in c.lods]
        if not chunks:
            continue
        anchor = pl["xy"] if pl is not None else np.array(C.anchor[next(iter(keys))])
        g0 = float(terrain.ground(anchor[0], anchor[1]))
        feats = [dict(key=k, **{kk: vv for kk, vv in C.features[k].items() if kk in ("item", "site", "osm", "name", "kind")}) for k in sorted(keys)]
        n = glb.write(OUT / "sites" / f"{code}.glb", chunks, (anchor[0], anchor[1], g0), tex_info, "../textures/", code,
                      {"site": iid}, feats)
        inst = [[k, round(x - anchor[0], 2), round(y - anchor[1], 2), round(z - g0, 2), round(h, 3), s]
                for k, x, y, z, h, s, site in C.instances if site == iid]
        xs = np.concatenate([c.v[:, :2] for c in chunks])
        sites_out.append(dict(id=iid, code=code, name=reg_by(reg, iid, "name"), category=reg_by(reg, iid, "category"),
                              kind=site_kind(pl) if pl else ("city_wall" if iid == "OSM-walls" else "fortress"), glb=f"sites/{code}.glb", triangles=n,
                              features=len(keys), instances=len(inst),
                              anchor_world=[round(float(anchor[0]), 2), round(g0, 2), round(float(-anchor[1]), 2)],
                              bbox_world=[round(float(xs[:, 0].min()), 1), round(float(-xs[:, 1].max()), 1),
                                          round(float(xs[:, 0].max()), 1), round(float(-xs[:, 1].min()), 1)],
                              tiles=sorted({tile_name(tile_of(C.anchor[k])) for k in keys})))
        (OUT / "sites" / f"{code}.json").write_text(json.dumps(dict(site=sites_out[-1], instances=inst,
                                                                    features={k: jsonable(C.features[k]) for k in sorted(keys)}),
                                                               ensure_ascii=False, indent=1), encoding="utf-8")

    # --- building footprints for the road layer: a sidewalk or verge (a standard width, an estimate) stops at the
    # face of a building standing at its level (srg reads this file; EPSG:5186 metres, heights as in the tiles).
    # holes: the courts of ring-shaped buildings (a 행각 round its hall), which are not building
    foot = []
    for key, meta in sorted(C.features.items()):
        if meta.get("kind") not in BUILDING_KINDS or meta.get("osm") not in world.f:
            continue
        zs = [c.v[:, 2] for c in C.chunks[key] if 0 in c.lods]
        poly = largest(world.f[meta["osm"]].geom)
        if not zs or poly.geom_type != "Polygon":
            continue
        z = np.concatenate(zs)
        foot.append(dict(key=key, item=meta.get("item"), osm=meta["osm"], name=meta.get("name", ""), kind=meta["kind"],
                         base_m=round(float(z.min()), 2), top_m=round(float(z.max()), 2),
                         ring=(np.asarray(poly.exterior.coords) + [E0, N0]).round(2).tolist(),
                         holes=[(np.asarray(h.coords) + [E0, N0]).round(2).tolist() for h in poly.interiors]))
    excluded = [dict(osm=f.ref, name=f.name, area_m2=round(f.geom.area, 1),
                     reason="compound outline tagged as a building: it holds other buildings, so it is not modelled")
                for f in world.compounds]
    (OUT / "footprints.json").write_text(json.dumps(dict(crs="EPSG:5186", buildings=foot, excluded=excluded),
                                                    ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return tiles, sites_out, prop_files, tris_total


def reg_by(reg, iid, field):
    for r in reg:
        if r["id"] == iid:
            return r[field]
    return {"OSM-walls": "기타 성벽(OSM)"}.get(iid, iid) if field == "name" else "C"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
