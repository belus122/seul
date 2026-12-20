"""Landmark geometry of 중구: shapes the generators of sbg.landmarks do not cover.

Registered into sbg.landmarks.MODELS (a landmark entry of config/buildings_junggu.json names one as 'model').

    blob         a building under one continuous curved skin (동대문디자인플라자): the mapped outline, a rounded
                 shoulder, a top that swells where the plan is deep; faceted panels
    mast_tower   a broadcasting tower (남산서울타워): the mapped base building, a concrete shaft, the observation
                 decks at their mapped heights and radii, a banded mast to the mapped top
    wave         a glass block whose front leans out and curls over at the top like a breaking wave
                 (서울특별시청 신청사)
    station      one block of a station built over its tracks (서울역): raised on columns over the platforms, a
                 lobby storey on the plaza side; one block also draws the platforms, canopies and tracks
    split        a slab that parts into two towers above a given height, the gap widening upwards
                 (서울중앙우체국, 포스트타워)

What is data and what is not (the same split as sbg.landmarks):
    position, outline, part outlines and their heights, greatest height, floor count  -> database
    shoulder radius and swell of the skin, shaft taper, how far the front leans, where a tower splits, the rise of
    a station's over-track slab, colours                                              -> assumptions of the model
                                                                                         (general knowledge of the
                                                                                         building, not surveyed)
Frame as in sbg.generate: x east, y north from the tile corner, z above the datum.
"""
import numpy as np
import shapely
from scipy.spatial import Delaunay

from . import style as S
from .config import B
from .landmarks import CONCRETE, _far_colour, _layout, _local, _ring_xy, _row, _strip, _tris
from .mesh import lin, rect_ring, rings


def _fit_rectangle(poly):
    """(centre, long, short, yaw) of the footprint's minimum rotated rectangle, shrunk to the footprint's area."""
    from .generate import _mrr
    centre, long_l, short_l, yaw = _mrr(shapely.Polygon(poly.exterior))
    k = np.sqrt(min(1.0, poly.area / max(long_l * short_l, 1.0)))
    return np.asarray(centre), long_l * k, short_l * k, yaw


# ---------------------------------------------------------------------------------------------- curved skin
def _skin_points(poly, spacing, offsets):
    """Outline, inward offset contours (the shoulder) and a grid inside: the vertices of a curved skin."""
    rows = [np.asarray(poly.exterior.segmentize(spacing).coords)[:-1]]
    for d in offsets:
        for g in shapely.get_parts(poly.buffer(-d)):
            if g.geom_type == "Polygon" and g.area > spacing * spacing:
                rows.append(np.asarray(g.exterior.segmentize(spacing).coords)[:-1])
    x0, y0, x1, y1 = poly.bounds
    gx, gy = np.meshgrid(np.arange(x0 + spacing / 2, x1, spacing), np.arange(y0 + spacing / 2, y1, spacing * 0.866))
    gx[1::2] += spacing / 2
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    inner = poly.buffer(-(offsets[-1] + 0.6 * spacing))
    if not inner.is_empty:
        rows.append(grid[shapely.contains_xy(inner, grid[:, 0], grid[:, 1])])
    pts = np.vstack(rows)
    return pts[np.unique(np.round(pts, 2), axis=0, return_index=True)[1]]


def _blob(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """One skin over the mapped outline. z = ground + top(d) * profile(d), d = distance from the outline:
    profile is a quarter ellipse over 'shoulder_m' (a wall that rolls into the roof without an edge), top grows
    with the depth of the plan by the share 'swell' (the wide parts of the plan are the high ones). The greatest
    height is the database height. Triangles are shaded one by one: the skin reads as separate metal panels."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    shoulder = float(cfg.get("shoulder_m", 15.0))
    swell = float(cfg.get("swell", 0.34))
    silver = lin(cfg.get("tint") or (0.80, 0.81, 0.83))
    rng = S.rng(rec["building_id"], 5)

    def emit(soup, material, spacing, offsets, tolerance, jitter):
        poly = foot.simplify(tolerance, preserve_topology=True)
        pts = _skin_points(poly, spacing, offsets)
        d = shapely.distance(shapely.points(pts), poly.exterior)
        prof = np.sqrt(np.clip(1.0 - (1.0 - np.minimum(d / shoulder, 1.0)) ** 2, 0.0, 1.0))
        top = height * (1.0 - swell + swell * np.sqrt(d / max(d.max(), 1e-6)))
        z = zg + top * prof
        z *= 1.0 if z.max() <= zg else 1.0
        z = zg + (z - zg) * height / max((z - zg).max(), 1e-6)            # the highest point is the database height
        tri = Delaunay(pts).simplices
        mid = pts[tri].mean(axis=1)
        tri = tri[shapely.contains_xy(poly.buffer(0.05), mid[:, 0], mid[:, 1])]
        a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
        cw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
        tri[cw] = tri[cw][:, ::-1]
        pos = np.dstack([pts[tri], z[tri]])
        shade = 1.0 + jitter * (rng.random(len(tri)) - 0.5)
        steep = 1.0 - 0.10 * (prof[tri].mean(axis=1) < 0.55)                # the lower shoulder is in its own shadow
        _tris(soup, material, pos, None, np.clip(silver[None] * (shade * steep)[:, None], 0, 1), fid)
        for ring in rings(poly):
            soup.walls(material, ring, zb, zg, silver * 0.62, fid)

    lod0, lod1, lod2 = soups
    emit(lod2, "far", 24.0, (4.0, 12.0), 2.0, 0.0)
    if not far_only:
        emit(lod0, "plain", 5.0, (0.8, 2.0, 3.8, 6.2, 9.2, 12.4), 0.3, 0.16)
        emit(lod1, "plain", 10.0, (1.6, 4.5, 9.0), 0.8, 0.12)
    return True


# ---------------------------------------------------------------------------------------------- broadcasting tower
def _mast_tower(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Tower from its mapped parts. The part that reaches the full height gives the axis and the shaft radius;
    parts that start above the ground and contain the axis are the decks (their own bottom, top and radius);
    parts on the ground are the base building. Above the highest deck the shaft continues as a mast in bands."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    secs = [(float(q["min_height"] or 0.0), float(q["height"]), _local(q["poly"], origin)) for q in parts]
    tall = [s for s in secs if s[1] >= height - 1.0 and s[2].area < 0.2 * foot.area]
    axis_poly = min(tall, key=lambda s: s[2].area)[2] if tall else None
    centre = np.asarray((axis_poly or foot).centroid.coords[0])
    cpt = shapely.Point(centre)
    r_shaft = float(cfg.get("shaft_scale", 1.0)) * (np.sqrt(axis_poly.area / np.pi) if axis_poly is not None else 3.0)
    decks = sorted((lo, hi, float(np.sqrt(g.area / np.pi))) for lo, hi, g in secs
                   if lo > 20.0 and hi < height - 1.0 and g.contains(cpt) and np.sqrt(g.area / np.pi) > 1.4 * r_shaft)
    if not decks:
        return False
    base_h = max([hi for lo, hi, g in secs if lo < 0.5 and hi < 20.0 and g.area > 100.0] or [float(cfg.get("base_height", 6.0))])
    z_mast = max(hi for lo, hi, r in decks)
    shaft_c = lin(cfg.get("tint") or (0.84, 0.83, 0.80))
    glass_c = lin(cfg.get("deck_colour", (0.34, 0.42, 0.50)))
    band = [lin(c) for c in cfg.get("mast_colours", [(0.80, 0.22, 0.18), (0.93, 0.93, 0.91)])]
    base_c = lin(cfg.get("base_colour", (0.62, 0.70, 0.76)))
    taper = float(cfg.get("shaft_taper", 0.35))                # the shaft is this much wider at the ground
    r_mast = (float(cfg.get("mast_radius", 0.55)) * r_shaft, 0.35)

    def emit(soup, material, n, bands, textured):
        ang = 2 * np.pi * np.arange(n) / n
        P = lambda r, z: _row(_ring_xy(centre, r, ang), zg + z)
        # base building
        base = foot.simplify(0.4 if textured else 1.5, preserve_topology=True)
        for ring in rings(base):
            soup.walls(material, ring, zb, zg + base_h, base_c if textured else base_c * 0.9, fid)
        soup.cap(material, base, zg + base_h, lin((0.60, 0.61, 0.62)), fid)
        # shaft, from the roof of the base to under the lowest deck
        z_under = decks[0][0] - 0.5 * (decks[0][2] - r_shaft)
        steps = np.linspace(base_h, z_under, 5 if textured else 2)
        for a, b in zip(steps[:-1], steps[1:]):
            ra = r_shaft * (1 + taper * (1 - a / z_under))
            rb = r_shaft * (1 + taper * (1 - b / z_under))
            _strip(soup, material, P(ra, a), P(rb, b), shaft_c, fid)
        _strip(soup, material, P(r_shaft, z_under), P(decks[0][2], decks[0][0]), shaft_c * 0.82, fid)   # underside of the pod
        top_r = decks[0][2]
        for k, (lo, hi, r) in enumerate(decks):
            if k and lo > decks[k - 1][1] + 0.1:
                continue
            if k:                                                  # the step between two decks: a flat ring
                _strip(soup, material, P(top_r, lo), P(r, lo), shaft_c * 0.9, fid)
            sill = lo + 0.22 * (hi - lo)
            head = hi - 0.18 * (hi - lo)
            _strip(soup, material, P(r, lo), P(r, sill), shaft_c, fid)
            _strip(soup, material, P(r, sill), P(r, head), glass_c, fid)          # the window band of the deck
            _strip(soup, material, P(r, head), P(r, hi), shaft_c, fid)
            top_r = r
        _strip(soup, material, P(top_r, z_mast), P(r_mast[0], z_mast + 2.0), shaft_c * 0.9, fid)        # roof of the pod
        zs = np.linspace(z_mast + 2.0, height, bands + 1)
        for k, (a, b) in enumerate(zip(zs[:-1], zs[1:])):
            ra = r_mast[0] + (r_mast[1] - r_mast[0]) * (a - zs[0]) / (height - zs[0])
            rb = r_mast[0] + (r_mast[1] - r_mast[0]) * (b - zs[0]) / (height - zs[0])
            _strip(soup, material, P(ra, a), P(rb, b), band[k % len(band)], fid)
        _strip(soup, material, P(r_mast[1], height), P(0.0, height), band[0], fid)

    lod0, lod1, lod2 = soups
    emit(lod2, "far", 10, 4, False)
    if not far_only:
        emit(lod0, "plain", 32, 12, True)
        emit(lod1, "plain", 16, 8, True)
    return True


# ---------------------------------------------------------------------------------------------- leaning glass front
def _wave(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Glass block on the mapped outline whose front (the walls that face 'front_towards', a point in EPSG:5186, or
    the bearing 'front_bearing_deg') leans out with height and ends in a rounded lip. How far it leans ('lean_m'),
    where the lip starts and its size are assumptions; outline, height and floor count are data."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    c0 = np.asarray(foot.centroid.coords[0])
    if cfg.get("front_towards"):
        v = np.asarray(cfg["front_towards"], float) - origin - c0
    else:
        b = np.radians(float(cfg.get("front_bearing_deg", 180.0)))
        v = np.array([np.sin(b), np.cos(b)])
    front = v / max(np.hypot(*v), 1e-6)
    lean = float(cfg.get("lean_m", 9.0))
    lip = float(cfg.get("lip_share", 0.16)) * height
    tint = np.asarray(cfg.get("tint") or (0.62, 0.76, 0.84))
    info = ctx.tex["curtain"]
    storey = height / max(int(rec["above_ground_floors"] or 1), 1)

    def emit(soup, material, spacing, levels, lip_rows, textured):
        ring = rings(shapely.Polygon(foot.simplify(0.3 if textured else 1.5).exterior.segmentize(spacing)))[0]
        edge = np.roll(ring, -1, axis=0) - ring
        length = np.hypot(edge[:, 0], edge[:, 1])
        n_edge = np.column_stack([edge[:, 1], -edge[:, 0]]) / np.maximum(length, 1e-6)[:, None]
        n_vert = n_edge + np.roll(n_edge, 1, axis=0)
        n_vert /= np.maximum(np.hypot(n_vert[:, 0], n_vert[:, 1]), 1e-6)[:, None]
        w = np.clip(n_vert @ front, 0.0, 1.0) ** 1.4                         # how much a vertex belongs to the front
        u = np.concatenate([[0.0], np.cumsum(np.maximum(1, np.round(length / 1.5)))]) / info["bays"] if textured else None
        base = lin(tint) if textured else _far_colour(ctx, tint, "curtain")
        soup.walls("plain" if textured else material, ring, zb, zg, lin(CONCRETE) if textured else base, fid)
        zs = list(np.linspace(0.0, height - lip, levels))
        reach = [lean * 0.72 * (z / (height - lip)) ** 2.2 for z in zs]
        for k in range(1, lip_rows + 1):                                     # the lip: a quarter round, up and out
            phi = 0.5 * np.pi * k / lip_rows
            zs.append(height - lip + lip * np.sin(phi))
            reach.append(lean * 0.72 + lean * 0.28 * (1 - np.cos(phi)))
        row = lambda k: _row(ring + (w * reach[k])[:, None] * front[None], zg + zs[k])
        for k in range(len(zs) - 1):
            dark = 0.86 if textured and zs[k] >= height - lip else 1.0
            _strip(soup, material, row(k), row(k + 1), base * dark, fid, u,
                   (zs[k] / storey / info["floors"], zs[k + 1] / storey / info["floors"]))
        top = shapely.Polygon(row(len(zs) - 1)[:, :2])
        if top.is_valid and not top.is_empty:
            soup.cap("roof" if textured else material, top, zg + height, lin((0.52, 0.55, 0.58)), fid, uv_size=4.0 if textured else None)

    lod0, lod1, lod2 = soups
    emit(lod2, "far", 30.0, 4, 2, False)
    if not far_only:
        emit(lod0, "curtain", 5.0, 12, 6, True)
        emit(lod1, "curtain", 12.0, 6, 3, True)
    return True


# ---------------------------------------------------------------------------------------------- station over the tracks
_STATION = {}


def _ground():
    if "ground" not in _STATION:
        from .terrain import Ground
        _STATION["ground"] = Ground()
    return _STATION["ground"]


def _layer(tags):
    try:
        return int(tags.get("layer", "0"))
    except ValueError:
        return 0


def _station_data():
    """Platforms (polygons), tracks (lines), the station complex outline and the track zone (platforms and tracks
    closed over the gaps between them) from the raw OSM extract named in config 'station', EPSG:5186. Parsed once
    per run; None when the district has no 'station' entry."""
    cfg = B.get("station")
    if not cfg:
        return None
    if "data" not in _STATION:
        import xml.etree.ElementTree as ET
        from shapely.ops import polygonize, unary_union
        from stg.config import ROOT
        from .sources import _to_tm
        root = ET.parse(ROOT / cfg["file"]).getroot()
        ids, lon, lat = [], [], []
        for nd in root.iter("node"):
            ids.append(nd.get("id"))
            lon.append(float(nd.get("lon")))
            lat.append(float(nd.get("lat")))
        e, n = _to_tm.transform(lon, lat)
        xy = dict(zip(ids, zip(e, n)))
        ways = {}
        for w in root.iter("way"):
            tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
            refs = [r.get("ref") for r in w.iter("nd")]
            ways[w.get("id")] = (tags, [xy[r] for r in refs if r in xy], len(refs) > 3 and refs[0] == refs[-1])
        box = shapely.box(*cfg["bounds"])
        platforms, tracks = [], []
        for tags, pts, closed in ways.values():
            if len(pts) < 2:
                continue
            if tags.get("railway") == "platform" and closed and len(pts) >= 4:
                g = shapely.make_valid(shapely.Polygon(pts)).intersection(box)
                platforms += [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 20.0]
            elif tags.get("railway") in ("rail", "subway") and tags.get("tunnel") != "yes" \
                    and (tags.get("covered") == "yes" or _layer(tags) >= 0):
                g = shapely.LineString(pts).intersection(box)
                tracks += [q for q in shapely.get_parts(g) if q.geom_type == "LineString" and q.length > 5.0]
        rel = next((r for r in root.iter("relation") if r.get("id") == str(cfg["relation"])), None)
        lines = [] if rel is None else [shapely.LineString(ways[m.get("ref")][1]) for m in rel.iter("member")
                                        if m.get("type") == "way" and m.get("ref") in ways and len(ways[m.get("ref")][1]) > 1]
        building = unary_union(list(polygonize(unary_union(lines)))) if lines else shapely.Polygon()
        if cfg.get("way") and str(cfg["way"]) in ways:        # optional: the station building is one way (용산역)
            building = shapely.make_valid(shapely.Polygon(ways[str(cfg["way"])][1]))
        zone = unary_union(platforms + [t.buffer(2.6) for t in tracks]).buffer(6.0).buffer(-6.0)
        _STATION["data"] = {"platforms": platforms, "tracks": tracks, "building": building, "zone": zone}
    return _STATION["data"]


def _polys(geom, min_area):
    return [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > min_area]


def _station(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """One block of a station built over its tracks (서울역). The part of the footprint over the track zone stands on
    columns: its floor slab is 'deck_clear_m' above the lowest ground under the block and the platforms run on
    beneath it. The rest of the footprint (the plaza front) stands on the ground with a tall lobby storey under the
    slab line. One block of the complex ('rail': true) also draws the platforms (with canopies where they leave the
    building) and the tracks of the OSM extract.
    Data: outline, floor count, platform outlines, track lines. Assumptions: the slab height above the rails, the
    columns, the platform canopies, the front canopy ('canopy'), the facade style and the colours."""
    import shapely.affinity
    from .generate import _flat_roof, _mrr
    from .landmarks import _walls_textured
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    scfg = B.get("station") or {}
    data = _station_data()
    org = np.asarray(origin, float)
    loc = lambda g: shapely.affinity.translate(g, -org[0], -org[1])
    foot = shapely.Polygon(_local(rec["poly"], origin).exterior)
    zone = loc(data["zone"]) if data else shapely.Polygon()
    raised = _polys(foot.intersection(zone), 40.0)
    grounded = _polys(foot.difference(zone), 40.0)
    deck = float(rec["ground_min"]) + float(scfg.get("deck_clear_m", 9.0))
    top = max(zg + height, deck + 6.0)
    slab = 1.6
    style = rec["model_type"] if rec["model_type"] in S.STYLES else "public"
    st = S.STYLES[style]
    wall, lobby = st["wall"], st["ground"] or st["wall"]
    tint = np.asarray(cfg.get("tint") or S.tint(rec["building_id"], style))
    floors = max(1, int(rec["above_ground_floors"] or 1))
    storey = max(3.2, (top - 0.9 - deck - slab) / max(1, floors - 1))
    slab_c, soffit_c = lin((0.46, 0.47, 0.48)), lin((0.36, 0.37, 0.38))
    ground = _ground()
    lod0, lod1, lod2 = soups

    # ---- far: grounded parts from the ground, raised parts from the slab, one roof
    coarse = foot.simplify(1.5, preserve_topology=True)
    far_c = _far_colour(ctx, tint, wall)
    for g in grounded:
        for ring in rings(g.simplify(1.5, preserve_topology=True)):
            lod2.walls("far", ring, zb, deck, far_c, fid)
    for ring in rings(coarse):
        lod2.walls("far", ring, deck, top, far_c, fid)
    for g in raised:
        lod2.cap("far", g.simplify(1.5, preserve_topology=True), deck, soffit_c, fid, down=True)
    lod2.cap("far", coarse, top, lin((0.56, 0.57, 0.58)), fid)
    if far_only:
        return True

    q = dict(p, top=top, par=0.9)
    for k, soup in enumerate((lod0, lod1)):
        rng = S.rng(rec["building_id"], 3)
        for ring in rings(foot):                                    # slab band and the storeys above it
            soup.walls("plain", ring, deck, deck + slab, slab_c, fid)
        _walls_textured(soup, ctx, foot, wall, st["bay"], deck + slab, top - 0.9, storey, lin(tint), fid, rng)
        for ring in rings(foot):
            soup.walls("plain", ring, top - 0.9, top, lin(tint) * 0.9, fid)
        _flat_roof(soup, foot, q, (0.58, 0.59, 0.60), tint, fid, detailed=(k == 0))
        for g in grounded:                                          # the plaza front: a lobby storey under the slab
            for ring in rings(g):
                soup.walls("plain", ring, zb, zg, lin(CONCRETE), fid)
            _walls_textured(soup, ctx, g, lobby, 4.0, zg, deck, max(deck - zg, 3.0), lin(tint), fid, rng)
        for g in raised:                                            # underside of the over-track floor
            soup.cap("plain", g, deck, soffit_c, fid, down=True)
        can = cfg.get("canopy")
        if can:                                                     # canopy over the entrance front
            b = np.radians(float(can.get("bearing_deg", 90.0)))
            facing = np.array([np.sin(b), np.cos(b)])
            depth = float(can.get("depth_m", 6.0))
            ring = rings(foot)[0]
            for a, c in zip(ring, np.roll(ring, -1, axis=0)):
                d = c - a
                length = float(np.hypot(*d))
                if length < 4.0:
                    continue
                nrm = np.array([d[1], -d[0]]) / length
                mid = shapely.Point(*(0.5 * (a + c)))
                if nrm @ facing < 0.7 or zone.buffer(2.0).contains(mid):
                    continue
                rect = np.array([a, a + nrm * depth, c + nrm * depth, c])
                z0 = deck - 0.3
                soup.walls("plain", rect, z0, z0 + 0.7, lin((0.30, 0.31, 0.33)), fid)
                soup.cap("plain", shapely.Polygon(rect), z0 + 0.7, lin((0.52, 0.53, 0.55)), fid)
                soup.cap("plain", shapely.Polygon(rect), z0, lin((0.80, 0.80, 0.78)), fid, down=True)

    # ---- columns under the raised parts: on the platforms' centre lines and along the edges, never on a track
    if raised and data:
        spacing = float(scfg.get("column_spacing_m", 16.0))
        tracks = shapely.unary_union([loc(t) for t in data["tracks"]]) if data["tracks"] else shapely.Polygon()
        spots = []
        for g in raised:
            found = len(spots)
            inner = g.buffer(-1.5)
            if inner.is_empty:
                continue
            for pl in data["platforms"]:
                pl = loc(pl)
                if not pl.intersects(g):
                    continue
                c, L, _, yaw = _mrr(pl)
                u = np.array([np.cos(yaw), np.sin(yaw)])
                for s in np.arange(-L / 2 + spacing / 2, L / 2, spacing):
                    pt = c + u * s
                    if inner.contains(shapely.Point(*pt)) and pl.contains(shapely.Point(*pt)):
                        spots.append(pt)
            for piece in _polys(inner, 10.0):
                edge = piece.exterior
                for s in np.arange(0.0, edge.length, 1.5 * spacing):
                    pt = np.asarray(edge.interpolate(s).coords[0])
                    if tracks.is_empty or tracks.distance(shapely.Point(*pt)) > 2.4:
                        spots.append(pt)
            if len(spots) == found:                                 # a small raised piece: the points farthest from a track
                c, L, _, yaw = _mrr(g)
                u = np.array([np.cos(yaw), np.sin(yaw)])
                cand = [c + u * s for s in np.linspace(-0.4 * L, 0.4 * L, 9)]
                if not tracks.is_empty:
                    cand.sort(key=lambda pt: -tracks.distance(shapely.Point(*pt)))
                spots += cand[:2]
        if spots:
            spots = np.asarray(spots)
            for soup in (lod0, lod1):                               # from the lowest ground under the block, like walls
                for pt in spots:
                    soup.box("plain", pt, (1.3, 1.3, deck - zb), zb, 0.0, lin((0.64, 0.64, 0.62)), fid)

    if cfg.get("rail") and data:                                    # the platforms and tracks inside this block's box
        _station_rail(data, scfg, shapely.box(*cfg["rail"]), lod0, lod1, fid, org, loc, ground)
    return True


def _station_rail(data, scfg, box, lod0, lod1, fid, org, loc, ground):
    """Platforms of the OSM extract as raised slabs in 25 m pieces that follow the ground, a canopy over every piece
    outside the station building (assumed), and the tracks as ballast beds with two rails (rails in lod0 only).
    Only what lies in 'box' (EPSG:5186; a platform piece by its centre): the blocks of a station in different tiles
    share the drawing, so no tile carries geometry far outside itself and nothing is drawn twice."""
    from .generate import _mrr
    plat_h = float(scfg.get("platform_height_m", 1.05))
    canopy_h = float(scfg.get("canopy_height_m", 4.4))
    building = loc(data["building"]).buffer(1.0)
    box = loc(box)
    pieces = []
    for pl in data["platforms"]:
        pl = loc(pl)
        c, L, _, yaw = _mrr(pl)
        u = np.array([np.cos(yaw), np.sin(yaw)])
        n = max(1, int(round(L / 25.0)))
        for k in range(n):
            s = -L / 2 + (k + 0.5) * L / n
            band = shapely.Polygon(rect_ring(c + u * s, L / n + 0.02, 60.0, yaw))
            for g in _polys(pl.intersection(band), 4.0):
                gc = np.asarray(g.centroid.coords[0])
                if not box.contains(shapely.Point(*gc)):
                    continue
                z = float(ground.at(gc[0] + org[0], gc[1] + org[1]))
                pieces.append((g, z + plat_h, building.contains(shapely.Point(*gc)), u, L / n))
    for soup, detailed in ((lod0, True), (lod1, False)):
        for g, ztop, covered, u, seg in pieces:
            for ring in rings(g):
                soup.walls("plain", ring, ztop - plat_h - 0.4, ztop, lin((0.60, 0.60, 0.58)), fid)
            soup.cap("plain", g, ztop, lin((0.70, 0.70, 0.68)), fid)
            if detailed:
                edge = g.difference(g.buffer(-0.45, join_style="mitre"))
                for e in _polys(edge, 0.2):
                    soup.cap("plain", e, ztop + 0.01, lin((0.88, 0.74, 0.16)), fid)
            if covered:
                continue
            roof = g.buffer(0.9, join_style="mitre")
            zr = ztop + canopy_h
            for ring in rings(roof):
                soup.walls("plain", ring, zr - 0.35, zr, lin((0.80, 0.80, 0.79)), fid)
            soup.cap("plain", roof, zr, lin((0.72, 0.73, 0.74)), fid)
            soup.cap("plain", roof, zr - 0.35, lin((0.58, 0.58, 0.58)), fid, down=True)
            gc = np.asarray(g.centroid.coords[0])
            for s in ((-0.25, 0.25) if seg > 18.0 else (0.0,)):
                pt = gc + u * s * seg
                if g.contains(shapely.Point(*pt)):
                    soup.box("plain", pt, (0.4, 0.4, canopy_h - 0.35), ztop, 0.0, lin((0.42, 0.44, 0.46)), fid)
        lines = [(k, q) for k, tr in enumerate(data["tracks"]) for q in shapely.get_parts(loc(tr).intersection(box))
                 if q.geom_type == "LineString" and q.length > 2.0]
        for k, line in lines:
            xy = np.asarray(line.segmentize(6.0).coords)
            if len(xy) < 2:
                continue
            d = np.gradient(xy, axis=0)
            d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
            left = np.column_stack([-d[:, 1], d[:, 0]])
            z = ground.at(xy[:, 0] + org[0], xy[:, 1] + org[1]) + 0.22 + 0.004 * (k % 8)
            _strip(soup, "plain", _row(xy - left * 1.5, z), _row(xy + left * 1.5, z), lin((0.40, 0.37, 0.34)), fid, closed=False)
            if detailed:
                for off in (-0.72, 0.72):
                    mid = xy + left * off
                    _strip(soup, "plain", _row(mid - left * 0.05, z + 0.16), _row(mid + left * 0.05, z + 0.16),
                           lin((0.56, 0.57, 0.60)), fid, closed=False)


# ---------------------------------------------------------------------------------------------- slab that parts in two
def _split(rec, parts, cfg, ctx, soups, fid, origin, far_only):
    """Slab on the footprint's rectangle (shrunk to the footprint's area) that is one block up to 'split_from'
    (share of the height) and two towers above it, their inner faces leaning apart to a gap of 'gap_top' (share
    of the length) at the top. Height and floor count are data; the split and the gap are assumptions."""
    p = _layout(rec)
    zg, zb, height = p["zg"], p["zb"], p["h"]
    foot = _local(rec["poly"], origin)
    centre, long_l, short_l, yaw = _fit_rectangle(foot)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    w = np.array([-np.sin(yaw), np.cos(yaw)])
    h0 = height * float(cfg.get("split_from", 0.48))
    gap = long_l * float(cfg.get("gap_top", 0.24))
    tint = np.asarray(cfg.get("tint") or (0.56, 0.68, 0.78))
    style = cfg.get("style") if cfg.get("style") in S.STYLES else "tower_glass_blue"
    wall = S.STYLES[style]["wall"]
    info = ctx.tex[wall]
    bay = S.STYLES[style]["bay"]
    storey = height / max(int(rec["above_ground_floors"] or 1), 1)
    P = lambda s, t, z: np.array([*(centre + u * s + w * t), zg + z])
    uv = lambda s, z: [s / bay / info["bays"], -z / storey / info["floors"]]

    def emit(soup, material, textured):
        base = lin(tint) if textured else _far_colour(ctx, tint, wall)
        ring = rect_ring(centre, long_l, short_l, yaw)
        soup.walls("plain" if textured else material, ring, zb, zg, lin(CONCRETE) if textured else base, fid)
        length = np.array([long_l, short_l, long_l, short_l])
        n = np.maximum(1, np.round(length / bay))
        soup.walls(material, ring, zg, zg + h0, base, fid, np.column_stack([np.zeros(4), n]) / info["bays"] if textured else None,
                   (0.0, h0 / storey / info["floors"]))
        hl, hw = long_l / 2, short_l / 2
        for sign in (-1, 1):                                                 # the two towers above the split
            s_in0, s_in1, s_out = 0.0, sign * gap / 2, sign * hl
            for t in (-hw, hw):                                              # long faces: trapezia
                q = [P(s_in0, t, h0), P(s_out, t, h0), P(s_out, t, height), P(s_in1, t, height)]
                tuv = [uv(abs(s_in0), h0), uv(hl, h0), uv(hl, height), uv(abs(s_in1), height)]
                if (sign > 0) == (t > 0):
                    q, tuv = q[::-1], tuv[::-1]
                soup.quads(material, np.array(q)[None], np.array(tuv)[None] if textured else None, base, fid)
            end = [P(s_out, -hw, h0), P(s_out, hw, h0), P(s_out, hw, height), P(s_out, -hw, height)]
            inner = [P(s_in0, hw, h0), P(s_in0, -hw, h0), P(s_in1, -hw, height), P(s_in1, hw, height)]
            euv = [uv(0, h0), uv(short_l, h0), uv(short_l, height), uv(0, height)]
            if sign < 0:
                end, inner = end[::-1], inner[::-1]
                euv_i = euv[::-1]
            else:
                euv_i = euv
            soup.quads(material, np.array(end)[None], np.array(euv if sign > 0 else euv[::-1])[None] if textured else None, base, fid)
            soup.quads(material, np.array(inner)[None], np.array(euv_i)[None] if textured else None, base * 0.78, fid)
            top = [P(s_in1, -hw, height), P(s_out, -hw, height), P(s_out, hw, height), P(s_in1, hw, height)]
            if sign < 0:
                top = top[::-1]
            soup.quads("roof" if textured else material, np.array(top)[None], None, lin((0.50, 0.52, 0.54)), fid)

    lod0, lod1, lod2 = soups
    emit(lod2, "far", False)
    if not far_only:
        emit(lod0, wall, True)
        emit(lod1, wall, True)
    return True


MODELS = {"blob": _blob, "mast_tower": _mast_tower, "wave": _wave, "station": _station, "split": _split}
