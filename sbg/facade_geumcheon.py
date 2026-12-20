"""Facade textures only 금천구's generators use (sbg/landmarks_geumcheon.py), drawn like sbg.facade: no photographs.

Named in config/buildings_geumcheon.json 'extra_textures'; scripts/build_buildings.py writes them next to the
shared facade textures of the district's output folder.

    gv_fin         curtain wall with projecting fins and an aluminium spandrel band (recent 지식산업센터)
    gv_alu         aluminium composite panels with punched windows (2000s 아파트형공장)
    gv_dock        service side of a podium: roller shutter over a loading dock, vehicle entrance
    gv_corrugated  corrugated metal siding, weathered, a row of small high windows (old factories, warehouses)
    gv_shutter     old factory ground storey: wide roller shutter, steel door, barred window, block wall
"""
import warnings

import numpy as np


def _textures():
    """{name: (image, meta)}: facade textures only this district's generators use (drawn like sbg.facade)."""
    from .facade import N, Canvas, _cells, _rng, window
    out = {}

    rng = _rng("gv_fin")                    # curtain wall with projecting fins and an aluminium spandrel band
    c = Canvas((0.72, 0.75, 0.78))
    for x0, x1, y0, y1 in _cells(4, 2):
        tone = rng.uniform(0.60, 0.86)
        c.vgrad(x0, x1, y0, y1, np.array([0.52, 0.60, 0.68]) * tone, np.array([0.80, 0.88, 0.95]) * tone)
        if rng.random() < 0.22:
            c.rect(x0, x1, y1 - rng.uniform(0.08, 0.22), y1, (0.82, 0.82, 0.80), 0.5)
        c.rect(x0, x1, y0, y0 + 0.075, (0.86, 0.87, 0.88))
        c.shade(x0, x1, y0 + 0.075, y0 + 0.085, 0.62)
        c.rect((x0 + x1) / 2, (x0 + x1) / 2 + 0.004, y0 + 0.085, y1, (0.30, 0.31, 0.33))
        c.rect(x0, x0 + 0.024, y0, y1, (0.90, 0.91, 0.92))
        c.shade(x0 + 0.024, x0 + 0.034, y0, y1, 0.70)
    c.grain(rng, 0.04)
    out["gv_fin"] = (c.done(), dict(bays=4, floors=2, rough=0.25, metal=0.15, mean_glass=0.8))

    rng = _rng("gv_alu")                    # aluminium composite panels with punched windows
    c = Canvas((0.93, 0.93, 0.93))
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        window(c, rng, x0 + 0.13 * w, x1 - 0.13 * w, y0 + 0.30 * h, y0 + 0.82 * h, splits=2, sill=False, blind=0.3,
               frame_colour=(0.34, 0.35, 0.37))
        for xa in (x0, x0 + 0.5 * w):
            c.shade(xa, xa + 0.003, y0, y1, 0.84)
        for ya in (y0, y0 + 0.28 * h, y0 + 0.84 * h):
            c.shade(x0, x1, ya, ya + 0.003, 0.84)
    c.grain(rng, 0.03)
    out["gv_alu"] = (c.done(), dict(bays=2, floors=2, rough=0.42, metal=0.3, mean_glass=0.3))

    rng = _rng("gv_dock")                   # service side of a podium: roller shutter over a dock, vehicle entrance
    c = Canvas((0.80, 0.80, 0.79))
    c.rect(0.0, 1.0, 0.0, 0.05, (0.30, 0.30, 0.31))
    c.rect(0.04, 0.44, 0.05, 0.78, (0.62, 0.64, 0.66))
    for k in range(18):
        y = 0.05 + k * 0.73 / 18
        c.shade(0.04, 0.44, y, y + 0.012, 0.78)
    c.rect(0.04, 0.44, 0.05, 0.10, (0.16, 0.16, 0.17))
    for k in range(8):
        c.rect(0.04 + k * 0.05, 0.04 + k * 0.05 + 0.025, 0.05, 0.10, (0.86, 0.70, 0.10))
    c.vgrad(0.56, 0.94, 0.05, 0.72, (0.05, 0.05, 0.06), (0.17, 0.17, 0.18))
    c.rect(0.56, 0.94, 0.72, 0.78, (0.86, 0.70, 0.10))
    for k in range(8):
        c.rect(0.56 + k * 0.0475, 0.56 + k * 0.0475 + 0.024, 0.72, 0.78, (0.10, 0.10, 0.10))
    c.shade(0.0, 1.0, 0.80, 0.82, 0.7)
    c.grain(rng, 0.05)
    out["gv_dock"] = (c.done(), dict(bays=2, floors=1, rough=0.6, metal=0.2, mean_glass=0.1))

    rng = _rng("gv_corrugated")             # corrugated metal siding, weathered, a row of small high windows
    c = Canvas((0.93, 0.93, 0.93))
    x = (np.arange(N) + 0.5) / N
    c.a *= (0.93 + 0.07 * np.sin(2 * np.pi * 48 * x))[None, :, None]
    for x0, x1, y0, y1 in _cells(2, 2):
        w, h = x1 - x0, y1 - y0
        if y0 > 0.4:
            window(c, rng, x0 + 0.22 * w, x1 - 0.22 * w, y0 + 0.52 * h, y0 + 0.80 * h, splits=3, sill=False, blind=0.0,
                   frame_colour=(0.42, 0.43, 0.45))
        c.shade(x0, x1, y0, y0 + 0.006, 0.8)
    from shg.textures import noise
    streak = noise(rng, N, 1.4)[:1].repeat(N, axis=0) * np.linspace(1.0, 0.3, N)[:, None]
    c.a *= (1.0 - 0.16 * streak)[..., None]
    c.grain(rng, 0.08, 1.8)
    out["gv_corrugated"] = (c.done(), dict(bays=2, floors=2, rough=0.7, metal=0.35, mean_glass=0.05))

    rng = _rng("gv_shutter")                # old factory ground storey: wide roller shutter, steel door, block wall
    c = Canvas((0.84, 0.83, 0.81))
    c.rect(0.0, 1.0, 0.0, 0.04, (0.34, 0.34, 0.35))
    c.rect(0.03, 0.34, 0.04, 0.80, (0.50, 0.55, 0.60))
    for k in range(20):
        y = 0.04 + k * 0.76 / 20
        c.shade(0.03, 0.34, y, y + 0.011, 0.76)
    c.rect(0.03, 0.34, 0.80, 0.86, (0.36, 0.38, 0.40))
    c.rect(0.40, 0.47, 0.04, 0.60, (0.36, 0.42, 0.46))
    c.rect(0.455, 0.462, 0.30, 0.36, (0.75, 0.75, 0.75))
    window(c, rng, 0.53, 0.84, 0.44, 0.74, splits=3, sill=True, blind=0.0, frame_colour=(0.40, 0.41, 0.43))
    for k in range(7):
        c.rect(0.53 + k * 0.05, 0.53 + k * 0.05 + 0.006, 0.44, 0.74, (0.30, 0.30, 0.31))
    c.rect(0.50, 1.0, 0.04, 0.40, (0.72, 0.71, 0.69), 0.6)
    for k in range(5):
        c.shade(0.50, 1.0, 0.04 + k * 0.08, 0.044 + k * 0.08, 0.82)
    c.grain(rng, 0.08, 1.8)
    out["gv_shutter"] = (c.done(), dict(bays=2, floors=1, rough=0.75, metal=0.2, mean_glass=0.08))
    return out


def write_textures(out_dir, quality=88):
    """Write gv_*.jpg next to the facade textures. Returns tex_info entries like sbg.facade.write_all."""
    import rasterio
    info = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (img, meta) in _textures().items():
            data = np.clip(np.round(np.transpose(img, (2, 0, 1)) * 255), 0, 255).astype(np.uint8)
            with rasterio.open(out_dir / f"{name}.jpg", "w", driver="JPEG", width=img.shape[1], height=img.shape[0],
                               count=3, dtype="uint8", QUALITY=quality) as dst:
                dst.write(data)
            info[name] = dict(meta, mean=[round(float(v), 4) for v in (img ** 2.2).mean(axis=(0, 1))])
    return info
