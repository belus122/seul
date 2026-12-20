"""Minimal ESRI shapefile reader (Point / PolyLine, 2-D or Z/M variants) + DBF attributes.

Written here so the project does not need an extra vector-GIS dependency.
Files are read straight out of the raw zip archive; nothing is extracted or modified.
"""
import struct
import zipfile

import numpy as np

_POINT, _POLYLINE = (1, 11, 21), (3, 13, 23)


def open_zip(path):
    """Zip whose member names are stored in CP949 (Korean Windows)."""
    z = zipfile.ZipFile(path, metadata_encoding="cp949")
    return z, {i.filename: i for i in z.infolist()}


def read_dbf(buf, fields, encoding="cp949"):
    """{field: list} for the requested fields. Numeric fields come back as float (NaN if blank)."""
    n_rec, header_len, rec_len = struct.unpack("<IHH", buf[4:12])
    layout, off, pos = {}, 32, 1
    while buf[off] != 0x0D:
        name = buf[off:off + 11].split(b"\0")[0].decode(encoding)
        layout[name] = (pos, buf[off + 16], chr(buf[off + 11]))
        pos += buf[off + 16]
        off += 32
    table = np.frombuffer(buf, np.uint8, n_rec * rec_len, header_len).reshape(n_rec, rec_len)
    out = {}
    for name in fields:
        start, length, kind = layout[name]
        raw = [bytes(r).decode(encoding).strip() for r in table[:, start:start + length]]
        out[name] = np.array([float(v) if v else np.nan for v in raw]) if kind in "NF" else raw
    return out


def read_points(buf):
    """(n, 2) array of point coordinates, in record order."""
    out, off = [], 100
    while off < len(buf):
        length = struct.unpack(">i", buf[off + 4:off + 8])[0] * 2
        if struct.unpack("<i", buf[off + 8:off + 12])[0] in _POINT:
            out.append(struct.unpack("<2d", buf[off + 12:off + 28]))
        else:
            out.append((np.nan, np.nan))
        off += 8 + length
    return np.array(out)


def read_polylines(buf):
    """List (one entry per record) of lists of (n, 2) float arrays (one per part)."""
    out, off = [], 100
    while off < len(buf):
        length = struct.unpack(">i", buf[off + 4:off + 8])[0] * 2
        rec = off + 8
        parts_out = []
        if struct.unpack("<i", buf[rec:rec + 4])[0] in _POLYLINE:
            n_parts, n_points = struct.unpack("<2i", buf[rec + 36:rec + 44])
            parts = list(struct.unpack(f"<{n_parts}i", buf[rec + 44:rec + 44 + 4 * n_parts])) + [n_points]
            xy = np.frombuffer(buf, "<f8", n_points * 2, rec + 44 + 4 * n_parts).reshape(-1, 2)
            parts_out = [xy[a:b] for a, b in zip(parts[:-1], parts[1:])]
        out.append(parts_out)
        off += 8 + length
    return out
