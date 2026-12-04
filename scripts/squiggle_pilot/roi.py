"""Read the absolute polylines from a DNA2Graph ImageJ segmentation ROI."""

import struct

import numpy as np


def roi_bounds(data):
    if len(data) < 64 or data[:4] != b"Iout" or data[6] != 1:
        raise ValueError("Expected an ImageJ composite ROI")
    top, left, bottom, right = struct.unpack_from(">4H", data, 8)
    return left, top, right, bottom


def decode_walks(data):
    """Decode the absolute MOVETO/LINETO paths used by DNA2Graph segmentation ROIs."""
    bounds = roi_bounds(data)
    count = struct.unpack_from(">I", data, 36)[0]
    if not count or count % 3 or len(data) < 64 + count * 4:
        raise ValueError("Invalid DNA2Graph walk payload size")
    triples = np.frombuffer(data, dtype=">f4", count=count, offset=64).reshape(-1, 3)
    opcodes = triples[:, 0]
    if opcodes[0] != 0 or np.any((opcodes != 0) & (opcodes != 1)):
        raise ValueError("ROI contains commands other than MOVETO and LINETO")
    xy = triples[:, 1:]
    if not np.all(np.isfinite(xy)) or not np.array_equal(xy, np.rint(xy)):
        raise ValueError("Expected finite integer DNA2Graph coordinates")
    xy = xy.astype(np.int32)
    low, high = xy.min(axis=0), xy.max(axis=0)
    if tuple((*low, *high)) != bounds:
        raise ValueError(f"ROI path does not match header bounds {bounds}")
    return np.split(xy[:, ::-1], np.flatnonzero(opcodes == 0)[1:]), bounds
