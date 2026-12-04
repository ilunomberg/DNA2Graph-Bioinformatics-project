"""Shared candidate eligibility and whole-crop grayscale transformation."""

import csv
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


ORIGINAL_CLASSES = {"BOUNDARY", "LINEAR", "NON_LINEAR"}
ELIGIBLE_ORIGINAL_CLASS = "NON_LINEAR"
COMPONENT_NAME = re.compile(r"(NON_LINEAR|LINEAR|BOUNDARY)_([0-9]+)")
RESOLUTION = 512
CONTEXT = 32


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def original_prediction(row):
    """Use explicit original metadata only; expert labels are never consulted here."""
    stated = (row.get("original_prediction") or "").strip()
    source_name = (row.get("roi_name") or "").strip()
    match = COMPONENT_NAME.fullmatch(source_name) if source_name else None
    if source_name and not match:
        raise ValueError(f"Invalid original DNA2Graph component name {source_name!r}")
    if stated and stated not in ORIGINAL_CLASSES:
        raise ValueError(f"Unknown original DNA2Graph prediction {stated!r}")
    if match and stated and match[1] != stated:
        raise ValueError("Original prediction disagrees with the component name")
    label = stated or (match[1] if match else "")
    if not label:
        raise ValueError("Missing original DNA2Graph prediction")
    return label


def eligible(row):
    return original_prediction(row) == ELIGIBLE_ORIGINAL_CLASS


def crop_from_file(path, parent_path):
    if parent_path and (path.resolve() == parent_path.resolve() or
                        (path.is_file() and parent_path.is_file() and path.samefile(parent_path))):
        raise ValueError("A parent TIFF cannot be used as a candidate crop")
    with Image.open(path) as image:
        if image.mode in ("I", "I;16", "I;16B", "I;16L") and image.format == "PNG":
            pixels = np.array(image)
            if pixels.min() < 0 or pixels.max() > 65535:
                raise ValueError("PNG crop is outside the unsigned 16-bit range")
            return pixels.astype(np.uint16)
        return np.array(image)


def native_candidate_rows(manifest, *, extra_fields=()):
    for row in read_csv(manifest):
        info = {name: row.get(name, "") for name in
                ("key", "crop_path", "sample", "image_stem", "group2_no", "roi_name", *extra_fields)}
        info.update(original_prediction="", status="", reason="")
        try:
            label = original_prediction(row)
        except ValueError as error:
            yield {**info, "status":"invalid_original_metadata", "reason":str(error)}, None
            continue
        info["original_prediction"] = label
        if label != ELIGIBLE_ORIGINAL_CLASS:
            yield {**info, "status":"ineligible", "reason":"Original prediction is outside NON_LINEAR"}, None
            continue
        source = row.get("crop_path") or ""
        parent = row.get("parent_tiff") or row.get("tiff")
        try:
            if not source:
                raise ValueError("Missing candidate crop_path")
            image = crop_from_file(manifest.parent/Path(source), manifest.parent/Path(parent) if parent else None)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            yield {**info, "status":"invalid_crop", "reason":str(error)}, None
            continue
        yield {**info, "status":"scored"}, image


def letterbox_geometry(shape, side):
    """Map the native crop dimensions to the shared input grid."""
    h,w = shape
    if h<1 or w<1 or side<1:
        raise ValueError("Crop dimensions and grid size must be positive")
    scale = side/max(h,w)
    h1,w1 = max(1,round(h*scale)),max(1,round(w*scale))
    top,left = (side-h1)//2,(side-w1)//2
    return {"inner_height":h1,"inner_width":w1,"pad_left":left,"pad_top":top,
            "scale_x":w1/w,"scale_y":h1/h}


def model_input(raw, side=RESOLUTION):
    """Normalize and letterbox a complete native single-channel candidate crop."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or not raw.size or raw.dtype.kind != "u" or raw.dtype.itemsize not in (1, 2):
        raise ValueError(f"Expected a native grayscale uint8 or uint16 crop, got {raw.shape} / {raw.dtype}")
    # Statistics belong to this crop only. A coarse regular lattice keeps the cost bounded.
    stride = max(1, int(np.sqrt(raw.size/32000)))
    low, middle, high = map(float, np.percentile(raw[::stride, ::stride], [2, 50, 98]))
    span = max(high-low, 4 if raw.dtype.itemsize == 1 else 32)
    lookup = np.rint(np.clip((np.arange(256 if raw.dtype.itemsize == 1 else 65536)-low)*255/span, 0, 255)).astype(np.uint8)
    geometry = letterbox_geometry(raw.shape,side)
    h1,w1,top,left = (geometry[k] for k in ("inner_height","inner_width","pad_top","pad_left"))
    background = int(np.clip(round((middle-low)*255/span), 0, 255))
    image = Image.fromarray(lookup[raw]).resize((w1,h1),Image.Resampling.LANCZOS)
    output = np.full((side,side),background,dtype=np.uint8)
    output[top:top+h1,left:left+w1] = image
    return output, {"low_p02":low,"median":middle,"high_p98":high,"pad_value":background,**geometry}
