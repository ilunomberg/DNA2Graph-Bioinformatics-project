"""Read the Ilan annotation exports without modifying the source dataset."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from PIL import Image

from .roi import decode_walks, roi_bounds


SOURCES = {
    "Rac19_A1": "Rac19_A1_UG_AD6899_NT",
    "Rac19_A3": "Rac19_A3_UG_AD6899_HU_2nd_try_processed",
    "Rac19_A5": "Rac19_A5_UG_AD6899_HU_ATRi",
}
EXPECTED = {"source_tiffs": 204, "classified_tiffs": 197, "rows": 12446,
            "pngs": 1786, "rois": 12446, "truncated_pngs": 25}


@dataclass(frozen=True)
class Annotation:
    sample: str
    stem: str
    number: str
    object_id: str
    expert_code: str
    expert_label: str
    prediction: str
    bbox: tuple
    display: tuple
    source: Path
    archive: Path
    member: str
    png: Path | None

    @property
    def key(self):
        return self.sample, self.stem, self.number


def read_roi(row):
    with ZipFile(row.archive) as archive:
        return decode_walks(archive.read(row.member))


def extends(bounds, bbox):
    left, top, right, bottom = bounds
    x, y, w, h = bbox
    return max(0, x - left), max(0, y - top), max(0, right - x - w), max(0, bottom - y - h)


def inventory(root):
    rows, records, discrepancies = [], [], []
    totals = Counter()
    per_sample = {}
    for sample, source_folder in SOURCES.items():
        analysis = root / "Analysis" / sample
        source = root / "source" / source_folder
        with (analysis / "classification_final.csv").open(encoding="utf-8-sig", newline="") as file:
            batch = list(csv.DictReader(file))
        counts = Counter()
        images = {p.stem: p for p in source.glob("*.tif")}
        classified = {r["image_stem"] for r in batch}
        counts.update(source_tiffs=len(images), classified_tiffs=len(classified), rows=len(batch))
        done = set((analysis / "_state" / "done_images.txt").read_text().split())
        excluded = set((analysis / "_state" / "excluded_images.txt").read_text().split())
        archives = {p.name for p in (analysis / "rois").glob("*.zip")}
        expected_archives = {f"{stem}_categorized_rois.zip" for stem in classified}
        if done != classified or classified & excluded or set(images) - classified - excluded:
            discrepancies.append(f"{sample}: classified, done, excluded or source lists disagree")
        if archives != expected_archives:
            discrepancies.append(f"{sample}: ROI archive names disagree with the final CSV")
        by_stem = defaultdict(list)
        for r in batch:
            stem = r["image_stem"]
            number = f"{int(r['group2_no']):03d}"
            code, label = r["category"], r["category_name"]
            png = None if code == "1" else analysis / f"{code}_{label}" / f"{stem}{number}.png"
            prediction = r["roi_name"].rsplit("_", 1)[0]
            row = Annotation(sample, stem, number, r["id"], code, label, prediction,
                             tuple(int(r[f"bbox_{k}"]) for k in "xywh"),
                             (int(r["disp_min"]), int(r["disp_max"])), source / f"{stem}.tif",
                             analysis / "rois" / f"{stem}_categorized_rois.zip", f"{number}_{label}.roi", png)
            rows.append(row)
            by_stem[stem].append(row)
        expected_pngs = {row.png for batch_rows in by_stem.values() for row in batch_rows if row.png}
        paths = set(analysis.rglob("*.png"))
        counts["pngs"] = len(paths)
        for path in sorted(expected_pngs ^ paths):
            discrepancies.append(f"{sample}: {'missing' if path in expected_pngs else 'extra'} crop {path.name}")
        for stem, annotations in sorted(by_stem.items()):
            if stem not in images or annotations[0].archive.name not in archives:
                discrepancies.append(f"{sample}: missing TIFF or archive for {stem}")
                continue
            with tifffile.TiffFile(images[stem]) as tif:
                page = tif.pages[0]
                width, height = page.imagewidth, page.imagelength
            with ZipFile(annotations[0].archive) as archive:
                members = Counter(info.filename for info in archive.infolist() if not info.is_dir())
                if members != Counter(row.member for row in annotations):
                    discrepancies.append(f"{sample}: ZIP members disagree with CSV for {stem}")
                for row in annotations:
                    if row.member not in members:
                        continue
                    with archive.open(row.member) as stream:
                        bounds = roi_bounds(stream.read(64))
                    x, y, w, h = row.bbox
                    left, top, right, bottom = bounds
                    if not (0 <= x < x+w <= width and 0 <= y < y+h <= height
                            and 0 <= left <= right < width and 0 <= top <= bottom < height):
                        discrepancies.append(f"{row.key}: coordinates outside the source TIFF")
                    extension = extends(bounds, row.bbox)
                    truncated = bool(row.png and any(extension))
                    counts["truncated_pngs"] += truncated
                    counts["rois"] += 1
                    records.append({
                        "sample": sample, "image_stem": stem, "group2_no": row.number,
                        "id": row.object_id, "expert_code": row.expert_code, "expert_label": row.expert_label,
                        "original_prediction": row.prediction, "tiff": str(row.source),
                        "archive": str(row.archive), "member": row.member, "png": str(row.png or ""),
                        "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h, "roi_left": left,
                        "roi_top": top, "roi_right": right, "roi_bottom": bottom, "truncated_png": truncated,
                        "outside_left": extension[0], "outside_top": extension[1],
                        "outside_right": extension[2], "outside_bottom": extension[3],
                    })
        totals.update(counts)
        per_sample[sample] = dict(counts)
    if len({row.key for row in rows}) != len(rows):
        discrepancies.append("Duplicate (sample, image_stem, group2_no) in final classifications")
    for field, expected in EXPECTED.items():
        if totals[field] != expected:
            discrepancies.append(f"{field}: expected {expected}, found {totals[field]}")
    return rows, records, {"totals": dict(totals), "samples": per_sample, "discrepancies": discrepancies}


def crop_tiff(path, bounds, padding):
    """Read a bounded, native-resolution crop from an uncompressed source TIFF."""
    pixels = tifffile.memmap(path, mode="r")
    left, top, right, bottom = bounds
    x, y = max(0, left - padding), max(0, top - padding)
    x1, y1 = min(pixels.shape[1], right + padding + 1), min(pixels.shape[0], bottom + padding + 1)
    return np.array(pixels[y:y1, x:x1]), (x, y), (x, y, x1, y1)


def crop_annotation(row, padding, dilation_size):
    from scipy import ndimage as ndi
    from skimage.draw import line

    walks, bounds = read_roi(row)
    image, origin, window = crop_tiff(row.source, bounds, padding)
    local_walks = [walk - origin[::-1] for walk in walks]
    raster = np.zeros(image.shape, dtype=bool)
    for walk in local_walks:
        raster[tuple(walk.T)] = True
        for start, end in zip(walk[:-1], walk[1:]):
            if np.max(np.abs(end - start)) > 1:
                raster[line(*start, *end)] = True
    mask = ndi.maximum_filter(raster, size=dilation_size, mode="constant")
    return image, mask, local_walks, origin, window


def check_loader(row, mask, local_walks, origin, expect_truncation):
    _, bounds = read_roi(row)
    truncated = any(extends(bounds, row.bbox)) and row.png is not None
    if truncated != expect_truncation:
        raise RuntimeError(f"Unexpected PNG clipping status for {row.key}")
    all_coords = np.concatenate(local_walks)
    y, x = all_coords.T
    if y.min() < 0 or x.min() < 0 or y.max() >= mask.shape[0] or x.max() >= mask.shape[1]:
        raise RuntimeError(f"Context crop misses ROI coordinates for {row.key}")
    if not np.all(mask[y, x]):
        raise RuntimeError(f"Raster failed to preserve paths for {row.key}")
    result = {"key": row.key, "origin_xy": origin, "stored_png_clips_roi": truncated,
              "checked_stored_png": bool(row.png), "source_prediction": row.prediction,
              "all_roi_points_in_rebuilt_crop": True}
    if row.png:
        with Image.open(row.png) as png:
            if png.size != row.bbox[2:]:
                raise RuntimeError(f"Stored PNG dimensions disagree with CSV for {row.key}")
            png.verify()
    return result
