"""Rasterize DNA2Graph candidate traces on the frozen grayscale input grids."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .inputs import eligible, model_input, read_csv, write_json, write_rows


TRACE_WIDTH = 2
MASK_INPUT = {"format":"binary candidate trace", "raster_width_network_pixels":TRACE_WIDTH,
              "resampling":"draw directly after applying the grayscale crop transform",
              "padding":0, "levels":[0,1]}


def file_hash(path):
    result = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4*1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def trace_pixels(walks, origin, dimensions, transform, side, width=TRACE_WIDTH):
    """Convert absolute (y, x) paths into a binary trace on the letterboxed grid."""
    origin = np.asarray(origin)
    h, w = dimensions
    hh, ww, top, left = (int(transform[k]) for k in ("inner_height","inner_width","pad_top","pad_left"))
    if not (0 < hh <= side and 0 < ww <= side and 0 <= top <= side-hh and 0 <= left <= side-ww):
        raise ValueError("Invalid crop transform")
    image = Image.new("L", (ww,hh))
    draw = ImageDraw.Draw(image)
    for walk in walks:
        local = walk-origin
        if np.any(local < 0) or np.any(local >= (h,w)):
            raise ValueError("The candidate trace extends outside the input crop")
        # Map the centers of native pixels to output pixels before rasterization.
        mapped = np.floor((local+.5)*(hh/h,ww/w)).astype(np.int32)
        if len(mapped) > 1:
            mapped = mapped[np.r_[True, np.any(np.diff(mapped,axis=0)!=0,axis=1)]]
        points = list(map(tuple,mapped[:,::-1].tolist()))
        if len(points)>1:
            draw.line(points, fill=1, width=width)
        elif points:
            draw.point(points[0], fill=1)
    mask = np.zeros((side,side),dtype=np.uint8)
    mask[top:top+hh,left:left+ww] = image
    if not mask.any():
        raise ValueError("Empty candidate trace")
    return mask


def cache(benchmark, out, store, workers=4):
    from ..squiggle_pilot.dataset import decode_walks

    out.mkdir(parents=True,exist_ok=True)
    store.parent.mkdir(parents=True,exist_ok=True)
    if store.exists() or (out/"mask_cache.json").exists():
        raise ValueError("Choose a new mask cache or reuse the previously verified cache")
    manifest_path = benchmark/"manifest.csv"
    transform_path = benchmark/"transforms.csv"
    config = json.loads((benchmark/"training_config.json").read_text())
    manifest_hash, transform_hash = file_hash(manifest_path), file_hash(transform_path)
    if manifest_hash!=config["manifest_sha256"] or transform_hash!=config["transforms_sha256"]:
        raise ValueError("Input manifest or transformations differ from the frozen benchmark")
    manifest, transforms = read_csv(manifest_path), read_csv(transform_path)
    if len(manifest)!=len(transforms):
        raise ValueError("Transform count differs from the frozen manifest")
    side = config["preprocessing"]["side"]
    parents = defaultdict(list)
    for index,(row,transform) in enumerate(zip(manifest,transforms)):
        if not eligible(row) or row["key"]!=transform["key"] or int(row["cache_index"])!=index:
            raise ValueError(f"Unpaired or ineligible input {row['key']}")
        parents[row["archive"]].append((index,row,transform))

    partial = store.with_suffix(".partial.npy")
    shape = (len(manifest),side,(side+7)//8)
    masks = np.lib.format.open_memmap(partial,mode="w+",dtype=np.uint8,shape=shape)

    def one_archive(item):
        path, batch = item
        stats, errors = [], []
        with ZipFile(path) as archive:
            for index,row,transform in batch:
                try:
                    walks,bounds = decode_walks(archive.read(row["member"]))
                    expected = tuple(int(row[k]) for k in ("roi_left","roi_top","roi_right","roi_bottom"))
                    if bounds!=expected:
                        raise ValueError("Trace bounds differ from the frozen ROI")
                    crop = tuple(int(row[k]) for k in ("crop_y0","crop_x0","native_height","native_width"))
                    mask = trace_pixels(walks,crop[:2],crop[2:],transform,side)
                    masks[index] = np.packbits(mask,axis=-1)
                    stats.append(dict(key=row["key"],cache_index=index,original_prediction=row["original_prediction"],
                                      roi_name=row["roi_name"],split=row["split"],sample=row["sample"],
                                      mask_pixels=int(mask.sum()),mask_fraction=float(mask.mean())))
                except (OSError,ValueError,KeyError) as error:
                    errors.append({"key":row["key"],"reason":str(error)})
        return stats,errors

    cohort, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(stats,errors) in enumerate(pool.map(one_archive,parents.items()),1):
            cohort.extend(stats)
            failures.extend(errors)
            if i%50==0 or i==len(parents):
                print(f"Rasterized {len(cohort):,} masks from {i}/{len(parents)} TIFFs",flush=True)
    del masks
    write_rows(out/"mask_failures.csv",failures,["key","reason"])
    if failures or len(cohort)!=len(manifest):
        raise RuntimeError("The complete paired cohort is required. Inspect mask_failures.csv.")
    os.replace(partial,store)
    write_rows(out/"mask_manifest.csv",sorted(cohort,key=lambda row:row["cache_index"]))
    fractions = np.asarray([r["mask_fraction"] for r in cohort])
    write_json(out/"mask_cache.json",{"mask_spec":MASK_INPUT,"cache_path":str(store.resolve()),
               "cache_format":"uint8 containing packed bits along each row, NumPy .npy",
               "shape":list(shape),"manifest_sha256":manifest_hash,"transforms_sha256":transform_hash,
               "mask_manifest_sha256":file_hash(out/"mask_manifest.csv"),"cache_sha256":file_hash(store),
               "source":"XY coordinates and MOVETO/LINETO commands from archived DNA2Graph composite ROIs",
               "source_metadata_used_as_model_input":False, "objects":len(cohort),"parents":len(parents),
               "split_counts":dict(Counter(row["split"] for row in cohort)),
               "foreground_percentiles":dict(zip(("min","p05","median","p95","max"),np.percentile(fractions,[0,5,50,95,100]).tolist()))})


def render(trace_path, crop_path, crop_y, crop_x, output, side):
    """Prepare a preview or an inference mask from one already exported candidate ROI."""
    from ..squiggle_pilot.dataset import decode_walks

    with Image.open(crop_path) as source:
        raw = np.array(source)
    _, transform = model_input(raw,side)
    walks,_ = decode_walks(trace_path.read_bytes())
    mask = trace_pixels(walks,(crop_y,crop_x),raw.shape,transform,side)
    Image.fromarray(mask*255).save(output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage",required=True)
    create = sub.add_parser("cache")
    create.add_argument("--benchmark",type=Path,required=True)
    create.add_argument("--output",type=Path,required=True)
    create.add_argument("--cache",type=Path,required=True)
    create.add_argument("--workers",type=int,default=4)
    one = sub.add_parser("render")
    one.add_argument("--trace",type=Path,required=True)
    one.add_argument("--crop",type=Path,required=True)
    one.add_argument("--origin",type=int,nargs=2,metavar=("Y","X"),required=True)
    one.add_argument("--output",type=Path,required=True)
    one.add_argument("--side",type=int,default=512)
    args = parser.parse_args()
    if args.stage=="cache":
        cache(args.benchmark,args.output,args.cache,args.workers)
    else:
        if args.output.exists():
            parser.error("--output must be a new mask file")
        render(args.trace,args.crop,*args.origin,args.output,args.side)
