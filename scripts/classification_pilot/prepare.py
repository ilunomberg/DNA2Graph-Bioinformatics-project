"""Audit the original nonlinear cohort, freeze grouped splits, and cache native crops."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
import tifffile

from ..squiggle_pilot.dataset import SOURCES, inventory
from .inputs import CONTEXT, RESOLUTION, eligible, model_input, original_prediction, read_csv, write_json, write_rows


SPLITS = ("train", "validation", "test")
FRACTIONS = np.asarray([.70, .15, .15])
SEED = 27413


def previous_parents(pilot):
    sources = ("split.csv", "followup_v2/independent_isolation/frozen_region_manifest.csv", "graft_feasibility/manifest.csv")
    names = set()
    for source in sources:
        for row in read_csv(pilot/source):
            names.add(row.get("image_stem") or Path(row["source_tiff"]).stem)
    return names, sources


def count_table(rows, per_split):
    groups = defaultdict(list)
    for r in rows:
        for sample in (r["sample"], "all"):
            k = (r["split"] if per_split else "all", sample, r["expert_code"], r["expert_label"])
            groups[k].append(r["parent_id"])
    sample_names = ["all", *sorted({r["sample"] for r in rows})]
    labels = sorted({(int(r["expert_code"]), r["expert_label"]) for r in rows})
    result = []
    for split in SPLITS if per_split else ("all",):
        for sample in sample_names:
            for code, label in labels:
                parents = groups[(split, sample, str(code), label)]
                result.append({"split": split, "sample": sample, "category_id": code, "category": label,
                               "objects": len(parents), "parent_TIFFs": len(set(parents))})
    return result


def grouped_split(rows, label_count, development):
    """Balance counts by sample and label with one shared TIFF-level assignment."""
    rng = np.random.default_rng(SEED)
    parents = sorted({r["parent_id"] for r in rows})
    index = {name: i for i, name in enumerate(parents)}
    n = len(parents)
    sample_names = sorted({r["sample"] for r in rows})
    matrix = np.zeros((n, label_count), dtype=int)
    parent_sample = {}
    parent_stem = {}
    for row in rows:
        i = index[row["parent_id"]]
        matrix[i, row["label_index"]] += 1
        parent_sample[i] = row["sample"]
        parent_stem[i] = row["image_stem"]
    assign_cost = rng.uniform(0, .000001, size=n*3).tolist()
    lower, upper = [0.]*(n*3), [1.]*(n*3)
    for i, stem in parent_stem.items():
        if stem in development:
            upper[i*3+2] = 0.
    row_index, col_index, values, min_row, max_row = [], [], [], [], []

    def constraint(columns, coefficients, low=-np.inf, high=np.inf):
        k = len(min_row)
        row_index.extend([k]*len(columns))
        col_index.extend(columns)
        values.extend(coefficients)
        min_row.append(low)
        max_row.append(high)

    def balance(measure, weight):
        nonzero = np.flatnonzero(measure)
        total = measure.sum()
        for j, frac in enumerate(FRACTIONS):
            target = float(frac*total)
            if not target:
                continue
            offset = len(assign_cost)
            assign_cost.append(weight/max(2., target))
            lower.append(0.)
            upper.append(np.inf)
            cols = [int(i*3+j) for i in nonzero]+[offset]
            mass = measure[nonzero].astype(float)
            constraint(cols, [*mass,-1.], high=target)
            constraint(cols, [*(-mass),-1.], high=-target)

    for i in range(n):
        constraint([i*3+j for j in range(3)], [1.,1.,1.], low=1., high=1.)
    balance(matrix.sum(axis=1), 8.)
    balance(np.ones(n), 3.)
    fixed_test_pool = np.asarray([parent_stem[i] not in development for i in range(n)])
    for c in range(label_count):
        mass = matrix[:,c]
        balance(mass, 1.)
        appearances = np.flatnonzero(mass)
        for split in range(3):
            enough = len(appearances)>=3 and np.any(fixed_test_pool[appearances])
            if split==0 or enough:
                constraint([int(i*3+split) for i in appearances], [1.]*len(appearances), low=1.)
    for sample in sample_names:
        belongs = np.asarray([parent_sample[i]==sample for i in range(n)])
        balance(belongs, 2.)
        balance(matrix.sum(axis=1)*belongs, 2.)
        for c in range(label_count):
            balance(matrix[:,c]*belongs, .27)
    A = sparse.csc_matrix((values, (row_index,col_index)),shape=(len(min_row),len(assign_cost)))
    answer = milp(assign_cost, integrality=[1]*(n*3)+[0]*(len(assign_cost)-n*3), bounds=Bounds(lower,upper),
                  constraints=LinearConstraint(A,min_row,max_row),options={"time_limit":35.,"mip_rel_gap":.025})
    if answer.x is None:
        raise RuntimeError(f"No usable TIFF-level split: {answer.message}")
    raw = answer.x[:n*3].reshape(n,3)
    if np.max(np.abs(raw-np.round(raw)))>1e-5 or not np.all(np.round(raw).sum(axis=1)==1):
        raise RuntimeError("TIFF-level assignment is not integral")
    assigned = {p:SPLITS[int(np.argmax(v))] for p,v in zip(parents,raw)}
    for row in rows:
        row["split"] = assigned[row["parent_id"]]
        if row["split"]=="test" and row["image_stem"] in development:
            raise RuntimeError("A previously reviewed TIFF entered the holdout")
    info = {"method":"deterministic TIFF-grouped integer optimization", "seed":SEED,"target_fractions":FRACTIONS.tolist(),
            "solver_status":answer.message,"objective":float(answer.fun),"parent_TIFFs":n,
            "physical_grouping":"sample and original TIFF stem; no alternate versions of the same field were identified in the final export",
            "parent_counts":dict(Counter(assigned.values()))}
    return info


def plan(root, pilot, out):
    out.mkdir(parents=True,exist_ok=False)
    dev, source_lists = previous_parents(pilot)
    objects, reports, audit = inventory(root)
    raw_records, source_exclusions = {}, []
    class_counts = Counter()
    schemas = {}
    for sample in SOURCES:
        analysis = root/"Analysis"/sample
        batch = read_csv(analysis/"classification_final.csv")
        schemas[sample] = list(batch[0])
        classified = {row["image_stem"] for row in batch}
        excluded = set((analysis/"_state"/"excluded_images.txt").read_text().split())
        for path in sorted((root/"source"/SOURCES[sample]).glob("*.tif")):
            if path.stem not in classified and path.stem in excluded:
                source_exclusions.append({"sample":sample, "image_stem":path.stem, "tiff":str(path),
                                          "reason":"Listed in expert workflow excluded_images.txt and absent from classification_final.csv"})
        for row in batch:
            key = sample,row["image_stem"],f"{int(row['group2_no']):03d}"
            if key in raw_records:
                raise ValueError(f"Duplicate annotation key {key}")
            raw_records[key] = row
            class_counts[original_prediction(row)] += 1
    if len(raw_records) != len(objects):
        raise ValueError("The final CSVs and inventory disagree on the row count")
    all_codes = sorted({(int(r["category"]),r["category_name"]) for r in raw_records.values()})
    if len({code for code,_ in all_codes})!=len(all_codes) or len({label for _,label in all_codes})!=len(all_codes):
        raise ValueError("Expert IDs and labels are not one-to-one")
    label_mapping = [{"index":i,"category_id":code,"category":label} for i,(code,label) in enumerate(all_codes)]
    lookup = {str(r["category_id"]):r["index"] for r in label_mapping}
    write_json(out/"label_mapping.json",label_mapping)
    report_by_key = {(r["sample"],r["image_stem"],r["group2_no"]):r for r in reports}
    manifest, exclusions = [], []
    shapes = {}
    for obj in sorted(objects,key=lambda row:row.key):
        source = raw_records[obj.key]
        if not eligible(source):
            exclusions.append({"sample":obj.sample,"image_stem":obj.stem,"group2_no":obj.number,
                               "reason":"ineligible original DNA2Graph class","original_prediction":original_prediction(source)})
            continue
        row = report_by_key.get(obj.key)
        if row is None:
            exclusions.append({"sample":obj.sample,"image_stem":obj.stem,"group2_no":obj.number,"reason":"ROI or TIFF missing"})
            continue
        if str(obj.source) not in shapes:
            with tifffile.TiffFile(obj.source) as tif:
                p = tif.pages[0]
                shapes[str(obj.source)] = p.imagewidth,p.imagelength,str(p.dtype)
        iw,ih,dtype = shapes[str(obj.source)]
        bx,by,bw,bh = obj.bbox
        x0,y0 = max(0,min(bx,row["roi_left"])-CONTEXT),max(0,min(by,row["roi_top"])-CONTEXT)
        x1,y1 = min(iw,max(bx+bw,row["roi_right"]+1)+CONTEXT),min(ih,max(by+bh,row["roi_bottom"]+1)+CONTEXT)
        if not (x0<x1 and y0<y1 and x0<=row["roi_left"]<=row["roi_right"]<x1 and y0<=row["roi_top"]<=row["roi_bottom"]<y1):
            exclusions.append({"sample":obj.sample,"image_stem":obj.stem,"group2_no":obj.number,"reason":"invalid crop geometry"})
            continue
        manifest.append({**row,"original_prediction":original_prediction(source),"roi_name":source["roi_name"],
                         "label_index":lookup[obj.expert_code],"parent_id":f"{obj.sample}/{obj.stem.casefold()}",
                         "key":"/".join(obj.key),"cache_index":len(manifest),
                         "crop_x0":x0,"crop_y0":y0,"crop_x1":x1,"crop_y1":y1,"native_width":x1-x0,"native_height":y1-y0,
                         "parent_width":iw,"parent_height":ih,"native_dtype":dtype,"previous_development":obj.stem in dev})
    write_rows(out/"exclusions.csv",exclusions,["sample","image_stem","group2_no","reason","original_prediction"])
    write_rows(out/"source_tiff_exclusions.csv", source_exclusions, ["sample","image_stem","tiff","reason"])
    audit.update(csv_schemas=schemas, original_predictions=dict(class_counts), authoritative_final_rows=len(raw_records),
                 consistently_eligible_rows=len(manifest), rows_excluded=len(exclusions),
                 original_eligibility_source="roi_name, validated against original DNA2Graph group names",
                 original_prediction_classes=sorted(class_counts), all_final_rows_originally_non_linear=set(class_counts)=={"NON_LINEAR"},
                 category_legend="Category ID and name pairs in classification_final.csv; no separate exclusion legend found",
                 sample_dtype_counts=dict(Counter(dtype for _,_,dtype in shapes.values())),
                 previous_development_parents=sorted(dev), previous_development_manifests=list(source_lists))
    write_json(out/"audit.json",audit)
    if audit["discrepancies"]:
        raise RuntimeError(f"Inventory did not reconcile; inspect {out/'audit.json'}")
    if not manifest or {r["label_index"] for r in manifest}!=set(range(len(label_mapping))):
        raise RuntimeError("An expert category has no usable eligible rows")
    split = grouped_split(manifest,len(label_mapping),dev)
    write_rows(out/"manifest.csv",manifest)
    write_rows(out/"category_counts.csv",count_table(manifest,False))
    write_rows(out/"split_counts.csv",count_table(manifest,True))
    split["manifest_sha256"] = sha256((out/"manifest.csv").read_bytes()).hexdigest()
    split["object_counts"] = dict(Counter(r["split"] for r in manifest))
    write_json(out/"assignment.json",split)
    print(f"Frozen {len(manifest)} eligible records, {split['object_counts']}",flush=True)


def read_native(row, pixels):
    x0,y0,x1,y1 = [int(row[k]) for k in ("crop_x0","crop_y0","crop_x1","crop_y1")]
    return np.asarray(pixels[y0:y1,x0:x1])


def montage(path, rows, cache, labels, side):
    rng = np.random.default_rng(SEED)
    tiles = []
    for label in labels:
        options = [r for r in rows if r["split"]=="train" and int(r["label_index"])==label["index"]]
        chosen = options[int(rng.integers(len(options)))]
        tiles.append((label["category"], chosen))
    train = sorted((r for r in rows if r["split"]=="train"),key=lambda r:max(int(r["native_width"]),int(r["native_height"])))
    tiles += [("Small crop",train[len(train)//20]),("Median crop",train[len(train)//2]),
              ("95th-percentile crop",train[int(.95*len(train))]),("Largest crop",train[-1])]
    width = 185
    board = Image.new("RGB",(width*4,222*3),"#24292f")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("arial.ttf",15)
    for i,(category,row) in enumerate(tiles):
        tile = Image.fromarray(cache[int(row["cache_index"])]).resize((174,174),Image.Resampling.LANCZOS).convert("RGB")
        x,y = i%4*width,i//4*222
        board.paste(tile,(x+5,y+29))
        draw.text((x+5,y+6),category,font=font,fill="white")
        draw.text((x+5,y+205),f"{row['native_width']} × {row['native_height']} native",font=font,fill="#dfe7ef")
    board.save(path)


def prepare_cache(out, cache_path, side, workers):
    rows = read_csv(out/"manifest.csv")
    assignment = json.loads((out/"assignment.json").read_text())
    if sha256((out/"manifest.csv").read_bytes()).hexdigest()!=assignment["manifest_sha256"]:
        raise RuntimeError("The frozen manifest changed before crop preparation")
    if not all(eligible(r) for r in rows):
        raise RuntimeError("The manifest contains an ineligible original candidate")
    cache_path.parent.mkdir(parents=True,exist_ok=True)
    shape = (len(rows),side,side)
    if cache_path.exists():
        cache = np.lib.format.open_memmap(cache_path,mode="r+")
        if cache.shape != shape or cache.dtype != np.uint8:
            raise RuntimeError(f"Incompatible crop cache at {cache_path}; choose a new cache path")
    else:
        cache = np.lib.format.open_memmap(cache_path,mode="w+",dtype=np.uint8,shape=shape)
    parents = defaultdict(list)
    for row in rows:
        parents[row["tiff"]].append(row)

    def one_parent(task):
        name, batch = task
        pixels = tifffile.memmap(name,mode="r")
        outputs, failures = [], []
        for row in sorted(batch,key=lambda r:(int(r["crop_y0"]),int(r["crop_x0"]))):
            try:
                im, transform = model_input(read_native(row,pixels),side)
                cache[int(row["cache_index"])] = im
            except Exception as error:
                failures.append({"key":row["key"],"source":name,"reason":repr(error)})
                continue
            outputs.append({"key":row["key"],"cache_index":int(row["cache_index"]),**transform})
        return outputs,failures

    transforms, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(batch,failed) in enumerate(pool.map(one_parent,sorted(parents.items())),1):
            transforms.extend(batch)
            failures.extend(failed)
            if i%35==0 or i==len(parents):
                print(f"Prepared {i}/{len(parents)} TIFFs ({len(transforms)} crops)",flush=True)
    write_rows(out/"crop_failures.csv",failures,["key","source","reason"])
    if failures or len(transforms)!=len(rows):
        raise RuntimeError("Could not prepare every frozen crop; see crop_failures.csv")
    write_rows(out/"transforms.csv",sorted(transforms,key=lambda r:r["cache_index"]))
    train = [int(r["cache_index"]) for r in rows if r["split"]=="train"]
    total, squares, size = 0., 0., 0
    for offset in range(0,len(train),48):
        pixels = cache[train[offset:offset+48],::4,::4].astype(np.float32)/255.
        total += float(pixels.sum(dtype=np.float64))
        squares += float(np.square(pixels).sum(dtype=np.float64))
        size += pixels.size
    mean = total/size
    sd = (max(0.,squares/size-mean**2))**.5
    settings = {"side":side,"native_context_px":CONTEXT,"input_dtype":"uint8/uint16 grayscale",
                "local_contrast":"Per-crop P02–P98, intensity clamp, and median letterbox padding",
                "resize":"whole object, native aspect ratio, Lanczos", "channels":"same standardized grayscale plane repeated three times",
                "grayscale_mean":mean,"grayscale_std":sd,"fit_split":"train only, one pixel per 4×4 input block",
                "cache_path":str(cache_path.resolve()),"manifest_sha256":assignment["manifest_sha256"]}
    width = np.array([int(r["native_width"]) for r in rows if r["split"]=="train"])
    height = np.array([int(r["native_height"]) for r in rows if r["split"]=="train"])
    summary = {"percentiles":[0,25,50,75,90,95,99,100],
               "train_crop_width_height_longer_side":np.percentile(np.column_stack((width,height,np.maximum(width,height))),
                                                                   [0,25,50,75,90,95,99,100],axis=0).tolist()}
    write_json(out/"preprocessing.json",settings)
    write_json(out/"native_crop_distribution.json",summary)
    montage(out/"training_inputs.png",rows,cache,json.loads((out/"label_mapping.json").read_text()),side)
    del cache
    print(f"Ready: {len(rows)} crops at {side} px, train mean {mean:.4f}, SD {sd:.4f}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--pilot",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--side",type=int,default=RESOLUTION)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--cache-only",action="store_true",help="Use an already frozen split")
    args = parser.parse_args()
    if not args.cache_only:
        plan(args.root,args.pilot,args.output)
    prepare_cache(args.output,args.cache,args.side,args.workers)
