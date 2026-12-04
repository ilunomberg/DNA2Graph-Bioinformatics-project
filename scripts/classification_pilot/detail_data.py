"""Select one native-resolution detail window from an eligible candidate trace."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..squiggle_pilot.roi import decode_walks
from .inputs import eligible, model_input, read_csv, write_json, write_rows
from .mask_data import file_hash


DETAIL = {"native_window_pixels":384,"network_side":256,"bend_half_span_nodes":12,
          "selection":"Trace junction nearest the trace bounds midpoint, strongest sustained bend, then trace midpoint",
          "window_edge_rule":"Shift inside the supplied candidate crop",
          "intensity":"Original crop convention applied to the detail window"}
WIDE_DETAIL = {**DETAIL,"native_window_pixels":1536}


def focus(walks, origin, shape, bend_half_span=12):
    local = [walk.astype(np.int64)-origin for walk in walks]
    points = np.concatenate(local)
    if not len(points) or np.any(points<0) or np.any(points>=shape):
        raise ValueError("The complete candidate trace must lie inside the supplied crop")
    center = (points.min(0)+points.max(0))/2
    width = shape[1]
    identifiers = [walk[:,0]*width+walk[:,1] for walk in local]
    edges = np.concatenate([np.sort(np.column_stack((p[:-1],p[1:])),axis=1) for p in identifiers],axis=0)
    edges = np.unique(edges[edges[:,0]!=edges[:,1]],axis=0)
    vertices,degrees = np.unique(edges.reshape(-1),return_counts=True)
    junctions = np.transpose(np.divmod(vertices[degrees>=3],width))
    if len(junctions):
        return junctions[np.argmin(((junctions-center)**2).sum(1))],"junction",len(junctions)

    locations, scores = [], []
    span = bend_half_span
    for walk in local:
        if len(walk)<=2*span:
            continue
        middle = walk[span:-span]
        first,last = middle-walk[:-2*span],walk[2*span:]-middle
        norm = np.linalg.norm(first,axis=1)*np.linalg.norm(last,axis=1)
        cosine = np.divide((first*last).sum(1),norm,out=np.ones_like(norm),where=norm>0)
        locations.append(middle)
        scores.append(1-np.clip(cosine,-1,1))
    if scores:
        scores = np.concatenate(scores)
        # A near-tie is broken by proximity to the candidate center.
        if scores.max()>.05:
            bends = np.concatenate(locations)[scores>=.95*scores.max()]
            return bends[np.argmin(((bends-center)**2).sum(1))],"bend",0
    return points[np.argmin(((points-center)**2).sum(1))],"center",0


def detail_image(raw, walks, origin, spec=DETAIL):
    """Return a detail image and coordinates in the same original TIFF frame."""
    selected = focus(walks,origin,raw.shape,spec["bend_half_span_nodes"])
    return window_image(raw,origin,selected,spec)


def window_image(raw, origin, selected, spec):
    size = spec["native_window_pixels"]
    center,rule,junctions = selected
    h,w = raw.shape
    y,x = np.clip(center-size//2,0,(max(0,h-size),max(0,w-size)))
    y1,x1 = min(h,y+size),min(w,x+size)
    view,transform = model_input(raw[y:y1,x:x1],spec["network_side"])
    oy,ox = origin
    return view, {"focus_rule":rule,"junctions":junctions,"focus_y":int(center[0])+oy,"focus_x":int(center[1])+ox,
                  "detail_y0":int(y)+oy,"detail_x0":int(x)+ox,"detail_y1":int(y1)+oy,"detail_x1":int(x1)+ox,
                  "detail_scale_x":transform["scale_x"],"detail_scale_y":transform["scale_y"]}


def create(benchmark, out, store, workers=4, spec=DETAIL):
    import tifffile
    from .prepare import read_native

    out.mkdir(parents=True,exist_ok=True)
    store.parent.mkdir(parents=True,exist_ok=True)
    if store.exists() or (out/"detail_cache.json").exists():
        raise ValueError("Use a new path or reuse the verified detail cache")
    manifest_path = benchmark/"manifest.csv"
    manifest_digest = file_hash(manifest_path)
    frozen = json.loads((benchmark/"training_config.json").read_text())
    if manifest_digest!=frozen["manifest_sha256"]:
        raise ValueError("The source manifest differs from the frozen benchmark")
    manifest = read_csv(manifest_path)
    groups = defaultdict(list)
    for i,row in enumerate(manifest):
        if not eligible(row) or int(row["cache_index"])!=i:
            raise ValueError(f"Unpaired or ineligible input {row['key']}")
        groups[(row["tiff"],row["archive"])].append((i,row))
    partial = store.with_suffix(".partial.npy")
    side = spec["network_side"]
    shape = (len(manifest),side,side)
    values = np.lib.format.open_memmap(partial,mode="w+",dtype=np.uint8,shape=shape)

    def parent(item):
        (source,archive),rows = item
        pixels = tifffile.memmap(source,mode="r")
        records,errors = [], []
        with ZipFile(archive) as roi:
            for i,row in rows:
                try:
                    walks,bounds = decode_walks(roi.read(row["member"]))
                    expected = tuple(int(row[k]) for k in ("roi_left","roi_top","roi_right","roi_bottom"))
                    if bounds!=expected:
                        raise ValueError("ROI geometry changed since the manifest was frozen")
                    crop = read_native(row,pixels)
                    view,coords = detail_image(crop,walks,(int(row["crop_y0"]),int(row["crop_x0"])),spec)
                    values[i] = view
                    records.append({**{k:row[k] for k in ("key","sample","split","roi_name","original_prediction")},
                                    "cache_index":i,**coords})
                except (OSError,ValueError,KeyError) as error:
                    errors.append({"key":row["key"],"reason":str(error)})
        return records,errors

    records,errors = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(current,failed) in enumerate(pool.map(parent,groups.items()),1):
            records.extend(current)
            errors.extend(failed)
            if i%50==0 or i==len(groups):
                print(f"Prepared {len(records):,} detail crops from {i}/{len(groups)} TIFFs",flush=True)
    del values
    write_rows(out/"detail_failures.csv",errors,["key","reason"])
    if errors or len(records)!=len(manifest):
        raise RuntimeError("The complete paired cohort is required. Inspect detail_failures.csv.")
    os.replace(partial,store)
    write_rows(out/"detail_manifest.csv",sorted(records,key=lambda item:item["cache_index"]))
    write_json(out/"detail_cache.json",{"detail_spec":spec,"original_manifest_sha256":manifest_digest,
               "detail_manifest_sha256":file_hash(out/"detail_manifest.csv"),"cache_sha256":file_hash(store),
               "shape":list(shape),"cache_path":str(store.resolve()),"parent_TIFFs":len(groups),
               "counts_by_split":dict(Counter(r["split"] for r in records)),
               "counts_by_focus_rule":dict(Counter(r["focus_rule"] for r in records)),
               "source_trace":"Coordinate paths from the archived candidate ROI, with expert metadata omitted"})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--window",type=int,default=384,choices=(384,1536))
    args = parser.parse_args()
    create(args.benchmark,args.output,args.cache,args.workers,DETAIL if args.window==384 else WIDE_DETAIL)
