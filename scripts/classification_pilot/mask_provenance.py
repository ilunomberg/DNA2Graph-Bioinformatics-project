"""Compare archived trace geometry with independently exported DNA2Graph graphs."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.spatial import cKDTree

from ..squiggle_pilot.dataset import decode_walks
from .inputs import eligible, read_csv, write_json, write_rows
from .mask_data import file_hash, trace_pixels


def points(walks):
    return np.unique(np.concatenate(walks).astype(np.int32),axis=0)


def compare(field, path, tolerance=5):
    with h5py.File(path,"r") as graph:
        automatic = {name:points([component["coords"][:]]) for name,component in graph.items()
                     if component.attrs["group"]==2 and name.startswith("NON_LINEAR_")}
    available = {name:(trace,trace.min(0),trace.max(0)) for name,trace in automatic.items()}
    exact = {trace.tobytes():name for name,trace in automatic.items()}
    records, unmatched = [], []
    with ZipFile(field[0]["archive"]) as archive:
        for row in field:
            data,_ = decode_walks(archive.read(row["member"]))
            archived = points(data)
            identity = {k:row[k] for k in ("key","sample","image_stem","expert_label","roi_name")}
            name = exact.get(archived.tobytes())
            if name in available:
                available.pop(name)
                records.append({**identity,"regenerated_id":name,"archive_coverage":1.,"automatic_coverage":1.,"match":"exact"})
            else:
                unmatched.append((identity,archived))
    for row,archived in unmatched:
        low,high = archived.min(0),archived.max(0)
        reference = cKDTree(archived)
        options = []
        for name,(trace,start,end) in available.items():
            if np.any(end<low-tolerance) or np.any(start>high+tolerance):
                continue
            a = float((cKDTree(trace).query(archived)[0]<=tolerance).mean())
            b = float((reference.query(trace)[0]<=tolerance).mean())
            options.append((min(a,b),name,a,b))
        _,name,a,b = max(options,default=(0.,"",0.,0.))
        matched = min(a,b)>=.95
        if matched:
            available.pop(name)
        records.append({**row,"regenerated_id":name,"archive_coverage":a,"automatic_coverage":b,
                        "match":"close" if matched else "unverified"})
    return records


def rasterize_matches(path, field, geometry, compared, side):
    rows = {r["key"]:r for r in field}
    pairs, errors = [], []
    with h5py.File(path,"r") as graph:
        for r in compared:
            if r["match"]=="unverified":
                continue
            row = rows[r["key"]]
            component = graph[r["regenerated_id"]]
            walks = np.split(component["coords"][:].astype(np.int32),component["offsets"][1:-1])
            y,x,h,w = (int(row[k]) for k in ("crop_y0","crop_x0","native_height","native_width"))
            try:
                mask = trace_pixels(walks,(y,x),(h,w),geometry[r["key"]],side)
            except ValueError as error:
                errors.append({"key":r["key"],"reason":str(error)})
                continue
            pairs.append((int(row["cache_index"]),np.packbits(mask,axis=-1)))
    return pairs,errors


def run(benchmark, graphs, out, replay_cache):
    rows = read_csv(benchmark/"manifest.csv")
    records, fields = [], []
    pairs, errors = [], []
    if replay_cache:
        geometry = {r["key"]:r for r in read_csv(benchmark/"transforms.csv")}
        side = 512
    for graph in graphs:
        stem = graph.name.removesuffix("_graph.h5")
        field = [r for r in rows if r["image_stem"]==stem]
        if not field or any(not eligible(r) or r["split"]=="test" for r in field):
            raise ValueError(f"{stem} must be a development field in the original NON_LINEAR cohort")
        compared = compare(field,graph)
        records.extend(compared)
        if replay_cache:
            successful, broken = rasterize_matches(graph,field,geometry,compared,side)
            pairs.extend(successful)
            errors.extend(broken)
        fields.append({"field":stem,"sample":field[0]["sample"],"split":field[0]["split"],
                       "graph_sha256":file_hash(graph),"candidates":len(compared),
                       "matches":dict(Counter(r["match"] for r in compared))})
    write_rows(out/"automatic_trace_matches.csv",records)
    stats = {"automatic_pipeline_revision":"8ca1d12986d6eff4393b010a9d9f3917df8699b1",
             "close_match":"At least 95% of point coordinates in each direction within 5 native pixels",
             "test_use":"Development-only check of the geometry from the expert archive",
             "fields":fields,"aggregate":dict(Counter(r["match"] for r in records))}
    write_json(out/"mask_provenance.json",stats)
    if replay_cache:
        indices = np.asarray([i for i,_ in pairs],dtype=np.int64)
        masks = np.stack([mask for _,mask in pairs])
        np.savez_compressed(replay_cache,indices=indices,packed=masks,
                            manifest_sha256=file_hash(benchmark/"manifest.csv"))
        write_rows(out/"automatic_mask_render_failures.csv",errors,["key","reason"])
    print(stats)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--graphs",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--replay-cache",type=Path)
    args = parser.parse_args()
    run(args.benchmark,args.graphs,args.output,args.replay_cache)
