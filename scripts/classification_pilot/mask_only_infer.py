"""Classify already identified NON_LINEAR candidates from trace masks alone."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..squiggle_pilot.roi import decode_walks
from .inputs import ELIGIBLE_ORIGINAL_CLASS, letterbox_geometry, original_prediction, read_csv, write_rows
from .mask_data import trace_pixels
from .mask_infer import read_mask
from .mask_only_train import mask_tensor, open_model


IDENTITY = ("key","sample","image_stem","group2_no","roi_name","mask_path","trace_path")


def load_candidate_mask(record, location, side):
    mask = record.get("mask_path") or ""
    trace = record.get("trace_path") or ""
    if bool(mask)==bool(trace):
        raise ValueError("Provide either an aligned binary mask_path or an automatic trace_path")
    if mask:
        return read_mask(location/Path(mask),side)
    dimensions = tuple(int(record.get(k) or "") for k in ("native_height","native_width"))
    origin = tuple(int(record.get(k) or "") for k in ("crop_y0","crop_x0"))
    geometry = letterbox_geometry(dimensions,side)
    walks,_ = decode_walks((location/Path(trace)).read_bytes())
    return trace_pixels(walks,origin,dimensions,geometry,side)


@torch.inference_mode()
def infer(checkpoint, source, output, batch_size):
    model,metadata = open_model(checkpoint)
    labels = metadata["label_mapping"]
    side = metadata["preprocessing"]["side"]
    results,queued = [],[]

    def flush():
        if not queued:
            return
        rows,masks = zip(*queued)
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            scores = model(mask_tensor(np.stack(masks))).float().softmax(1).cpu().numpy()
        for row,probability in zip(rows,scores):
            label = labels[int(probability.argmax())]
            row.update(status="scored",predicted_label=label["category"],predicted_code=label["category_id"])
            row.update({f"score_{item['category_id']}":f"{value:.9g}" for item,value in zip(labels,probability)})
        queued.clear()

    for record in read_csv(source):
        row = {name:record.get(name,"") for name in IDENTITY}
        results.append(row)
        try:
            row["original_prediction"] = original_prediction(record)
        except ValueError as error:
            row.update(status="invalid_original_metadata",reason=str(error))
            continue
        if row["original_prediction"]!=ELIGIBLE_ORIGINAL_CLASS:
            row.update(status="ineligible",reason="Original prediction is outside NON_LINEAR")
            continue
        try:
            mask = load_candidate_mask(record,source.parent,side)
        except (OSError,ValueError,Image.DecompressionBombError) as error:
            row.update(status="invalid_mask",reason=str(error))
            continue
        queued.append((row,mask))
        if len(queued)==batch_size:
            flush()
    flush()
    fields = [*IDENTITY,"original_prediction","status","reason","predicted_label","predicted_code"]
    fields.extend(f"score_{item['category_id']}" for item in labels)
    write_rows(output,results,fields)
    print(f"Scored {sum(row['status']=='scored' for row in results)} of {len(results)} candidate masks")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--candidates",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=16)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size<1:
        parser.error("Provide a new output file and a positive batch size")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(2)
    infer(args.checkpoint,args.candidates,args.output,args.batch_size)
