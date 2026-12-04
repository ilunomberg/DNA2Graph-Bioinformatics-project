"""Score existing NON_LINEAR candidate crops with an aligned second detail view."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..squiggle_pilot.roi import decode_walks
from .detail_data import focus, window_image
from .detail_train import open_model, tensors_for_views
from .infer import native_candidate_rows
from .inputs import model_input, write_rows


@torch.inference_mode()
def infer(checkpoint, source, output, batch_size):
    model,metadata = open_model(checkpoint)
    labels = metadata["label_mapping"]
    spec = metadata["preprocessing"]
    wide_spec = spec.get("wide_input")
    queued,results = [],[]

    def flush():
        if not queued:
            return
        rows,whole,detail,wide = zip(*queued)
        inputs = tensors_for_views(np.stack(whole),np.stack(detail),spec,
                                   wide=np.stack(wide) if wide_spec is not None else None)
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            scores = model(inputs).float().softmax(1).cpu().numpy()
        for row,probability in zip(rows,scores):
            label = labels[int(probability.argmax())]
            row.update(predicted_label=label["category"],predicted_code=label["category_id"])
            row.update({f"score_{item['category_id']}":f"{value:.9g}" for item,value in zip(labels,probability)})
        queued.clear()

    input_fields = ("trace_path","crop_y0","crop_x0")
    for info,raw in native_candidate_rows(source,extra_fields=input_fields):
        results.append(info)
        if raw is None:
            continue
        try:
            whole,_ = model_input(raw,spec["side"])
        except ValueError as error:
            info.update(status="invalid_crop",reason=str(error))
            continue
        try:
            if any(not info[key] for key in input_fields):
                raise ValueError("Provide the original candidate trace and the full-TIFF crop origin")
            origin = int(info["crop_y0"]),int(info["crop_x0"])
            walks,_ = decode_walks((source.parent/Path(info["trace_path"])).read_bytes())
            selected = focus(walks,origin,raw.shape,spec["detail_input"]["bend_half_span_nodes"])
            detail,coords = window_image(raw,origin,selected,spec["detail_input"])
            wide = None
            if wide_spec is not None:
                wide,wide_coords = window_image(raw,origin,selected,wide_spec)
                coords.update({f"wide_{key}":wide_coords[key] for key in ("detail_y0","detail_x0","detail_y1","detail_x1")})
        except (OSError,ValueError) as error:
            info.update(status="invalid_trace",reason=str(error))
            continue
        info.update(coords)
        queued.append((info,whole,detail,wide))
        if len(queued)==batch_size:
            flush()
    flush()
    fields = ["key","crop_path","sample","image_stem","group2_no","roi_name","original_prediction",
              *input_fields,"status","reason","focus_rule","junctions","focus_y","focus_x",
              "detail_y0","detail_x0","detail_y1","detail_x1","detail_scale_x","detail_scale_y",
              "predicted_label","predicted_code"]
    if wide_spec is not None:
        fields.extend(f"wide_{key}" for key in ("detail_y0","detail_x0","detail_y1","detail_x1"))
    fields.extend(f"score_{item['category_id']}" for item in labels)
    write_rows(output,results,fields)
    print(f"Scored {sum(row['status']=='scored' for row in results)} of {len(results)} candidate records")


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
