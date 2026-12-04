"""Score existing NON_LINEAR candidate crops with an aligned automatic trace mask."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .infer import candidate_rows
from .inputs import write_rows
from .mask_train import open_model
from .train import tensor_for


def read_mask(path, side):
    with Image.open(path) as image:
        pixels = np.array(image)
    if pixels.shape!=(side,side) or not np.isin(pixels,(0,1,255)).all() or not pixels.any():
        raise ValueError("Expected a nonempty binary candidate mask on the checkpoint grid")
    return (pixels>0).astype(np.uint8)


@torch.inference_mode()
def infer(checkpoint, source, output, batch_size):
    net, metadata = open_model(checkpoint)
    labels = metadata["label_mapping"]
    spec = metadata["preprocessing"]
    side = spec["side"]
    pending, results = [], []

    def flush():
        if not pending:
            return
        info, crops, masks = zip(*pending)
        x = tensor_for(np.stack(crops),spec,mask=np.stack(masks))
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            scores = net(x).float().softmax(1).cpu().numpy()
        for row, probability in zip(info,scores):
            label = labels[int(probability.argmax())]
            row.update(predicted_label=label["category"],predicted_code=label["category_id"])
            row.update({f"score_{item['category_id']}":f"{value:.9g}" for item,value in zip(labels,probability)})
        pending.clear()

    for info,crop in candidate_rows(source,side,extra_fields=("mask_path",)):
        results.append(info)
        mask_path = info["mask_path"]
        if crop is None:
            continue
        try:
            if not mask_path:
                raise ValueError("Missing mask_path")
            mask = read_mask(source.parent/Path(mask_path),side)
        except (OSError,ValueError,Image.DecompressionBombError) as error:
            info.update(status="invalid_mask",reason=str(error))
            continue
        pending.append((info,crop,mask))
        if len(pending)==batch_size:
            flush()
    flush()
    fields = ["key","crop_path","mask_path","sample","image_stem","group2_no","roi_name",
              "original_prediction","status","reason","predicted_label","predicted_code"]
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
