"""Classify already extracted, native grayscale DNA2Graph candidate crops."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .inputs import crop_from_file, model_input, native_candidate_rows, write_rows
from .train import open_checkpoint, tensor_for


def candidate_rows(manifest, side, *, extra_fields=()):
    for info,image in native_candidate_rows(manifest,extra_fields=extra_fields):
        if image is None:
            yield info,None
            continue
        try:
            transformed,_ = model_input(image,side)
        except ValueError as error:
            yield {**info,"status":"invalid_crop","reason":str(error)},None
            continue
        yield info,transformed


@torch.inference_mode()
def write_predictions(net, checkpoint, candidates, output, batch_size):
    labels = checkpoint["label_mapping"]
    spec = checkpoint["preprocessing"]
    result, queued_rows, queued_images = [], [], []

    def process_batch():
        if not queued_images:
            return
        x = tensor_for(np.stack(queued_images), spec)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            scores = net(x).float().softmax(1).cpu().numpy()
        for info, scores_for_crop in zip(queued_rows, scores):
            winner = labels[int(scores_for_crop.argmax())]
            info.update(predicted_code=winner["category_id"], predicted_label=winner["category"],
                        confidence=f"{scores_for_crop.max():.9g}")
            info.update({f"score_{label['category_id']}":f"{score:.9g}" for label, score in zip(labels, scores_for_crop)})
        queued_rows.clear()
        queued_images.clear()

    for row, image in candidate_rows(candidates, spec["side"]):
        result.append(row)
        if image is not None:
            queued_rows.append(row)
            queued_images.append(image)
            if len(queued_images) == batch_size:
                process_batch()
    process_batch()
    fields = ["key", "crop_path", "sample", "image_stem", "group2_no", "roi_name", "original_prediction",
              "status", "reason", "predicted_code", "predicted_label", "confidence"]
    fields.extend(f"score_{label['category_id']}" for label in labels)
    write_rows(output, result, fields)
    print(f"Scored {sum(row['status']=='scored' for row in result)} of {len(result)} candidate records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists() or args.output.resolve() == args.candidates.resolve():
        parser.error("--output must be a new predictions file")
    if not torch.cuda.is_available():
        raise RuntimeError("The published inference entry point requires CUDA")
    torch.set_num_threads(2)
    net, checkpoint = open_checkpoint(args.checkpoint)
    write_predictions(net, checkpoint, args.candidates, args.output, args.batch_size)


if __name__ == "__main__":
    main()
