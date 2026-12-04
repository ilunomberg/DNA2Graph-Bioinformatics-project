"""Score existing NON_LINEAR candidate crops with a fitted graph study model."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .graph_features import candidate_features
from .graph_study import SCORE_COLUMNS, TARGETS
from .inputs import native_candidate_rows, write_rows


def infer(checkpoint, candidates, output):
    artifact = joblib.load(checkpoint)
    extra = ("crop_y0", "crop_x0", "trace_path")
    fields = ("key", "crop_path", "sample", "image_stem", "group2_no", "roi_name", *extra,
              "original_prediction", "status", "reason", "predicted_code", "predicted_label",
              *SCORE_COLUMNS, *(f"flag_{round(target * 100)}" for target in TARGETS))
    records, positions, features = [], [], []
    for info, raw in native_candidate_rows(candidates, extra_fields=extra):
        records.append(info)
        if raw is None:
            continue
        try:
            if not info["trace_path"]:
                raise ValueError("Missing candidate trace_path")
            origin = (int(info["crop_y0"]), int(info["crop_x0"]))
            trace = (candidates.parent / Path(info["trace_path"])).read_bytes()
            measured = candidate_features(trace, raw, origin)
        except (OSError, TypeError, ValueError) as error:
            info.update(status="invalid_trace_or_crop", reason=str(error))
            continue
        positions.append(info)
        features.append([measured[name] for name in artifact["features"]])
    if positions:
        scores = artifact["model"].predict_proba(np.array(features, dtype=np.float32))
        for info, probability in zip(positions, scores):
            winner = artifact["labels"][int(probability.argmax())]
            info.update(predicted_code=winner["category_id"], predicted_label=winner["category"])
            info.update(zip(SCORE_COLUMNS, map(float, probability)))
            for target in TARGETS:
                cutoff = artifact["cutoffs"][str(target)]
                info[f"flag_{round(target * 100)}"] = bool(probability[0] > cutoff)
    write_rows(output, records, fields)
    print(f"Scored {len(positions)} of {len(records)} candidate records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() == args.candidates.resolve():
        parser.error("--output must be a new predictions file")
    with threadpool_limits(limits=2):
        infer(args.checkpoint, args.candidates, args.output)
