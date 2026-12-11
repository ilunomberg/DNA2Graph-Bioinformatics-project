"""Run the selected graph gate before ResNet scoring and verify the benchmark decisions."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .binary_cnn import ImageInputs, build, predict
from .binary_data import AMBIGUOUS, NOT_REAL, Cohort, leave_sample_out
from .inputs import write_rows


MODEL = "v2_refit__cnn20__route010"


def rank(reference, scores):
    ordered = np.sort(reference)
    return (np.searchsorted(ordered, scores, side="left") + np.searchsorted(ordered, scores, side="right")) / (2 * len(ordered))


def timed(network, inputs, idx, repeats):
    if not len(idx):
        return np.empty(0), 0.
    predict(network, inputs, idx[:64], "whole", 64)
    durations = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        scores = predict(network, inputs, idx, "whole", 64)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - started)
    return scores, float(np.median(durations))


def compare(data, previous, work, deliver, cohort):
    locked = json.loads((work / "locked_exploration.json").read_text(encoding="utf-8"))
    if locked["manifest_sha256"] != cohort.digest:
        raise ValueError("Manifest changed before routed inference")
    plan = locked["plans"][MODEL]
    inputs = ImageInputs(data, cohort, {"whole"})
    results = []
    for context, (_, validation, test) in leave_sample_out(cohort):
        reference = previous / f"held_{context}_resnet"
        # The earlier fit saved the sample name as a NumPy string scalar.
        with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.StrDType]):
            bundle = torch.load(reference.with_suffix(".pt"), map_location="cpu", weights_only=True)
        if (bundle["manifest_sha256"], bundle["held_sample"]) != (cohort.digest, context):
            raise ValueError("Wrong held-sample CNN checkpoint")
        model = build("resnet18", "whole", pretrained=False)
        model.load_state_dict(bundle["state_dict"])
        inputs.mean, inputs.std = bundle["mean"], bundle["std"]
        with np.load(previous / context / f"{plan['graph_model']}.npz", allow_pickle=False) as g, np.load(
                reference.with_suffix(".npz"), allow_pickle=False) as vision:
            for artifact in (g, vision):
                if (artifact["manifest_sha256"].item() != cohort.digest or not np.array_equal(artifact["test_idx"], test)
                        or not np.array_equal(artifact["validation_idx"], validation)):
                    raise ValueError("Graph and CNN candidates are not aligned")
            graph_rank = rank(g["validation"], g["test"])
            selected = graph_rank >= 1 - plan["budget"]
            cal, stored = vision["validation"], vision["test"]
        observed, route_seconds = timed(model, inputs, test[selected], 5)
        _, full_seconds = timed(model, inputs, test, 3)
        weight = plan["cnn_weight"]
        boundary = locked["contexts"][context]["cutoffs"][MODEL]["100"]
        gpart = (1 - weight)*graph_rank[selected]
        expected = gpart + weight*rank(cal, stored[selected]) > boundary
        actual = gpart + weight*rank(cal, observed) > boundary
        labels = cohort.codes[test[selected]]
        ambiguous = np.isin(labels, AMBIGUOUS)
        results.append({"model": MODEL, "sample": context, "test_candidates": len(test), "cnn_calls": int(selected.sum()),
                        "gpu": torch.cuda.get_device_name(), "batch_size": 64, "full_seconds": full_seconds,
                        "routed_seconds": route_seconds, "flag_agreement": int(np.count_nonzero(actual == expected)),
                        "max_routed_probability_change": float(np.max(np.abs(observed - stored[selected]), initial=0.)),
                        "not_real_flagged": int(np.sum(actual & (labels == NOT_REAL))),
                        "confirmed_real_flagged": int(np.sum(actual & (labels != NOT_REAL) & ~ambiguous)),
                        "ambiguous_flagged": int(np.sum(actual & ambiguous))})
        print(f"Replayed {context} using {selected.sum():,} of {len(test):,} CNN calls", flush=True)
    write_rows(deliver / "actual_cnn_replay.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/dna2graph-v2-comparison"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-v2-exploration"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The checkpoint replay uses the original CUDA setup")
    torch.set_num_threads(4)
    cohort = Cohort(args.data / "classification-pilot-staging")
    compare(args.data, args.previous, args.work, args.deliver, cohort)


if __name__ == "__main__":
    main()
