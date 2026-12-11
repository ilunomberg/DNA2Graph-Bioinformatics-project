"""Refit the original EfficientNet branches within each whole-sample training split."""

import argparse
from copy import copy
import os
from pathlib import Path

import torch

from . import binary_cnn, binary_refine_gpu
from .binary_data import Cohort, leave_sample_out, write_scores
from .inputs import write_json
from .v2_benchmark_cnn import training_normalization


TUNES = {"mask": (0, 2), "multiscale": (0,)}


def fit_family(data, out, cohort, family):
    recipe = binary_refine_gpu.RECIPES[family]
    kind = binary_cnn.input_kind(recipe["arm"])
    inputs = binary_cnn.ImageInputs(data, cohort, {kind}, recipe["full"])
    base = binary_refine_gpu.baseline_name(family)
    spec = (binary_refine_gpu.ARCH, recipe["arm"], "sqrt")
    for sample, partitions in leave_sample_out(cohort):
        split = copy(cohort)
        split.indices = dict(zip(("train", "validation", "test"), partitions, strict=True))
        context = out / sample
        context.mkdir(exist_ok=True)
        if family == "multiscale":
            inputs.mean, inputs.std = training_normalization(inputs, split.indices["train"])
            write_json(context / "grayscale_normalization.json", {"mean": inputs.mean, "std": inputs.std})
        path = context / base / "model.pt"
        print(f"{sample} | {family} | {len(partitions[0]):,} training candidates", flush=True)
        binary_cnn.fit(spec, split, inputs, context)
        if not (context / base / "test.npz").exists():
            binary_cnn.score(spec, split, inputs, context)
        if family == "multiscale":
            model, _ = binary_refine_gpu.load_model(path, cohort, family)
            source = binary_refine_gpu.checkpoint_sha(path)
            for name in split.indices:
                if not (context / f"{family}_{name}_embeddings.npz").exists():
                    binary_refine_gpu.embed(model, inputs, kind, split, context, family, name, recipe["batch"], source)
            del model
        for i in TUNES[family]:
            balance, focal, lr = recipe["finetunes"][i]
            binary_refine_gpu.fit_tune(context, inputs, split, path, family, balance, focal, lr,
                                       i + (10 if recipe["full"] else 0))
            name = binary_refine_gpu.tune_name(family, balance, focal)
            if not (context / name / "test.npz").exists():
                model, _ = binary_refine_gpu.load_model(context / name / "model.pt", cohort, family, path)
                if focal:
                    binary_refine_gpu.score_rotations(model, inputs, kind, split, context, name, "test", recipe["batch"])
                else:
                    scores = binary_cnn.predict(model, inputs, split.indices["test"], kind, recipe["batch"])
                    write_scores(context, name, "test", split, scores)
                del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/dna2graph-matched-holdouts"))
    parser.add_argument("--family", choices=tuple(binary_refine_gpu.RECIPES))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The original EfficientNet training recipes use CUDA")
    os.environ.setdefault("TORCH_HOME", str((args.data / "classification-torch-cache").resolve()))
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    cohort = Cohort(args.data / "classification-pilot-staging")
    for family in ((args.family,) if args.family else tuple(binary_refine_gpu.RECIPES)):
        fit_family(args.data, args.out, cohort, family)


if __name__ == "__main__":
    main()
