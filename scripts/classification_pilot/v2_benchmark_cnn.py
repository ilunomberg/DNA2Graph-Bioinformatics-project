"""Fit an image branch with one complete sample held out, and time the frozen CNNs."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .binary_cnn import ImageInputs, build, predict
from .binary_data import Cohort, SEED, fit_sample, leave_sample_out
from .binary_refine_gpu import load_model
from .inputs import write_json
from .train import DEVICE, batches, freeze_early_features, seed_training


ARCH, KIND, BATCH, EPOCHS = "resnet18", "whole", 64, 6


def training_normalization(images, train):
    size = 0
    totals = torch.zeros(2, device=DEVICE, dtype=torch.float64)
    for ix in batches(train, 192):
        sample = images.whole[ix, :, ::4, ::4].float() / 255
        size += sample.numel()
        totals += torch.stack((sample.sum(dtype=torch.float64), sample.square().sum(dtype=torch.float64)))
    mean, second = (totals / size).tolist()
    return mean, max(second - mean**2, 1e-12)**.5


def fit_sample_holdouts(data, cohort, out):
    images = ImageInputs(data, cohort, {KIND})
    for sample, (train, validation, held) in leave_sample_out(cohort):
        dest = out / f"held_{sample}_resnet.npz"
        if dest.exists() and dest.with_suffix(".json").exists():
            print(f"Skip completed holdout {sample}", flush=True)
            continue
        image_mean, image_std = training_normalization(images, train)
        images.mean, images.std = image_mean, image_std
        rng = seed_training(SEED)
        model = build(ARCH, KIND, pretrained=True)
        freeze_early_features(model, ARCH)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0003, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00003)
        scaler = torch.amp.GradScaler("cuda")
        losses = []
        started = time.perf_counter()
        for i in range(EPOCHS):
            model.train()
            freeze_early_features(model, ARCH)
            sampled, weights = fit_sample(cohort.codes[train], "sqrt", rng)
            device_weights = torch.as_tensor(weights, dtype=torch.float32, device=DEVICE)
            total = torch.zeros((), device=DEVICE)
            for loc in batches(sampled, BATCH):
                idx = train[loc]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images.batch(idx, KIND, rng)).flatten()
                    loss = F.binary_cross_entropy_with_logits(logits, images.y[idx], weight=device_weights[loc])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.detach() * len(loc)
            schedule.step()
            losses.append(float(total) / len(sampled))
            print(f"{sample} held out | epoch {i+1}/{EPOCHS} | loss {losses[-1]:.4f}", flush=True)
        validation_scores = predict(model, images, validation, KIND, BATCH)
        held_scores = predict(model, images, held, KIND, BATCH)
        np.savez(dest, validation=validation_scores, test=held_scores, validation_idx=validation, test_idx=held,
                 manifest_sha256=cohort.digest)
        torch.save({"state_dict": model.state_dict(), "held_sample": str(sample), "mean": image_mean,
                    "std": image_std, "manifest_sha256": cohort.digest}, dest.with_suffix(".pt"))
        write_json(dest.with_suffix(".json"), {"sample": sample, "epochs": EPOCHS, "seed": SEED, "balance": "sqrt",
                   "train": len(train), "validation": len(validation), "test": len(held), "training_seconds": time.perf_counter()-started,
                   "mean": image_mean, "std": image_std, "loss": losses})
        del model, optimizer, schedule, scaler
    del images
    torch.cuda.empty_cache()


def time_frozen(data, cohort, out):
    reference = data / "classification-binary-staging"
    refinement = data / "classification-binary-refinement"
    results = []
    for family, kind, full, batch, path in (
            ("multiscale", "multiscale", True, 24, reference / "efficientnet_b0__multiscale_full__sqrt" / "model.pt"),
            ("mask", "mask_rgb", False, 64, refinement / "mask_ft_inverse" / "model.pt")):
        images = ImageInputs(data, cohort, {kind}, full)
        model, _ = load_model(path, cohort, family)
        index = cohort.indices["test"]
        predict(model, images, index[:batch*2], kind, batch)
        durations = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            predict(model, images, index, kind, batch)
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
        results.append({"input": family, "candidates": len(index), "batch": batch,
                        "gpu": torch.cuda.get_device_name(), "median_seconds": float(np.median(durations))})
        del images, model
        torch.cuda.empty_cache()
    write_json(out / "cnn_timing.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "timing"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The image-branch comparison requires CUDA")
    torch.set_num_threads(4)
    os.environ.setdefault("TORCH_HOME", str((args.data / "classification-torch-cache").resolve()))
    args.out.mkdir(parents=True, exist_ok=True)
    cohort = Cohort(args.data / "classification-pilot-staging")
    (fit_sample_holdouts if args.stage == "fit" else time_frozen)(args.data, cohort, args.out)


if __name__ == "__main__":
    main()
