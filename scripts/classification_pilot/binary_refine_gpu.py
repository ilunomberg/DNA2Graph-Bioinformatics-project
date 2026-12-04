"""Fine-tune the two EfficientNet-B0 members and cache rotation-aware readouts."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .binary_cnn import ImageInputs, build
from .binary_data import Cohort, SEED, fit_sample, write_scores
from .inputs import write_json
from .train import DEVICE, batches, freeze_early_features, seed_training


ARCH = "efficientnet_b0"
RECIPES = {
    "mask": {"arm": "mask_rgb", "batch": 64, "full": False,
             "finetunes": (("inverse", False, 8e-5), ("subtype", False, 7e-5), ("sqrt", True, 6e-5))},
    "multiscale": {"arm": "multiscale_full", "batch": 24, "full": True,
                   "finetunes": (("subtype", False, 3e-5), ("sqrt", True, 3e-5))},
}
EPOCHS = 2


def baseline_name(family):
    return f"{ARCH}__{RECIPES[family]['arm']}__sqrt"


def tune_name(family, balance, focal):
    return f"{family}_ft_{'focal' if focal else balance}"


def checkpoint_sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rotate(image, turns):
    return torch.rot90(image, turns, (2, 3)).contiguous(memory_format=torch.channels_last) if turns else image


def rotate_inputs(image, turns):
    return tuple(rotate(view, turns) for view in image) if isinstance(image, tuple) else rotate(image, turns)


def emb_and_logits(model, inputs, kind):
    if kind == "mask_rgb":
        embedding = model.avgpool(model.features(inputs)).flatten(1)
        return embedding, model.classifier(embedding).flatten()
    whole, close, wide = inputs
    context = model.image.avgpool(model.image.features(whole)).flatten(1)
    detail, context_detail = model.detail(model.image.features[:6](torch.cat((close, wide)))).chunk(2)
    raw = torch.cat((context, detail, context_detail), dim=1)
    fused = context + model.fuse(detail) + model.wide_fuse(context_detail)
    return raw, model.image.classifier(fused).flatten()


def load_model(path, cohort, family, source=None):
    recipe = RECIPES[family]
    kind = "multiscale" if recipe["full"] else recipe["arm"]
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    expected_geometry = (512, 256) if recipe["full"] else (256, 192)
    if (bundle["manifest_sha256"], bundle["whole_side"], bundle["detail_side"]) != (cohort.digest, *expected_geometry):
        raise ValueError(f"Checkpoint uses different cohort or dimensions in {path}")
    if source is not None and bundle["source_sha256"] != checkpoint_sha(source):
        raise ValueError(f"Parent checkpoint changed for {path}")
    model = build(ARCH, kind, pretrained=False)
    model.load_state_dict(bundle["state_dict"])
    return model, kind


@torch.inference_mode()
def infer(model, inputs, kind, indices, batch_size, views, features=False):
    model.eval()
    representations, logits = [], []
    for batch in batches(indices, batch_size):
        original = inputs.batch(batch, kind)
        feature_views, score_views = [], []
        for turns in views:
            transformed = rotate_inputs(original, turns)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                if features:
                    embedding, logit = emb_and_logits(model, transformed, kind)
                    feature_views.append(embedding)
                else:
                    logit = model(transformed).flatten()
            score_views.append(logit.double().sigmoid())
        logits.append(torch.stack(score_views, dim=1).cpu().numpy())
        if features:
            representations.append(torch.stack(feature_views, dim=1).half().cpu().numpy())
    return (np.concatenate(representations) if features else None), np.concatenate(logits)


def score_rotations(model, inputs, kind, cohort, out, name, split, batch_size):
    _, probabilities = infer(model, inputs, kind, cohort.indices[split], batch_size, (0, 1, 2, 3))
    write_scores(out, name, split, cohort, probabilities[:, 0])
    write_scores(out, name + "_rot", split, cohort, probabilities.mean(axis=1))


def embed(model, inputs, kind, cohort, out, family, split, batch_size, source_hash):
    indices = cohort.indices[split]
    views = (0, 1) if split == "train" else (0, 1, 2, 3)
    values, scores = infer(model, inputs, kind, indices, batch_size, views, features=True)
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid {family} embeddings")
    path = out / f"{family}_{split}_embeddings.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, embeddings=values, keys=[cohort.rows[i]["key"] for i in indices],
             manifest_sha256=cohort.digest, source_sha256=source_hash, rotations=views)
    tmp.replace(path)
    if split != "train":
        write_scores(out, family + "_original_rot", split, cohort, scores.mean(axis=1))
    print(f"Cached {family} {split} embeddings {values.shape}", flush=True)


def fit_tune(out, inputs, cohort, baseline, family, balance, focal, lr, job_id):
    name = tune_name(family, balance, focal)
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    if all((directory / file).is_file() for file in ("model.pt", "fit.json", "validation.npz")) and (
            out / (name + "_rot") / "validation.npz").is_file():
        print(f"Skip completed {name}", flush=True)
        return
    start = time.perf_counter()
    rng = seed_training(SEED + 100 + job_id)
    model, kind = load_model(baseline, cohort, family)
    backbone = model.image if kind == "multiscale" else model
    freeze_early_features(backbone, ARCH)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    train = cohort.indices["train"]
    batch_size = RECIPES[family]["batch"]
    history = []
    for epoch in range(EPOCHS):
        started = time.perf_counter()
        model.train()
        freeze_early_features(backbone, ARCH)
        sampled, weights = fit_sample(cohort.codes[train], balance, rng)
        weights = torch.as_tensor(weights, device=DEVICE, dtype=torch.float32)
        loss_sum = torch.zeros((), device=DEVICE)
        for local in batches(sampled, batch_size):
            index = train[local]
            local_t = torch.as_tensor(local, device=DEVICE)
            target = inputs.y[index]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(inputs.batch(index, kind, rng)).flatten().float()
                candidate_losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                if focal:
                    hard = (-torch.expm1(-candidate_losses)).clamp(0, 1).pow(1.5)
                    candidate_losses = candidate_losses * (.15 + hard)
                loss = (candidate_losses * weights[local_t]).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(local)
        for group in optimizer.param_groups:
            group["lr"] = lr * .4
        record = {"epoch": epoch + 1, "loss": float(loss_sum) / len(sampled),
                  "seconds": time.perf_counter() - started}
        if not np.isfinite(record["loss"]):
            raise ValueError(f"Non-finite training loss for {name}")
        history.append(record)
        print(f"{name} | epoch {epoch + 1}/{EPOCHS} | loss {record['loss']:.4f} | {record['seconds']:.1f}s", flush=True)
    path = directory / "model.pt"
    tmp = path.with_suffix(".tmp.pt")
    torch.save({"state_dict": model.state_dict(), "manifest_sha256": cohort.digest,
                "source_sha256": checkpoint_sha(baseline), "whole_side": inputs.whole_side,
                "detail_side": inputs.detail_side}, tmp)
    tmp.replace(path)
    score_rotations(model, inputs, kind, cohort, out, name, "validation", batch_size)
    write_json(directory / "fit.json", {"family": family, "balance": balance, "focal": focal, "learning_rate": lr,
                                        "seed": SEED + 100 + job_id, "history": history, "arch": ARCH,
                                        "seconds": time.perf_counter() - start})


def execute(stage, data, cohort, previous, out, family):
    recipe = RECIPES[family]
    baseline = previous / baseline_name(family) / "model.pt"
    kind = "multiscale" if recipe["full"] else recipe["arm"]
    inputs = ImageInputs(data, cohort, {kind}, recipe["full"])
    batch_size = recipe["batch"]
    splits = ("train", "validation") if stage == "fit" else ("test",)
    need_embeddings = [split for split in splits if not (out / f"{family}_{split}_embeddings.npz").is_file() or
                       (split != "train" and not (out / (family + "_original_rot") / f"{split}.npz").is_file())]
    if need_embeddings:
        model, kind = load_model(baseline, cohort, family)
        for split in need_embeddings:
            embed(model, inputs, kind, cohort, out, family, split, batch_size, checkpoint_sha(baseline))
        del model
    for job_id, (balance, focal, lr) in enumerate(recipe["finetunes"], 10 if recipe["full"] else 0):
        if stage == "fit":
            fit_tune(out, inputs, cohort, baseline, family, balance, focal, lr, job_id)
            continue
        name = tune_name(family, balance, focal)
        if not all((out / item / "test.npz").is_file() for item in (name, name + "_rot")):
            model, kind = load_model(out / name / "model.pt", cohort, family, baseline)
            score_rotations(model, inputs, kind, cohort, out, name, "test", batch_size)
            del model
            print(f"Scored {name} on the historical TIFFs", flush=True)
    del inputs
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/classification-binary-staging"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=tuple(RECIPES))
    args = parser.parse_args()
    if args.stage == "test" and not (args.out / "locked_refinement.json").is_file():
        parser.error("Lock all comparison cutoffs before scoring historical TIFFs")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the EfficientNet-B0 refinements")
    torch.set_num_threads(4)
    cohort = Cohort(args.data / "classification-pilot-staging")
    args.out.mkdir(parents=True, exist_ok=True)
    for family in ((args.family,) if args.family else RECIPES):
        execute(args.stage, args.data, cohort, args.previous, args.out, family)


if __name__ == "__main__":
    main()
