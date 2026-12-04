"""Train binary image, trace-mask and multiscale CNNs on the frozen cohort."""

import argparse
from collections import Counter
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .binary_data import CNN, Cohort, SEED, fit_sample, model_id, write_scores
from .detail_data import DETAIL, WIDE_DETAIL
from .detail_train import DetailBenchmark, DetailEfficientNet
from .inputs import write_json
from .mask_train import verified_mask_cache
from .train import Benchmark, DEVICE, batches, freeze_early_features, make_model, seed_training


EPOCHS = 6
WHOLE_SIDE, DETAIL_SIDE = 256, 192
FULL_MULTISCALE = "multiscale_full"


def input_kind(arm):
    return "multiscale" if arm == FULL_MULTISCALE else arm


def batch_size_for(architecture, arm):
    if arm == FULL_MULTISCALE:
        return 24
    return 96 if architecture == "compact_cnn" else 64


class ImageInputs:
    def __init__(self, data, cohort, input_kinds, full_size=False):
        self.whole_side, self.detail_side = (512, 256) if full_size else (WHOLE_SIDE, DETAIL_SIDE)
        cache = data / "classification-crop-cache"
        study = Benchmark(cohort.pilot, cache / "crops_512.npy")
        if cohort.digest != study.manifest_digest:
            raise ValueError("CNN crop cohort mismatch")
        mask_only = {"mask", "mask_rgb"}
        self.whole = self.resize(study.cache, self.whole_side) if input_kinds - mask_only else None
        self.mask = self.details = None
        if input_kinds & (mask_only | {"whole_mask"}):
            masks, _ = verified_mask_cache(study, data / "classification-mask-staging", cache / "masks_512_packed.npy")
            self.mask = self.resize(masks, self.whole_side, mask=True)
        if "multiscale" in input_kinds:
            tight, _, _ = DetailBenchmark.load_detail_cache(study, data / "classification-detail-staging",
                                                             cache / "details_256.npy", DETAIL)
            wide, _, _ = DetailBenchmark.load_detail_cache(study, data / "classification-multiscale-staging",
                                                            cache / "details_wide_256.npy", WIDE_DETAIL)
            self.details = (self.resize(tight, self.detail_side), self.resize(wide, self.detail_side))
        self.mean = study.spec["grayscale_mean"]
        self.std = study.spec["grayscale_std"]
        self.y = torch.as_tensor(cohort.y, device=DEVICE, dtype=torch.float32)

    @staticmethod
    def resize(source, size, mask=False):
        target = torch.empty((len(source), 1, size, size), dtype=torch.uint8, device=DEVICE)
        for start in range(0, len(source), 128):
            raw = source[start:start + 128]
            raw = np.unpackbits(raw, axis=-1) if mask else np.array(raw, copy=True)
            pixels = torch.from_numpy(raw).to(device=DEVICE).unsqueeze(1)
            if pixels.shape[-2:] == (size, size):
                scaled = pixels
            elif mask:
                scaled = F.adaptive_max_pool2d(pixels.float(), (size, size))
            else:
                scaled = F.interpolate(pixels.float(), (size, size), mode="bilinear", align_corners=False, antialias=True)
                scaled = scaled.round_().clamp_(0, 255)
            target[start:start + len(raw)] = scaled
        return target

    def batch(self, indices, kind, rng=None):
        ix = torch.as_tensor(indices, device=DEVICE)
        k, axes, adjustment = 0, (), None
        if rng is not None:
            k = int(rng.integers(4))
            axes = tuple(axis for axis in (2, 3) if rng.random() < .5)
            change = rng.uniform([.9, -.04], [1.1, .04], (len(indices), 2)).astype(np.float32)
            adjustment = torch.from_numpy(change.T.copy()).to(DEVICE).reshape(2, -1, 1, 1, 1)

        def view(source, mono=True, repeat=False):
            image = source[ix].float()
            if rng is not None:
                if k:
                    image = torch.rot90(image, k, (2, 3))
                if axes:
                    image = image.flip(axes)
            if mono:
                image.div_(255)
                if adjustment is not None:
                    contrast, brightness = adjustment
                    image = ((image - .5) * contrast + .5 + brightness).clamp_(0, 1)
                image.sub_(self.mean).div_(self.std)
            if repeat:
                image = image.expand(-1, 3, -1, -1)
            return image.contiguous(memory_format=torch.channels_last)

        if kind in ("mask", "mask_rgb"):
            return view(self.mask, mono=False, repeat=kind == "mask_rgb")
        if kind == "whole_mask":
            return torch.cat((view(self.whole), view(self.mask, mono=False)), dim=1).contiguous(memory_format=torch.channels_last)
        whole = view(self.whole, repeat=True)
        if kind == "multiscale":
            return (whole, *(view(detail, repeat=True) for detail in self.details))
        return whole


def build(arch, kind, pretrained):
    net = make_model(arch, 1, pretrained=pretrained and arch != "compact_cnn")
    if kind in ("mask", "whole_mask"):
        net[0] = nn.Conv2d(1 if kind == "mask" else 2, 24, 3, stride=2, padding=1, bias=False)
    if kind == "multiscale":
        net = DetailEfficientNet(net, wide=True)
    return net.to(device=DEVICE, memory_format=torch.channels_last)


@torch.inference_mode()
def predict(net, inputs, indices, kind, batch_size):
    net.eval()
    scores = []
    for batch in batches(indices, batch_size):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = net(inputs.batch(batch, kind)).flatten()
        scores.append(logits.double().sigmoid())
    return torch.cat(scores).cpu().numpy()


def fit(spec, cohort, inputs, out):
    arch, arm, balance = spec
    kind = input_kind(arm)
    name = model_id(spec)
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    if all((directory / file).is_file() for file in ("model.pt", "validation.npz", "fit.json")):
        print(f"Skip completed {name}", flush=True)
        return
    start = time.perf_counter()
    rng = seed_training(SEED)
    net = build(arch, kind, pretrained=True)
    backbone = net.image if kind == "multiscale" else net
    freeze_early_features(backbone, arch)
    learning_rate = {"compact_cnn": .001}.get(arch, .0003)
    if arm == FULL_MULTISCALE:
        learning_rate = .0001
    batch_size = batch_size_for(arch, arm)
    optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=learning_rate, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=learning_rate * .1)
    scaler = torch.amp.GradScaler("cuda")
    train = cohort.indices["train"]
    history = []
    for epoch in range(EPOCHS):
        epoch_started = time.perf_counter()
        sampled, weights = fit_sample(cohort.codes[train], balance, rng)
        train_weights = torch.from_numpy(weights.astype(np.float32)).to(DEVICE)
        net.train()
        freeze_early_features(backbone, arch)
        loss_sum = torch.zeros((), device=DEVICE)
        for local in batches(sampled, batch_size):
            ix = train[local]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = net(inputs.batch(ix, kind, rng)).flatten()
                loss = F.binary_cross_entropy_with_logits(logits, inputs.y[ix], weight=train_weights[local])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(local)
        schedule.step()
        info = {"epoch": epoch + 1, "loss": float(loss_sum) / len(sampled),
                "training_rows": dict(Counter(map(str, cohort.y[train[sampled]]))),
                "seconds": time.perf_counter() - epoch_started}
        if not np.isfinite(info["loss"]):
            raise ValueError(f"Non-finite training loss for {name}")
        history.append(info)
        print(f"{name} | epoch {epoch + 1}/{EPOCHS} | loss {info['loss']:.4f} | {info['seconds']:.1f}s", flush=True)
    scores = predict(net, inputs, cohort.indices["validation"], kind, batch_size)
    torch.save({"state_dict": net.state_dict(), "spec": spec, "manifest_sha256": cohort.digest,
                "whole_side": inputs.whole_side, "detail_side": inputs.detail_side}, directory / "model.pt")
    write_scores(out, name, "validation", cohort, scores)
    write_json(directory / "fit.json", {"spec": spec, "history": history, "epochs": EPOCHS,
                                        "initial_lr": learning_rate, "batch_size": batch_size,
                                        "seconds": time.perf_counter() - start})


def score(spec, cohort, inputs, out):
    arch, arm, _ = spec
    kind = input_kind(arm)
    name = model_id(spec)
    bundle = torch.load(out / name / "model.pt", map_location="cpu", weights_only=True)
    if (bundle["spec"], bundle["manifest_sha256"], bundle["whole_side"], bundle["detail_side"]) != (
            spec, cohort.digest, inputs.whole_side, inputs.detail_side):
        raise ValueError(f"Model metadata changed for {name}")
    net = build(arch, kind, pretrained=False)
    net.load_state_dict(bundle["state_dict"])
    scores = predict(net, inputs, cohort.indices["test"], kind, batch_size_for(arch, arm))
    write_scores(out, name, "test", cohort, scores)
    print(f"test {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=[model_id(spec) for spec in CNN])
    args = parser.parse_args()
    if args.stage == "test" and not (args.out / "locked_policies.json").is_file():
        parser.error("Lock the validation policies before scoring test TIFFs")
    os.environ.setdefault("TORCH_HOME", str((args.data / "classification-torch-cache").resolve()))
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        parser.error("The CNN fits require CUDA")
    specs = [spec for spec in CNN if args.only is None or model_id(spec) in args.only]
    cohort = Cohort(args.data / "classification-pilot-staging")
    for full_size in (False, True):
        group = [spec for spec in specs if (spec[1] == FULL_MULTISCALE) == full_size]
        if not group:
            continue
        inputs = ImageInputs(args.data, cohort, {input_kind(spec[1]) for spec in group}, full_size)
        print(f"Prepared {inputs.whole_side}-pixel inputs on {torch.cuda.get_device_name()}", flush=True)
        for spec in group:
            (fit if args.stage == "fit" else score)(spec, cohort, inputs, args.out)
        del inputs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
