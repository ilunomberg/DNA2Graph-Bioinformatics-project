"""Fit the frozen candidate benchmark, then score its held-out TIFFs."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torchvision import __version__ as torchvision_version
from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18

from .inputs import eligible, read_csv, write_json, write_rows


SEED = 27413
ARCH = ("compact_cnn", "resnet18", "efficientnet_b0")
SCORE = "macro_f1"
DEVICE = torch.device("cuda")
TRAINABLE_SECTIONS = {"compact_cnn":"All layers",
                      "resnet18":"Residual stages layer3 and layer4, plus the classification head",
                      "efficientnet_b0":"Feature stages 6–8, plus the classification head"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as file:
        return sha256(file.read()).hexdigest()


def seed_training(seed=SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    return np.random.default_rng(seed)


def make_model(arch, classes, pretrained=False):
    if arch == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, classes)
    elif arch == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
    elif arch == "compact_cnn":
        layers = []
        for incoming, outgoing in zip((3, 24, 48, 96, 160), (24, 48, 96, 160, 224)):
            layers.extend((nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True)))
        layers.extend((nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.15), nn.Linear(224, classes)))
        model = nn.Sequential(*layers)
    else:
        raise ValueError(f"Unknown architecture {arch!r}")
    return model


def cuda_model(arch, classes, pretrained=False):
    return make_model(arch, classes, pretrained).to(device=DEVICE, memory_format=torch.channels_last)


def freeze_early_features(model, arch):
    if arch == "resnet18":
        frozen = (model.conv1, model.bn1, model.layer1, model.layer2)
    elif arch == "efficientnet_b0":
        frozen = tuple(model.features.children())[:6]
    else:
        frozen = ()
    for module in frozen:
        module.requires_grad_(False)
        module.eval()


def tensor_for(array, spec, rng=None, *, mask=None, photometric=True):
    mono = torch.from_numpy(array).to(device=DEVICE, dtype=torch.float32).unsqueeze(1).div_(255)
    trace = None if mask is None else torch.from_numpy(mask).to(device=DEVICE, dtype=torch.float32).unsqueeze(1)
    if rng is not None:
        # A minibatch shares an orientation. Each object gets its own intensity adjustment.
        quarter_turns = int(rng.integers(4))
        axes = tuple(axis for axis in (2,3) if rng.random() < .5)
        mono = torch.rot90(mono, quarter_turns, (2, 3)).flip(axes)
        if trace is not None:
            trace = torch.rot90(trace, quarter_turns, (2, 3)).flip(axes)
        # Consume the same draws so paired runs share subsequent orientations.
        adjustment = rng.uniform([.90, -.04], [1.10, .04], (len(array), 2)).astype(np.float32)
        if photometric:
            contrast, brightness = torch.from_numpy(adjustment.T.copy()).to(DEVICE).reshape(2, -1, 1, 1, 1)
            mono = ((mono-.5)*contrast+.5+brightness).clamp_(0, 1)
    mono = mono.sub_(spec["grayscale_mean"]).div_(spec["grayscale_std"])
    rgb = mono.expand(-1, 3, -1, -1)
    return (rgb if trace is None else torch.cat((rgb,trace),dim=1)).contiguous(memory_format=torch.channels_last)


class Benchmark:
    def __init__(self, path, cache, *, load_images=True):
        self.path = path
        self.rows = read_csv(path/"manifest.csv")
        self.spec = load_json(path/"preprocessing.json")
        self.labels = load_json(path/"label_mapping.json")
        self.classes = len(self.labels)
        self.cache = np.load(cache or self.spec["cache_path"], mmap_mode="r") if load_images else None
        self.assignment = load_json(path/"assignment.json")
        self.manifest_digest = digest(path/"manifest.csv")
        self.transforms_digest = digest(path/"transforms.csv")
        self.check()
        self.targets = np.array([int(row["label_index"]) for row in self.rows])
        self.splits = {name: np.array([i for i, row in enumerate(self.rows) if row["split"] == name])
                       for name in ("train", "validation", "test")}
        self.train_counts = np.bincount(self.targets[self.splits["train"]], minlength=self.classes)
        if np.any(self.train_counts == 0):
            raise RuntimeError("Missing training support")

    def check(self):
        if self.manifest_digest != self.assignment["manifest_sha256"] or self.manifest_digest != self.spec["manifest_sha256"]:
            raise RuntimeError("Manifest differs from the frozen split or crop metadata")
        if self.cache is not None and (self.cache.dtype != np.uint8 or
                self.cache.shape != (len(self.rows), self.spec["side"], self.spec["side"])):
            raise RuntimeError("Invalid input cache")
        transforms = read_csv(self.path/"transforms.csv")
        if len(transforms) != len(self.rows):
            raise RuntimeError("Cache transform record count differs from the frozen manifest")
        if self.spec["grayscale_std"] <= 0:
            raise RuntimeError("Invalid input variance")
        parents = {}
        keys = set()
        mapping = {str(label["index"]): label for label in self.labels}
        for i, (row, transform) in enumerate(zip(self.rows, transforms)):
            if not eligible(row):
                raise RuntimeError(f"Ineligible original prediction in the benchmark: {row['key']}")
            if int(row["cache_index"]) != i or int(transform["cache_index"]) != i or transform["key"] != row["key"]:
                raise RuntimeError("Manifest and crop transform indices disagree")
            label = mapping[row["label_index"]]
            if str(label["category_id"]) != row["expert_code"] or label["category"] != row["expert_label"]:
                raise RuntimeError(f"Expert label changed for {row['key']}")
            partition = row["split"]
            if (row["key"] in keys or partition not in ("train", "validation", "test")
                    or parents.setdefault(row["parent_id"], partition) != partition
                    or (row["previous_development"] == "True" and partition == "test")):
                raise RuntimeError(f"Invalid candidate or parent assignment: {row['key']}")
            keys.add(row["key"])

    def tensors(self, indices, rng=None):
        inputs = tensor_for(self.cache[indices], self.spec, rng)
        targets = torch.from_numpy(self.targets[indices]).to(DEVICE)
        return inputs, targets


def batches(indices, size):
    return (indices[i:i+size] for i in range(0, len(indices), size))


def score_metrics(target, predicted, size):
    matrix = np.bincount(target*size+predicted, minlength=size**2).reshape(size, size)
    support = matrix.sum(1)
    active = support > 0
    diagonal = np.diag(matrix)
    divisor = support+matrix.sum(0)
    f1 = np.divide(2*diagonal, divisor, out=np.zeros(size), where=divisor > 0)
    return {"macro_f1": float(f1[active].mean()), "balanced_accuracy": float((diagonal[active]/support[active]).mean()),
            "accuracy": float(diagonal.sum()/len(target)), "weighted_f1": float(f1@support/len(target)),
            "macro_class_indices": np.flatnonzero(active).tolist()}


def step(model, optimizer, scaler, criterion, x, y):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(x)
        loss = criterion(logits, y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.detach(), logits.detach().argmax(1)


@torch.inference_mode()
def predict(model, data, indices, size, criterion=None):
    model.eval()
    output = []
    losses = torch.zeros((), device=DEVICE)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for batch in batches(indices, size):
        x, y = data.tensors(batch)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
            if criterion is not None:
                losses += criterion(logits, y, reduction="sum")
        output.append(logits.float().softmax(1))
    scores = torch.cat(output).cpu().numpy()
    elapsed = time.perf_counter()-start
    return scores, float(losses)/len(indices), elapsed


def preflight(data, batch_size):
    rng = seed_training()
    print(f"GPU: {torch.cuda.get_device_name()} | batch size {batch_size}", flush=True)
    train = data.splits["train"]
    probe_indices = rng.choice(train, 20*batch_size, replace=False).reshape(20, batch_size)
    measurements = {}
    for arch in ARCH:
        net = cuda_model(arch, data.classes, pretrained=arch != "compact_cnn")
        freeze_early_features(net, arch)
        optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=1e-4, fused=True)
        scaler = torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        for batch in probe_indices[:4]:
            step(net, optimizer, scaler, nn.functional.cross_entropy, *data.tensors(batch, rng))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for batch in probe_indices[4:]:
            step(net, optimizer, scaler, nn.functional.cross_entropy, *data.tensors(batch, rng))
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        measurements[arch] = {"batch_size": batch_size, "images_per_second": 16*batch_size/elapsed,
                              "peak_allocated_MiB": torch.cuda.max_memory_allocated()/2**20,
                              "peak_reserved_MiB": torch.cuda.max_memory_reserved()/2**20,
                              "trainable_sections":TRAINABLE_SECTIONS[arch]}
        print(arch, measurements[arch], flush=True)
        del net, optimizer, scaler
        torch.cuda.empty_cache()

    # One candidate per class, drawn exclusively from the training partition.
    set_indices = np.array([rng.choice(train[data.targets[train] == i]) for i in range(data.classes)])
    net = cuda_model("compact_cnn", data.classes)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    x, y = data.tensors(set_indices)
    check = []
    for i in range(241):
        if i % 20 == 0:
            probs, loss, _ = predict(net, data, set_indices, batch_size, nn.functional.cross_entropy)
            acc = float((probs.argmax(1) == data.targets[set_indices]).mean())
            check.append({"step": i, "loss": loss, "accuracy": acc})
            if acc == 1 and loss < .1:
                break
        net.train()
        step(net, optimizer, scaler, nn.functional.cross_entropy, x, y)
    print("Tiny-overfit diagnostic:", check, flush=True)
    settings = {"gpu": torch.cuda.get_device_name(), "VRAM_MiB": torch.cuda.get_device_properties(0).total_memory/2**20,
                "torch": torch.__version__, "torchvision": torchvision_version, "cuda": torch.version.cuda,
                "native_cache_shape": list(data.cache.shape), "versions_probe_seed": SEED,
                "optimizers_discarded_after_preflight": True, "models": measurements,
                "tiny_train_examples": [data.rows[i]["key"] for i in set_indices], "tiny_overfit": check}
    write_json(data.path/"preflight.json", settings)
    if max(point["accuracy"] for point in check) < 1:
        raise RuntimeError("Tiny-set overfit failed")


def freeze(data, max_epochs, weights):
    path = data.path/"training_config.json"
    if path.exists():
        return load_json(path)
    qa = load_json(data.path/"preflight.json")
    if max(point["accuracy"] for point in qa["tiny_overfit"]) < 1:
        raise RuntimeError("Successful preflight is required")
    counts = data.train_counts
    class_weights = 1/np.sqrt(counts)
    class_weights /= class_weights.mean()
    config = {"seed": SEED, "device": qa["gpu"], "max_epochs": max_epochs, "patience": 5,
              "optimizer": "AdamW", "weight_decay": 1e-4, "precision": "CUDA AMP float16",
              "checkpoint_selector": "Validation macro-F1 over observed classes, earliest epoch breaks ties",
              "selection_tie_break": list(ARCH),
              "augmentation": {"flips": "horizontal and vertical", "rotate_degrees": [0,90,180,270],
                               "brightness_delta": [-.04,.04], "contrast_factor": [.9,1.1]},
              "train_class_counts": counts.tolist(), "train_class_weights": class_weights.tolist(),
              "mean_train_weight": float(class_weights@counts/counts.sum()),
              "manifest_sha256": data.manifest_digest, "transforms_sha256": data.transforms_digest,
              "preprocessing": data.spec, "label_mapping": data.labels,
              "model_configs": {arch: {"learning_rate": 1e-3 if arch == "compact_cnn" else 1e-4,
                                       "batch_size": qa["models"][arch]["batch_size"],
                                       "trainable_sections": TRAINABLE_SECTIONS[arch],
                                       "initialization": "scratch" if arch == "compact_cnn" else
                                       weights[{"resnet18":"ResNet18_Weights", "efficientnet_b0":"EfficientNet_B0_Weights"}[arch]]}
                                for arch in ARCH}}
    write_json(path, config)
    return config


def save_torch(path, value):
    scratch = path.with_suffix(".tmp")
    torch.save(value, scratch)
    os.replace(scratch, path)


def prediction_table(path, data, indices, scores):
    classes = data.labels
    metadata = ("key", "sample", "parent_id", "image_stem", "group2_no", "roi_name",
                "original_prediction", "expert_code", "expert_label", "split", "tiff",
                "crop_x0", "crop_y0", "crop_x1", "crop_y1")
    rows = []
    for i, probability in zip(indices, scores):
        label = classes[int(probability.argmax())]
        rows.append({**{k:data.rows[i][k] for k in metadata}, "predicted_code":label["category_id"],
                     "predicted_label":label["category"], "confidence":f"{probability.max():.9g}",
                     **{f"score_{item['category_id']}":f"{value:.9g}" for item, value in zip(classes, probability)}})
    write_rows(path, rows)


def train_one(data, config, arch, *, build_model=cuda_model, set_trainable=freeze_early_features, epoch_order=None):
    out = data.path/arch
    out.mkdir(exist_ok=True)
    done = out/"fit.json"
    run_sha = digest(data.path/"training_config.json")
    if done.exists():
        metadata = load_json(done)
        if metadata["config_sha256"] != run_sha or metadata["checkpoint_sha256"] != digest(out/"checkpoint.pth"):
            raise RuntimeError(f"Completed training artifacts changed for {arch}")
        return metadata
    seed_training()
    settings = config["model_configs"][arch]
    bs = settings["batch_size"]
    net = build_model(arch, data.classes, pretrained=arch != "compact_cnn")
    set_trainable(net, arch)
    learnable = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(learnable, lr=settings["learning_rate"], weight_decay=config["weight_decay"], fused=True)
    scaler = torch.amp.GradScaler("cuda")
    weight = torch.tensor(config["train_class_weights"], dtype=torch.float32, device=DEVICE)
    train, val = (data.splits[k] for k in ("train","validation"))
    best_f1, best_epoch, history, seconds = -1., 0, [], 0.
    resume_path = out/"resume.pth"
    if resume_path.exists():
        previous = torch.load(resume_path, map_location="cpu", weights_only=True)
        if previous["config_sha256"] != run_sha:
            raise RuntimeError(f"Resume state differs from the frozen configuration for {arch}")
        net.load_state_dict(previous["state_dict"])
        optimizer.load_state_dict(previous["optimizer"])
        scaler.load_state_dict(previous["scaler"])
        best_f1, best_epoch, history, seconds = (previous[k] for k in ("best_f1","best_epoch","history","training_seconds"))
    parameters = sum(p.numel() for p in net.parameters())
    for epoch in range(len(history)+1, config["max_epochs"]+1):
        if epoch-1-best_epoch >= config["patience"] and best_epoch > 0:
            break
        rng = seed_training(SEED+epoch)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        net.train()
        set_trainable(net, arch)
        all_loss = torch.zeros((), device=DEVICE)
        all_preds = []
        ordered = rng.permutation(train) if epoch_order is None else epoch_order(rng, epoch)
        seen_weight = torch.zeros((), device=DEVICE)
        loss_fn = lambda logits,y: nn.functional.cross_entropy(logits,y,weight=weight,reduction="sum") / (len(y)*config["mean_train_weight"])
        for batch in batches(ordered, bs):
            x, y = data.tensors(batch, rng)
            loss, labels = step(net, optimizer, scaler, loss_fn, x, y)
            all_loss += loss*len(batch)
            seen_weight += weight[y].sum()
            all_preds.append(labels)
        predictions = torch.cat(all_preds).cpu().numpy()
        train_seconds = time.perf_counter()-start
        train_scores = score_metrics(data.targets[ordered], predictions, data.classes)
        scores, val_loss, validation_seconds = predict(net, data, val, bs, nn.functional.cross_entropy)
        val_metrics = score_metrics(data.targets[val], scores.argmax(1), data.classes)
        seconds += train_seconds + validation_seconds
        history.append({"epoch":epoch, "train_weighted_loss":float(all_loss)*config["mean_train_weight"]/float(seen_weight),
                        "train_macro_f1":train_scores[SCORE], "train_accuracy":train_scores["accuracy"],
                        "val_loss":val_loss, "val_macro_f1":val_metrics[SCORE], "val_accuracy":val_metrics["accuracy"],
                        "train_seconds":train_seconds, "validation_seconds":validation_seconds,
                        "train_images_per_second":len(train)/train_seconds, "peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20})
        if val_metrics[SCORE] > best_f1:
            best_f1, best_epoch = val_metrics[SCORE], epoch
            save_torch(out/"checkpoint.pth", {"architecture":arch, "state_dict":net.state_dict(), "label_mapping":data.labels,
                                             "preprocessing":data.spec, "manifest_sha256":data.manifest_digest,
                                             "config_sha256":run_sha, "selected_epoch":epoch})
            prediction_table(out/"validation_predictions.csv", data, val, scores)
        write_rows(out/"history.csv", history)
        save_torch(resume_path, {"state_dict":net.state_dict(), "optimizer":optimizer.state_dict(),
                                 "scaler":scaler.state_dict(), "best_f1":best_f1, "best_epoch":best_epoch,
                                 "history":history, "training_seconds":seconds, "config_sha256":run_sha})
        print(f"{arch} epoch {epoch}: val macro-F1 {val_metrics[SCORE]:.4f}, selected {best_epoch}, "
              f"{train_seconds:.0f}s fit + {validation_seconds:.0f}s val", flush=True)
    metadata = {"model":arch, "selected_epoch":best_epoch, "validation_macro_f1":best_f1, "parameters":parameters,
                "trainable_parameters":sum(p.numel() for p in learnable),
                "fit_and_validation_seconds":seconds, "checkpoint_sha256":digest(out/"checkpoint.pth"),
                "epochs_run":len(history), "config_sha256":run_sha}
    write_json(done, metadata)
    resume_path.unlink(missing_ok=True)
    return metadata


def majority(data, indices):
    return np.tile(data.train_counts/data.train_counts.sum(), (len(indices), 1))


def fit(data, max_epochs, weights):
    if (data.path/"selection.json").exists():
        raise RuntimeError("The validation selection is already frozen")
    config = freeze(data, max_epochs, weights)
    if config["manifest_sha256"] != data.manifest_digest or config["transforms_sha256"] != data.transforms_digest:
        raise RuntimeError("The frozen training data changed")
    val = data.splits["validation"]
    out = data.path/"majority"
    out.mkdir(exist_ok=True)
    scores = majority(data, val)
    prediction_table(out/"validation_predictions.csv", data, val, scores)
    baseline = {"model":"majority", "selected_epoch":None, "parameters":0, "trainable_parameters":0, "epochs_run":0,
                "fit_and_validation_seconds":0, "validation_macro_f1":score_metrics(data.targets[val],scores.argmax(1),data.classes)[SCORE],
                "train_majority":data.labels[int(data.train_counts.argmax())]["category"]}
    write_json(out/"fit.json", baseline)
    records = [train_one(data, config, arch) for arch in ARCH]
    ranking = sorted(records+[baseline], key=lambda item: -item["validation_macro_f1"])
    write_json(data.path/"selection.json", {"criterion":config["checkpoint_selector"], "recommended":ranking[0]["model"],
                                           "ranking":ranking, "training_config_sha256":digest(data.path/"training_config.json")})
    print("Frozen validation selection:", [(r["model"], r["validation_macro_f1"]) for r in ranking], flush=True)


@torch.inference_mode()
def batch_one_latency(model, sample, spec):
    x = tensor_for(sample, spec)
    for _ in range(10):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            model(x).float().softmax(1)
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        for _ in range(60):
            model(x).float().softmax(1)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)/60


def open_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["preprocessing"].get("input")=="mask_only":
        raise ValueError("This checkpoint requires the mask_only_infer entry point")
    model = cuda_model(checkpoint["architecture"], len(checkpoint["label_mapping"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def test(data):
    selection = load_json(data.path/"selection.json")
    config = load_json(data.path/"training_config.json")
    if (digest(data.path/"training_config.json") != selection["training_config_sha256"]
            or config["manifest_sha256"] != data.manifest_digest or config["transforms_sha256"] != data.transforms_digest):
        raise RuntimeError("Frozen selection or data changed before test")
    indices = data.splits["test"]
    for record in selection["ranking"]:
        arch = record["model"]
        out = data.path/arch
        if arch == "majority":
            start = time.perf_counter()
            for _ in range(50):
                scores = majority(data, indices)
            duration = (time.perf_counter()-start)/50
            measurement = {"batch_size":None, "gpu_ms_per_single_image":None,
                           "cpu_seconds_for_all_test_priors":duration,
                           "note":"CPU construction of the constant class-prior scores, without reading image inputs"}
        else:
            if digest(out/"checkpoint.pth") != record["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint changed for {arch}")
            net, _ = open_checkpoint(out/"checkpoint.pth")
            bs = config["model_configs"][arch]["batch_size"]
            # Warm the model on validation inputs before timing the held-out pass.
            latency = batch_one_latency(net, data.cache[data.splits["validation"][:1]], data.spec)
            scores, _, duration = predict(net, data, indices, bs)
            measurement = {"batch_size":bs, "gpu_ms_per_single_image":latency, "test_cached_seconds":duration,
                           "test_cached_objects_per_second":len(indices)/duration}
            del net
        prediction_table(out/"test_predictions.csv", data, indices, scores)
        write_json(out/"inference_cost.json", measurement)
        print(f"{arch}: scored {len(indices)} held-out eligible crops", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight","fit","test"))
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-epochs", type=int, default=6)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The candidate benchmark requires CUDA")
    torch.set_num_threads(2)
    data = Benchmark(args.experiment, args.cache)
    if args.stage == "preflight":
        preflight(data, args.batch_size)
    elif args.stage == "fit":
        if not 1 <= args.max_epochs <= 30 or not args.weights:
            raise ValueError("Fit requires 1–30 epochs and an official ImageNet weight inventory")
        fit(data, args.max_epochs, load_json(args.weights))
    else:
        test(data)


if __name__ == "__main__":
    main()
