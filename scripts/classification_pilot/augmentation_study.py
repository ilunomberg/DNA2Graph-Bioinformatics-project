"""Fit a capped, class-aware oversampling trial on frozen NON_LINEAR crops."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from .inputs import eligible, read_csv, write_json, write_rows
from .mask_train import RETENTION_TARGETS, retention_policies
from .train import Benchmark, SEED, digest, load_json, open_checkpoint, predict, prediction_table, train_one


ARCHITECTURE = "efficientnet_b0"
FROZEN_INPUTS = ("manifest.csv", "assignment.json", "label_mapping.json", "preprocessing.json", "transforms.csv")
ORDER_SEED = 84193


class CappedTrainingOrder:
    """Keep the original epoch length and rotate the omitted majority examples."""

    def __init__(self, data):
        counts = data.train_counts
        self.majority_class = int(counts.argmax())
        self.repeats = np.where(counts < 100, 3, np.where(counts < 300, 2, 1))
        self.repeats[self.majority_class] = 1
        train = data.splits["train"]
        labels = data.targets[train]
        is_majority = labels == self.majority_class
        self.other_draws = np.repeat(train[~is_majority], self.repeats[labels[~is_majority]])
        self.majority_order = np.random.default_rng(ORDER_SEED).permutation(train[is_majority])
        self.majority_draws = len(train) - len(self.other_draws)
        if not 0 < self.majority_draws <= len(self.majority_order):
            raise ValueError("The chosen repeat cap does not fit the original epoch budget")
        self.counts = counts * self.repeats
        self.counts[self.majority_class] = self.majority_draws

    def __call__(self, rng, epoch):
        start = (epoch - 1) * self.majority_draws
        selected = self.majority_order.take(np.arange(start, start + self.majority_draws), mode="wrap")
        return rng.permutation(np.concatenate((selected, self.other_draws)))

    def check(self, data, epochs):
        seen = set()
        train = data.splits["train"]
        train_keys = set(train)
        for epoch in range(1, epochs + 1):
            ordered = self(np.random.default_rng(SEED + epoch), epoch)
            if len(ordered) != len(train) or not set(ordered) <= train_keys:
                raise ValueError("Sampling changed the epoch size or used a non-training crop")
            if not np.array_equal(np.bincount(data.targets[ordered], minlength=data.classes), self.counts):
                raise ValueError("Sampling did not match the predeclared draw counts")
            _, multiplicity = np.unique(ordered, return_counts=True)
            if multiplicity.max() > 3:
                raise ValueError("Sampling exceeded the repeat cap")
            seen.update(ordered)
        if seen != train_keys:
            raise ValueError("The plan did not cover all eligible training crops")


def save_or_check(path, value):
    if path.exists():
        if value != load_json(path):
            raise ValueError(f"{path.name} differs from the frozen trial")
    else:
        temporary = path.with_suffix(".tmp")
        write_json(temporary, value)
        temporary.replace(path)


def prepare(pilot, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in FROZEN_INPUTS:
        source, target = pilot / name, out / name
        if not target.exists():
            temporary = target.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        if digest(source) != digest(target):
            raise ValueError(f"{name} differs from the frozen benchmark")


def fit(pilot, out, cache):
    prepare(pilot, out)
    data = Benchmark(out, cache)
    control = load_json(pilot / "training_config.json")
    if (control["seed"] != SEED or control["manifest_sha256"] != data.manifest_digest or
            control["transforms_sha256"] != data.transforms_digest or control["max_epochs"] != 6):
        raise ValueError("The original training configuration does not match the expected control")
    plan = CappedTrainingOrder(data)
    plan.check(data, control["max_epochs"])
    weights = 1 / np.sqrt(plan.counts)
    weights /= weights.mean()
    trial = {
        **control, "device": torch.cuda.get_device_name(), "train_class_weights": weights.tolist(),
        "mean_train_weight": float(weights @ plan.counts / plan.counts.sum()),
        "sampling": {"majority_order_seed": ORDER_SEED, "draws_per_class": plan.counts.tolist(),
                     "repeats_per_nonmajority_candidate": plan.repeats.tolist(),
                     "majority_category_id": data.labels[plan.majority_class]["category_id"],
                     "rule": "3x below 100 training examples, 2x below 300, 1x otherwise. "
                             "Rotate majority examples to hold the training draws per epoch fixed.",
                     "weights": "Square-root inverse of per-epoch sampled class counts"},
        "control_config_sha256": digest(pilot / "training_config.json"),
        "control_checkpoint_sha256": digest(pilot / ARCHITECTURE / "checkpoint.pth"),
    }
    save_or_check(out / "training_config.json", trial)
    write_rows(out / "training_exposures.csv", [
        {"category": label["category"], "unique_training_candidates": int(count),
         "original_draws_per_epoch": int(count), "trial_draws_per_epoch": int(draws),
         "trial_draws_per_unique": int(draws) / int(count),
         "original_loss_weight": original, "trial_loss_weight": float(weight)}
        for label, count, draws, original, weight in zip(
            data.labels, data.train_counts, plan.counts, control["train_class_weights"], weights)
    ])
    settings = trial["model_configs"][ARCHITECTURE]
    print(f"Frozen {int(plan.counts.sum())} draws per epoch, batch size {settings['batch_size']}, "
          f"trial draws by class {plan.counts.tolist()}", flush=True)
    train_one(data, trial, ARCHITECTURE, epoch_order=plan)


def freeze_selection(pilot, out, data, fitted):
    baseline = pilot / ARCHITECTURE
    folder = out / ARCHITECTURE
    configuration = load_json(out / "training_config.json")
    if (configuration["control_config_sha256"] != digest(pilot / "training_config.json") or
            configuration["control_checkpoint_sha256"] != digest(baseline / "checkpoint.pth")):
        raise ValueError("The original control changed since the augmentation run began")
    validation = {row["key"]: row for row in data.rows if row["split"] == "validation"}
    policies, checksums = {}, {}
    for arm, path in (("image_only", baseline), ("oversampled", folder)):
        scores = path / "validation_predictions.csv"
        rows = read_csv(scores)
        if len(rows) != len(validation) or {row["key"] for row in rows} != set(validation):
            raise ValueError(f"{arm} validation predictions differ from the frozen cohort")
        for row in rows:
            original = validation[row["key"]]
            if not eligible(row) or any(row[name] != original[name] for name in ("expert_code", "parent_id", "split")):
                raise ValueError(f"{arm} validation metadata differs for {row['key']}")
        policies[arm] = retention_policies(scores, RETENTION_TARGETS)
        checksums[arm] = digest(scores)
    selection = {
        "criterion": configuration["checkpoint_selector"],
        "selected_epoch": fitted["selected_epoch"],
        "checkpoint_sha256": fitted["checkpoint_sha256"],
        "training_config_sha256": fitted["config_sha256"],
        "retention_targets": list(RETENTION_TARGETS),
        "validation_predictions_sha256": checksums,
        "policies": policies,
    }
    save_or_check(out / "selection.json", selection)


def score_test(pilot, out, cache):
    data = Benchmark(out, cache)
    configuration = load_json(out / "training_config.json")
    folder = out / ARCHITECTURE
    fitted = load_json(folder / "fit.json")
    checkpoint_path = folder / "checkpoint.pth"
    if (fitted["config_sha256"] != digest(out / "training_config.json") or
            fitted["checkpoint_sha256"] != digest(checkpoint_path)):
        raise ValueError("The validation-selected checkpoint or its configuration changed")
    freeze_selection(pilot, out, data, fitted)
    net, checkpoint = open_checkpoint(checkpoint_path)
    if checkpoint["manifest_sha256"] != data.manifest_digest or checkpoint["selected_epoch"] != fitted["selected_epoch"]:
        raise ValueError("The checkpoint differs from the frozen experiment")
    indices = data.splits["test"]
    scores, _, elapsed = predict(net, data, indices, configuration["model_configs"][ARCHITECTURE]["batch_size"])
    prediction_table(folder / "test_predictions.csv", data, indices, scores)
    print(f"Scored {len(indices)} original test candidates in {elapsed:.1f} seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.benchmark is None:
        parser.error("--benchmark is required")
    if not torch.cuda.is_available():
        raise RuntimeError("The original CNN configuration requires CUDA")
    torch.set_num_threads(2)
    if args.stage == "fit":
        fit(args.benchmark, args.experiment, args.cache)
    else:
        score_test(args.benchmark, args.experiment, args.cache)


if __name__ == "__main__":
    main()
