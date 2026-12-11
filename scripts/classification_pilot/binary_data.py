"""Shared frozen-cohort and balancing code for the binary study."""

from hashlib import sha256
import json

import numpy as np

from .inputs import eligible, read_csv


SEED = 27413
NOT_REAL = 1
AMBIGUOUS = (7, 8)
SPLITS = ("train", "validation", "test")
CNN = (
    ("compact_cnn", "whole", "natural"), ("compact_cnn", "whole", "sqrt"),
    ("compact_cnn", "whole", "inverse"), ("compact_cnn", "whole", "oversample"),
    ("compact_cnn", "mask", "sqrt"), ("compact_cnn", "whole_mask", "sqrt"),
    ("resnet18", "whole", "sqrt"), ("resnet18", "whole", "oversample"),
    ("efficientnet_b0", "whole", "sqrt"), ("efficientnet_b0", "multiscale", "sqrt"),
    ("efficientnet_b0", "multiscale", "oversample"), ("efficientnet_b0", "mask_rgb", "sqrt"),
    ("efficientnet_b0", "multiscale_full", "sqrt"),
)


def model_id(spec):
    return "__".join(spec)


class Cohort:
    def __init__(self, pilot):
        self.pilot = pilot
        manifest = pilot / "manifest.csv"
        self.rows = read_csv(manifest)
        self.digest = sha256(manifest.read_bytes()).hexdigest()
        assignment = json.loads((pilot / "assignment.json").read_text(encoding="utf-8"))
        if self.digest != assignment["manifest_sha256"]:
            raise ValueError("Candidate manifest differs from the frozen TIFF assignment")
        if len({row["key"] for row in self.rows}) != len(self.rows) or not all(eligible(row) for row in self.rows):
            raise ValueError("Expected unique original NON_LINEAR candidates")
        labels = json.loads((pilot / "label_mapping.json").read_text(encoding="utf-8"))
        mapping = {str(label["category_id"]): label["category"] for label in labels}
        if mapping.get(str(NOT_REAL)) != "Not-real" or [mapping.get(str(code)) for code in AMBIGUOUS] != ["uncertain", "wild-card"]:
            raise ValueError("Unexpected binary label mapping")
        assigned = {}
        for i, row in enumerate(self.rows):
            if (int(row["cache_index"]) != i or row["split"] not in SPLITS
                    or assigned.setdefault(row["parent_id"], row["split"]) != row["split"]
                    or mapping.get(row["expert_code"]) != row["expert_label"]):
                raise ValueError(f"Invalid cache index, label, or TIFF split for {row['key']}")
        self.codes = np.array([int(row["expert_code"]) for row in self.rows])
        self.y = (self.codes == NOT_REAL).astype(np.int64)
        self.parents = np.array([row["parent_id"] for row in self.rows])
        self.indices = {split: np.flatnonzero([row["split"] == split for row in self.rows]) for split in SPLITS}
        if any(len(np.unique(self.y[idx])) != 2 for idx in self.indices.values()):
            raise ValueError("Both binary outcomes are required in every split")


def leave_sample_out(cohort):
    """Use original train/calibration TIFFs from other samples and all TIFFs from the held sample."""
    samples = np.array([row["sample"] for row in cohort.rows])
    for sample in sorted(set(samples)):
        held = np.flatnonzero(samples == sample)
        roles = [cohort.indices[split][samples[cohort.indices[split]] != sample]
                 for split in ("train", "validation")]
        if any(len(np.unique(cohort.y[idx])) != 2 for idx in (*roles, held)):
            raise ValueError(f"Insufficient binary labels for held-out sample {sample}")
        yield sample, (*roles, held)


def fit_sample(codes, balance, rng):
    """Return local indices and weights based exclusively on the fit partition."""
    is_artifact = codes == NOT_REAL
    counts = np.bincount(is_artifact.astype(int), minlength=2)
    indices = np.arange(len(codes))
    if balance in ("oversample", "undersample"):
        majority = counts.argmax()
        minority_ix = indices[is_artifact != majority]
        majority_ix = indices[is_artifact == majority]
        if balance == "oversample":
            indices = np.concatenate((indices, rng.choice(minority_ix, counts.max() - counts.min(), replace=True)))
        else:
            indices = np.concatenate((minority_ix, rng.choice(majority_ix, len(minority_ix), replace=False)))
    weights = np.ones(len(codes))
    if balance in ("sqrt", "inverse", "subtype"):
        power = 1 if balance == "inverse" else .5
        weights = counts[is_artifact.astype(int)].astype(float) ** -power
        if balance == "subtype":
            sizes = np.bincount(codes)
            protected = ~is_artifact
            extra = np.minimum(4, np.sqrt(np.median(sizes[codes[protected]]) / sizes[codes[protected]]))
            weights[protected] *= extra / extra.mean()
        weights /= weights.mean()
    return rng.permutation(indices), weights


def write_scores(out, name, split, cohort, scores):
    scores = np.asarray(scores, dtype=np.float64)
    indices = cohort.indices[split]
    if scores.shape != (len(indices),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid Not-real scores for {name} on {split}")
    path = out / name / f"{split}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, scores=scores, keys=[cohort.rows[i]["key"] for i in indices], digest=cohort.digest)
    tmp.replace(path)
