"""Fit and evaluate the grouped DNA2Graph candidate feature comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .inputs import eligible, read_csv, write_json, write_rows


ARMS = ("graph", "gray", "combined")
TARGETS = (.95, .99)
SEED = 1648
NOT_REAL, BUBBLE = 0, 3
SCORE_COLUMNS = [f"score_{code}" for code in range(1, 9)]
MODEL_PARAMS = {
    "learning_rate": .075, "max_iter": 125, "max_leaf_nodes": 15, "min_samples_leaf": 15,
    "l2_regularization": 2, "early_stopping": False, "random_state": SEED,
}


def load_features(path, manifest, splits):
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"No candidate features in {path}")
    expected = {row["key"]: row for row in manifest if row["split"] in splits}
    if len(rows) != len(expected) or {row["key"] for row in rows} != set(expected):
        raise ValueError("Feature cache differs from the frozen candidate cohort")
    for row in rows:
        source = expected[row["key"]]
        fields = ("parent_id", "sample", "split", "expert_code", "original_prediction", "roi_name")
        if not eligible(row) or any(row[field] != source[field] for field in fields):
            raise ValueError(f"Cohort metadata for {row['key']} differs from the manifest")
    fields = [name for name in rows[0] if name.startswith(("graph_", "gray_"))]
    matrix = np.array([[float(row[name]) for name in fields] for row in rows], dtype=np.float32)
    if np.isinf(matrix).any():
        raise ValueError("Infinite candidate features")
    return rows, fields, matrix


def target_arrays(rows):
    return (np.array([int(row["expert_code"]) - 1 for row in rows]),
            np.array([row["parent_id"] for row in rows]))


def grouped_partitions(labels, parents, folds, start_seed):
    """Choose balanced grouped assignments using class counts only."""
    counts = np.bincount(labels, minlength=8)
    best = None
    for seed in range(start_seed, start_seed + 32):
        split = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(
            labels, labels, parents))
        sizes = np.array([np.bincount(labels[valid], minlength=8) for _, valid in split])
        if any(len(np.unique(labels[train])) != 8 for train, _ in split):
            continue
        score = (int(np.sum((sizes == 0) & (counts > 0))),
                 float(np.std(sizes / np.maximum(counts, 1), axis=0).mean()))
        if best is None or score < best[0]:
            best = score, seed, split
    if best is None:
        raise ValueError("No grouped split kept all eight classes in every training partition")
    _, seed, split = best
    for train, valid in split:
        if set(parents[train]) & set(parents[valid]):
            raise ValueError("A TIFF was split between fit and validation")
    return seed, split


def train_model(matrix, labels, params):
    counts = np.bincount(labels, minlength=8)
    if np.any(counts == 0):
        raise ValueError("Model training requires all eight expert classes")
    weight = 1 / np.sqrt(counts[labels])
    return HistGradientBoostingClassifier(**params).fit(matrix, labels, sample_weight=weight / weight.mean())


def protection_cutoffs(labels, scores):
    protected = np.sort(scores[labels != NOT_REAL, NOT_REAL])[::-1]
    return {str(target): float(protected[len(protected) - int(np.ceil(target * len(protected)))])
            for target in TARGETS}


def saved_scores(pilot, model, split, rows):
    scores = read_csv(pilot / model / "efficientnet_b0" / f"{split}_predictions.csv")
    lookup = {row["key"]: row for row in scores}
    if len(scores) != len(lookup) or set(lookup) != {row["key"] for row in rows}:
        raise ValueError(f"{model} {split} predictions differ from the frozen cohort")
    for row in rows:
        score = lookup[row["key"]]
        if not eligible(score) or any(score[name] != row[name] for name in ("split", "expert_code", "parent_id")):
            raise ValueError(f"Score metadata differs for {model} {row['key']}")
    result = np.array([[float(lookup[row["key"]][name]) for name in SCORE_COLUMNS] for row in rows])
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1):
        raise ValueError(f"Invalid class scores for {model}")
    return result


def frozen_manifest(pilot):
    manifest_path = pilot / "manifest.csv"
    rows = read_csv(manifest_path)
    if len({row["key"] for row in rows}) != len(rows) or not all(eligible(row) for row in rows):
        raise ValueError("Expected unique original NON_LINEAR candidates")
    return rows, sha256(manifest_path.read_bytes()).hexdigest()


def write_predictions(path, rows, scores, cutoffs, folds=None):
    predicted = scores.argmax(axis=1)
    results = []
    for i, row in enumerate(rows):
        record = {field: row[field] for field in ("key", "parent_id", "sample", "split", "expert_code",
                                                   "original_prediction", "roi_name")}
        if folds is not None:
            record["fold"] = int(folds[i])
        record["predicted_code"] = int(predicted[i]) + 1
        record.update(zip(SCORE_COLUMNS, map(float, scores[i])))
        for target in TARGETS:
            cutoff = cutoffs[str(target)]
            record[f"flag_{round(target * 100)}"] = bool(scores[i, NOT_REAL] > cutoff[i])
        results.append(record)
    write_rows(path, results)


def fixed_arrays(cutoffs, count):
    return {target: np.full(count, cutoff) for target, cutoff in cutoffs.items()}


def fit_arm(arm, out, rows, fields, matrix, labels, label_mapping, outer, inner, fold_ids):
    columns = [i for i, name in enumerate(fields) if arm == "combined" or name.startswith(arm + "_")]
    selected = matrix[:, columns]
    names = [fields[i] for i in columns]
    probability = np.full((len(rows), 8), np.nan)
    cutoff_arrays = fixed_arrays({str(target): np.nan for target in TARGETS}, len(rows))
    outer_cutoffs = []
    for fold, ((train, valid), (_, partitions)) in enumerate(zip(outer, inner)):
        inner_probability = np.full((len(train), 8), np.nan)
        for inner_train, inner_valid in partitions:
            model = train_model(selected[train[inner_train]], labels[train[inner_train]], MODEL_PARAMS)
            inner_probability[inner_valid] = model.predict_proba(selected[train[inner_valid]])
        if not np.isfinite(inner_probability).all():
            raise ValueError(f"{arm} did not yield complete calibration scores")
        cutoffs = protection_cutoffs(labels[train], inner_probability)
        outer_cutoffs.append(cutoffs)
        model = train_model(selected[train], labels[train], MODEL_PARAMS)
        probability[valid] = model.predict_proba(selected[valid])
        for target, cutoff in cutoffs.items():
            cutoff_arrays[target][valid] = cutoff
        print(f"{arm}: completed outer TIFF fold {fold + 1}/{len(outer)}", flush=True)
    if not np.isfinite(probability).all() or any(not np.isfinite(a).all() for a in cutoff_arrays.values()):
        raise ValueError(f"{arm} did not yield complete held-out scores and cutoffs")
    write_predictions(out / f"development_{arm}_predictions.csv", rows, probability, cutoff_arrays, fold_ids)
    cutoffs = protection_cutoffs(labels, probability)
    model = train_model(selected, labels, MODEL_PARAMS)
    joblib.dump({"model": model, "features": names, "cutoffs": cutoffs, "arm": arm, "labels": label_mapping},
                out / f"{arm}.joblib", compress=3)
    return {"features": names, "outer_cutoffs": outer_cutoffs, "final_cutoffs": cutoffs}


def fit(pilot, features, out):
    manifest, manifest_hash = frozen_manifest(pilot)
    rows, fields, matrix = load_features(features, manifest, {"train", "validation"})
    labels, parents = target_arrays(rows)
    outer_seed, outer = grouped_partitions(labels, parents, 5, SEED)
    inner = [grouped_partitions(labels[train], parents[train], 3, SEED + 100 * (fold + 1))
             for fold, (train, _) in enumerate(outer)]
    fold_ids = np.full(len(rows), -1)
    for fold, (_, valid) in enumerate(outer):
        fold_ids[valid] = fold
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "development_folds.csv", [
        {"outer_fold": fold, "parent_id": p, "candidates": int(np.sum(parents == p))}
        for fold in range(len(outer)) for p in sorted(set(parents[fold_ids == fold]))
    ])
    fold_counts = [{"fold": fold, "tiffs": len(set(parents[valid])),
                    **{f"code_{i + 1}": int(np.sum(labels[valid] == i)) for i in range(8)}}
                   for fold, (_, valid) in enumerate(outer)]
    write_rows(out / "development_fold_counts.csv", fold_counts)
    inner_roles = []
    for fold, ((train, _), (_, partitions)) in enumerate(zip(outer, inner)):
        for inner_fold, (_, valid) in enumerate(partitions):
            inner_roles.extend({"outer_fold": fold, "inner_calibration_fold": inner_fold, "parent_id": p}
                               for p in sorted(set(parents[train[valid]])))
    write_rows(out / "inner_calibration_folds.csv", inner_roles)

    frozen = {"manifest_sha256": manifest_hash, "outer_seed": outer_seed,
              "inner_seeds": [seed for seed, _ in inner], "model_params": MODEL_PARAMS,
              "targets": list(TARGETS), "feature_arms": {}, "blend_weights": [.5, .5]}
    label_mapping = json.loads((pilot / "label_mapping.json").read_text(encoding="utf-8"))
    print(f"Fitting {len(rows)} candidates from {len(set(parents))} TIFFs across five outer folds", flush=True)
    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        jobs = {arm: pool.submit(fit_arm, arm, out, rows, fields, matrix, labels, label_mapping,
                                 outer, inner, fold_ids) for arm in ARMS}
        frozen["feature_arms"] = {arm: job.result() for arm, job in jobs.items()}

    validation = [row for row in manifest if row["split"] == "validation"]
    val_labels, _ = target_arrays(validation)
    multiscale = saved_scores(pilot, "multiscale_ablation", "validation", validation)
    mask = saved_scores(pilot, "mask_only", "validation", validation)
    for name, scores in (("saved_multiscale", multiscale), ("saved_mask", mask),
                         ("saved_blend", (multiscale + mask) / 2)):
        cutoffs = protection_cutoffs(val_labels, scores)
        frozen[name] = cutoffs
        write_predictions(out / f"original_validation_{name}_predictions.csv", validation, scores,
                          fixed_arrays(cutoffs, len(validation)))
    write_json(out / "frozen_experiment.json", frozen)
    print("Frozen models and cutoffs for historical scoring", flush=True)


def score_historical(pilot, features, out):
    manifest, manifest_hash = frozen_manifest(pilot)
    frozen = json.loads((out / "frozen_experiment.json").read_text(encoding="utf-8"))
    if frozen["manifest_sha256"] != manifest_hash:
        raise ValueError("The study manifest has changed since training")
    rows, fields, matrix = load_features(features, manifest, {"test"})
    for arm in ARMS:
        artifact = joblib.load(out / f"{arm}.joblib")
        selected = matrix[:, [fields.index(name) for name in artifact["features"]]]
        probability = artifact["model"].predict_proba(selected)
        write_predictions(out / f"historical_{arm}_predictions.csv", rows, probability,
                          fixed_arrays(artifact["cutoffs"], len(rows)))
    multiscale = saved_scores(pilot, "multiscale_ablation", "test", rows)
    mask = saved_scores(pilot, "mask_only", "test", rows)
    for name, scores in (("saved_multiscale", multiscale), ("saved_mask", mask),
                         ("saved_blend", (multiscale + mask) / 2)):
        write_predictions(out / f"historical_{name}_predictions.csv", rows, scores,
                          fixed_arrays(frozen[name], len(rows)))


def metrics(out, names):
    summary, classes, screening, bubble_review, confusions = [], [], [], [], []
    for cohort, arms in names.items():
        for arm in arms:
            rows = read_csv(out / f"{cohort}_{arm}_predictions.csv")
            labels, parents = target_arrays(rows)
            scores = np.array([[float(row[name]) for name in SCORE_COLUMNS] for row in rows])
            predicted = scores.argmax(axis=1)
            precision, recall, f1, support = precision_recall_fscore_support(
                labels, predicted, labels=list(range(8)), zero_division=0)
            summary.append({"cohort": cohort, "model": arm, "candidates": len(labels),
                            "tiffs": len(set(parents)), "accuracy": float(np.mean(labels == predicted)),
                            "macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
                            "not_real_auc": roc_auc_score(labels == NOT_REAL, scores[:, NOT_REAL]),
                            "not_real_ap": average_precision_score(labels == NOT_REAL, scores[:, NOT_REAL]),
                            "bubble_ap": average_precision_score(labels == BUBBLE, scores[:, BUBBLE])})
            for code in range(8):
                group = labels == code
                classes.append({"cohort": cohort, "model": arm, "code": code + 1, "support": support[code],
                                "correct": int(np.sum(predicted[group] == code)),
                                "predicted": int(np.sum(predicted == code)), "precision": precision[code],
                                "recall": recall[code], "f1": f1[code]})
                for prediction in range(8):
                    confusions.append({"cohort": cohort, "model": arm, "expert_code": code + 1,
                                       "predicted_code": prediction + 1,
                                       "count": int(np.sum(predicted[group] == prediction))})
            for target in TARGETS:
                flagged = np.array([row[f"flag_{round(target * 100)}"] == "True" for row in rows])
                not_real = labels == NOT_REAL
                screening.append({"cohort": cohort, "model": arm, "target_retention": target,
                                  "not_real_flagged": int(np.sum(flagged & not_real)),
                                  "not_real_total": int(np.sum(not_real)),
                                  "others_flagged": int(np.sum(flagged & ~not_real)),
                                  "others_total": int(np.sum(~not_real)),
                                  "others_retained_fraction": float(np.mean(~flagged[~not_real])),
                                  **{f"code_{code + 1}_flagged": int(np.sum(flagged & (labels == code)))
                                     for code in range(1, 8)}})
            ranking = np.lexsort((np.array([row["key"] for row in rows]), -scores[:, BUBBLE]))
            for fraction in (.01, .025, .05):
                budget = int(np.ceil(fraction * len(rows)))
                hits = int(np.sum(labels[ranking[:budget]] == BUBBLE))
                bubble_review.append({"cohort": cohort, "model": arm, "queue_fraction": fraction,
                                      "queue_size": budget, "bubble_hits": hits,
                                      "bubble_total": int(np.sum(labels == BUBBLE)), "precision": hits / budget})
    for filename, rows in (("summary", summary), ("per_class", classes), ("not_real_screening", screening),
                           ("bubble_review", bubble_review), ("confusions", confusions)):
        write_rows(out / f"{filename}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "historical", "metrics"))
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.step == "fit":
            fit(args.pilot, args.features, args.out)
        elif args.step == "historical":
            score_historical(args.pilot, args.features, args.out)
        else:
            saved = ("saved_multiscale", "saved_mask", "saved_blend")
            metrics(args.out, {"development": ARMS, "original_validation": saved, "historical": ARMS + saved})
