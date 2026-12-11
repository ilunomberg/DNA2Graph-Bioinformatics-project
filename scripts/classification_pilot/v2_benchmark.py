"""Compare shipped and refitted graph classifiers on matching candidates and whole-sample holdouts."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .binary_data import Cohort, SEED, fit_sample, leave_sample_out
from .binary_refine_results import load_json, read_scores
from .binary_results import counts, cutoff, grouped_uncertainty, paired_deltas, percentile, validation_folds
from .binary_study import feature_inputs
from .inputs import write_json, write_rows
from .v2_benchmark_inputs import checked_embeddings


GRAPH_MODELS = ("ours_graph", "v2_refit", "v2_settings_refit", "combined_graph", "ours_graph_gray", "v2_graph_gray")
HGB = {"learning_rate": .07, "max_iter": 220, "max_leaf_nodes": 19, "min_samples_leaf": 15, "l2_regularization": 2.}
LABELS = {"retain_all": "Retain all", "v2_shipped": "Federico v2 shipped", "ours_graph": "Our graph features",
          "v2_refit": "v2 features, matched learner", "v2_settings_refit": "v2 features, v2 tree settings",
          "combined_graph": "Both graph feature sets", "ours_graph_gray": "Our graph + grayscale features",
          "v2_graph_gray": "v2 graph + our grayscale features", "existing_boost": "Boosting branch of Blend 1962",
          "blend_1962": "Blend 1962", "shipped_plus_cnns": "v2 shipped + two EfficientNets",
          "refit_plus_cnns": "v2 features refit + two EfficientNets", "both_plus_cnns": "Both graph feature sets + two EfficientNets",
          "resnet18": "ResNet18 from other samples", "ours_plus_resnet": "Our graph + ResNet18",
          "v2_plus_resnet": "v2 features refit + ResNet18", "both_plus_resnet": "Both graph feature sets + ResNet18",
          "shipped_plus_resnet": "v2 shipped + ResNet18"}


def contexts(cohort):
    yield "historical", tuple(cohort.indices[s] for s in ("train", "validation", "test"))
    yield from leave_sample_out(cohort)


def matrices(data, out, cohort):
    folder = data / "classification-graph-staging"
    fields, development = feature_inputs(cohort, folder, "train")
    test_fields, historical = feature_inputs(cohort, folder, "test")
    if fields != test_fields:
        raise ValueError("Graph feature schemas do not match across partitions")
    matrix = np.empty((len(cohort.rows), len(fields)), dtype=np.float32)
    for split, values in (development | historical).items():
        matrix[cohort.indices[split]] = values
    old_graph = matrix[:, [name.startswith("graph_") for name in fields]]
    gray = matrix[:, [name.startswith("gray_") for name in fields]]
    v2, gate = checked_embeddings(out, cohort)
    if not gate.all():
        raise ValueError("The replay benchmark expects all archived nonlinear candidates to pass the v2 topology gate")
    v2 = v2.astype(np.float32)
    return {"ours_graph": old_graph, "v2_refit": v2, "v2_settings_refit": v2,
            "combined_graph": np.column_stack((old_graph, v2)), "ours_graph_gray": matrix,
            "v2_graph_gray": np.column_stack((v2, gray))}


def fit_graphs(data, out, cohort):
    feature_sets = matrices(data, out, cohort)
    metadata = load_json(out / "v2_model_provenance.json")
    v2_settings = {key.removeprefix("model__"): value for key, value in metadata["artifacts"]["best_params"].items()}
    report = []
    with threadpool_limits(limits=3):
        for context, (train, validation, test) in contexts(cohort):
            folder = out / context
            folder.mkdir(exist_ok=True)
            sampled, weight = fit_sample(cohort.codes[train], "sqrt", np.random.default_rng(SEED))
            for name in GRAPH_MODELS:
                path = folder / f"{name}.npz"
                if path.exists() and path.with_suffix(".json").exists():
                    report.append(load_json(path.with_suffix(".json")))
                    continue
                x = feature_sets[name]
                params = v2_settings if name == "v2_settings_refit" else HGB
                started = time.perf_counter()
                model = HistGradientBoostingClassifier(**params, early_stopping=False, random_state=SEED)
                model.fit(x[train[sampled]], cohort.y[train[sampled]], sample_weight=weight[sampled])
                fit_seconds = time.perf_counter() - started
                with threadpool_limits(limits=1):
                    validation_scores = model.predict_proba(x[validation])[:, 1]
                    durations = []
                    for _ in range(3):
                        started = time.perf_counter()
                        test_scores = model.predict_proba(x[test])[:, 1]
                        durations.append(time.perf_counter() - started)
                np.savez(path, validation=validation_scores, test=test_scores, validation_idx=validation,
                         test_idx=test, manifest_sha256=cohort.digest)
                joblib.dump(model, folder / f"{name}.joblib", compress=3)
                log = {"context": context, "model": name, "features": x.shape[1], "train_candidates": len(train),
                       "calibration_candidates": len(validation), "test_candidates": len(test), "balance": "sqrt",
                       "fit_seconds": fit_seconds, "single_thread_prediction_median_seconds": float(np.median(durations)),
                       **params}
                write_json(path.with_suffix(".json"), log)
                report.append(log)
                print(f"Fitted {context} {name} ({x.shape[1]} columns)", flush=True)
    write_rows(out / "graph_fit_times.csv", report)


def load_local(path, validation, test, cohort):
    with np.load(path, allow_pickle=False) as score:
        if (score["manifest_sha256"].item() != cohort.digest or not np.array_equal(score["validation_idx"], validation)
                or not np.array_equal(score["test_idx"], test)):
            raise ValueError(f"Candidate order differs in {path}")
        scores = tuple(score[k] for k in ("validation", "test"))
    for s, cohort_indices in zip(scores, (validation, test), strict=True):
        if s.shape != (len(cohort_indices),) or not np.isfinite(s).all():
            raise ValueError(f"Scores do not match cohort in {path}")
    return scores


def fusion_scores(components, recipes):
    """Use the calibration CDF for each input before averaging their percentile ranks."""
    out = dict(components)
    for name, (weights, *members) in recipes.items():
        ranked = [np.array([percentile(components[m][0], components[m][k]) for m in members]) for k in (0, 1)]
        out[name] = tuple(np.average(values, axis=0, weights=weights) for values in ranked)
    return out


def get_scores(context, validation, test, data, out, cohort, clean):
    parts = {model: load_local(out / context / f"{model}.npz", validation, test, cohort) for model in GRAPH_MODELS}
    parts["v2_shipped"] = (1 - clean[validation], 1 - clean[test])
    parts["retain_all"] = (np.zeros(len(validation)), np.zeros(len(test)))
    if context == "historical":
        previous = data / "classification-binary-staging"
        refine = data / "classification-binary-refinement"
        file = load_json(refine / "locked_refinement.json")
        reference = read_scores(data, previous, refine, cohort, "validation", file)
        historical = read_scores(data, previous, refine, cohort, "test", file)
        parts["existing_boost"] = (reference["boost_55"], historical["boost_55"])
        for name in ("multiscale", "mask_ft_inverse"):
            parts[name] = (reference[name], historical[name])
        recipes = {name: ((3, 1, 1), model, "multiscale", "mask_ft_inverse") for name, model in
                   (("blend_1962", "existing_boost"), ("shipped_plus_cnns", "v2_shipped"),
                    ("refit_plus_cnns", "v2_refit"), ("both_plus_cnns", "combined_graph"))}
    else:
        parts["resnet18"] = load_local(out / f"held_{context}_resnet.npz", validation, test, cohort)
        recipes = {name: ((.60, .40), model, "resnet18") for name, model in
                   (("ours_plus_resnet", "ours_graph"), ("v2_plus_resnet", "v2_refit"),
                    ("both_plus_resnet", "combined_graph"), ("shipped_plus_resnet", "v2_shipped"))}
    return parts, recipes


def policy_flags(scores, y, clean, threshold, policy):
    if policy == "shipped":
        return clean < threshold, 1 - threshold
    boundary = cutoff(scores[0], y, policy)
    return scores[1] > boundary, boundary


def grouped_validation(components, recipes, codes, y, parents, clean, threshold):
    _, folds, _ = validation_folds(y, parents)
    decisions = {}
    for cal, held in folds:
        local = {name: (scores[0][cal], scores[0][held]) for name, scores in components.items()}
        for model, scores in fusion_scores(local, recipes).items():
            if model not in LABELS:
                continue
            for policy in (("100", "99", "shipped") if model == "v2_shipped" else ("100", "99")):
                flags, _ = policy_flags(scores, y[cal], clean[held], threshold, policy)
                out = decisions.setdefault((model, policy), np.zeros(len(y), dtype=bool))
                out[held] = flags
    return {key: counts(codes, flags) for key, flags in decisions.items()}


def experiment(data, out, deliver, cohort):
    with np.load(out / "v2_shipped_scores.npz", allow_pickle=False) as saved:
        if saved["manifest_sha256"].item() != cohort.digest or not saved["eligible"].all():
            raise ValueError("Supplied model scores differ from compared cohort")
        clean = saved["clean_score"]
    threshold = load_json(out / "v2_model_provenance.json")["artifacts"]["threshold"]
    sample_names = np.array([row["sample"] for row in cohort.rows])
    tests, sample_tests, label_tests, deltas = [], [], [], []
    expert_names = np.array([row["expert_label"] for row in cohort.rows])
    for context, (train, validation, test) in contexts(cohort):
        components, recipes = get_scores(context, validation, test, data, out, cohort, clean)
        valid = grouped_validation(components, recipes, cohort.codes[validation], cohort.y[validation],
                                   cohort.parents[validation], clean[validation], threshold)
        all_scores = fusion_scores(components, recipes)
        if context == "historical":
            frozen = load_json(data / "classification-binary-refinement" / "locked_refinement.json")
            baseline_score = all_scores["blend_1962"]
            if cutoff(baseline_score[0], cohort.y[validation], "100") != frozen["cutoffs"]["ensemble_1962"]:
                raise ValueError("The frozen Blend 1962 cutoff did not reproduce")
            base_flag = baseline_score[1] > frozen["cutoffs"]["ensemble_1962"]
            baseline_counts = counts(cohort.codes[test], base_flag)
            grouped = valid["blend_1962", "100"]
            if (baseline_counts["not_real_flagged"], baseline_counts["protected_flagged"],
                    grouped["not_real_flagged"], grouped["protected_flagged"]) != (539, 0, 526, 0):
                raise ValueError("The frozen Blend 1962 result did not reproduce")
        else:
            base_flag, _ = policy_flags(components["ours_graph"], cohort.y[validation], None, None, "100")
        groups, parent_ids = np.unique(cohort.parents[test], return_inverse=True)
        boot = np.random.default_rng(SEED).multinomial(len(groups), [1 / len(groups)] * len(groups), size=4000)
        for model, scores in all_scores.items():
            if model not in LABELS:
                continue
            for policy in (("shipped", "100", "99") if model == "v2_shipped" else ("100", "99")):
                flags, boundary = policy_flags(scores, cohort.y[validation], clean[test], threshold, policy)
                row = {"context": context, "model": model, "label": LABELS[model], "policy": policy}
                result = counts(cohort.codes[test], flags)
                calibrated = (clean[validation] < threshold) if policy == "shipped" else (scores[0] > boundary)
                validation_count = counts(cohort.codes[validation], calibrated)
                grouped = valid.get((model, policy), {})
                descriptive = counts(cohort.codes[test], scores[1] > cutoff(scores[1], cohort.y[test], "100"))
                tests.append({**row, "train_candidates": len(train) if model != "v2_shipped" else "unknown",
                              "calibration_tiffs": len(set(cohort.parents[validation])), "test_tiffs": len(groups), "cutoff": boundary,
                              "validation_protected_flagged": validation_count["protected_flagged"],
                              "validation_protected_total": validation_count["protected_total"],
                              **{f"grouped_val_{k}": v for k, v in grouped.items()}, **result,
                              "not_real_auc": roc_auc_score(cohort.y[test], scores[1]),
                              "not_real_partial_auc_1pct": roc_auc_score(cohort.y[test], scores[1], max_fpr=.01),
                              "descriptive_test_not_real_flags_at_zero_protected_flags": descriptive["not_real_flagged"],
                              **grouped_uncertainty(cohort.codes[test], flags, parent_ids, boot)})
                if policy == "100":
                    deltas.append({**row, "reference": "blend_1962" if context == "historical" else "ours_graph",
                                   **paired_deltas(cohort.codes[test], flags, base_flag, parent_ids, boot)})
                for sample in sorted(set(sample_names[test])):
                    mask = sample_names[test] == sample
                    sample_tests.append({**row, "sample": sample, **counts(cohort.codes[test][mask], flags[mask])})
                for label in sorted(set(expert_names[test])):
                    mask = expert_names[test] == label
                    label_tests.append({**row, "expert_label": label, "candidates": int(mask.sum()),
                                        "flagged": int(flags[mask].sum())})
    deliver.mkdir(parents=True, exist_ok=True)
    pooled = defaultdict(dict)
    count_columns = [column for column in tests[0] if column.endswith(("_total", "_flagged")) and
                     not column.startswith(("validation_", "grouped_val_")) and "_tiffs_" not in column]
    for row in tests:
        if row["context"] != "historical":
            key = row["model"], row["label"], row["policy"]
            bucket = pooled[key]
            for column in count_columns:
                bucket[column] = bucket.get(column, 0) + row[column]
    write_rows(deliver / "comparison.csv", tests)
    write_rows(deliver / "comparison_by_sample.csv", sample_tests)
    write_rows(deliver / "comparison_by_label.csv", label_tests)
    write_rows(deliver / "sample_holdout_totals.csv", ({"model": model, "label": label, "policy": policy, **values}
               for (model, label, policy), values in pooled.items()))
    write_rows(deliver / "paired_deltas_100.csv", deltas)
    for name in ("v2_model_provenance.json", "v2_feature_provenance.json", "cnn_timing.json", "graph_fit_times.csv",
                 "graph_feature_timing.json"):
        if (out / name).is_file():
            (deliver / name).write_bytes((out / name).read_bytes())
    print(f"Wrote {len(tests)} classifier and threshold comparisons.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "assess"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-v2-comparison"))
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    if args.stage == "fit":
        fit_graphs(args.data, args.out, cohort)
    else:
        experiment(args.data, args.out, args.deliver, cohort)


if __name__ == "__main__":
    main()
