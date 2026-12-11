"""Compare fixed previous blends and v2 recipes on identical whole-sample splits."""

import argparse
from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .binary_data import Cohort, SEED, fit_sample, leave_sample_out, write_scores
from .binary_refine_fit import fit_boost, head_scores, load_embeddings
from .binary_refine_results import OLD_MEMBERS, fused, load_json
from .binary_results import counts, cutoff, load_score_file
from .binary_study import fit_estimator
from .inputs import write_json, write_rows
from .v2_benchmark import matrices
from .v2_explore_compare import load_context, ranked, route_scores


ORIGINALS = ("ensemble_1962", "ensemble_1068", "ensemble_0656", "ensemble_0807", "ensemble_0883",
             "original_three_input")
GPU_SCORES = {"multiscale": OLD_MEMBERS["multiscale"], "mask": OLD_MEMBERS["mask"],
              **{name: name for name in ("mask_ft_inverse", "mask_ft_focal_rot", "multiscale_ft_subtype")}}
HEADS = {"multiscale_head_00": "natural", "multiscale_head_05": "sqrt"}
V2_MODELS = ("ours_graph", "ours_graph__cnn20__route010", "v2_refit", "v2_sample_weighted",
             "v2_refit__cnn20__route010", "compact_graph__cnn20__route025")
THRESHOLDS = ("100", "100_margin", "99.5", "99")


def folds(cohort):
    for sample, partitions in leave_sample_out(cohort):
        split = copy(cohort)
        split.indices = dict(zip(("train", "validation", "test"), partitions, strict=True))
        yield sample, split


def fit_features(data, previous, work, cohort):
    matrix = matrices(data, previous, cohort)
    setting = load_json(data / "classification-binary-refinement" / "boost_search_plan.json")["trials"]
    recipes = {"boost_15": ("ours_graph_gray", "boost_15"), "boost_55": ("ours_graph_gray", "boost_55"),
               "v2_gray_boost_55": ("v2_graph_gray", "boost_55")}
    for sample, split in folds(cohort):
        train = split.indices["train"]
        calls = {}
        with threadpool_limits(limits=3):
            x = matrix["ours_graph_gray"]
            baseline, _ = fit_estimator(("histgb", "combined", "oversample"), x[train], split.codes[train],
                                        split.y[train], SEED)
            calls["boost"] = (x, baseline)
            for name, (field, ref) in recipes.items():
                x, spec = matrix[field], setting[ref]
                model = fit_boost(x[train], split.codes[train], split.y[train], spec["balance"], spec["settings"], SEED)
                calls[name] = (x, model)
            for name, (x, estimator) in calls.items():
                for part in ("validation", "test"):
                    write_scores(work / sample, name, part, split, estimator.predict_proba(x[split.indices[part]])[:, 1])
        print(f"{sample} | refit {len(calls)} graph and grayscale learners", flush=True)


def fit_heads(work, cohort):
    for sample, split in folds(cohort):
        context = work / sample
        train, source = load_embeddings(context, "multiscale", "train", split)
        valid_test = [load_embeddings(context, "multiscale", part, split) for part in ("validation", "test")]
        if any(fingerprint != source for _, fingerprint in valid_test):
            raise ValueError(f"Different EfficientNet weights in {sample}")
        with threadpool_limits(limits=3):
            x = train.reshape(-1, train.shape[2])
            scaler = StandardScaler().fit(x)
            x = scaler.transform(x)
            y = np.repeat(split.y[split.indices["train"]], train.shape[1])
            for name, balance in HEADS.items():
                _, weights = fit_sample(split.codes[split.indices["train"]], balance, np.random.default_rng(SEED))
                model = LogisticRegression(C=.0001, max_iter=500, tol=.0001).fit(
                    x, y, sample_weight=np.repeat(weights, train.shape[1]))
                for part, (embeddings, _) in zip(("validation", "test"), valid_test, strict=True):
                    matrix = scaler.transform(embeddings.reshape(-1, embeddings.shape[2]))
                    write_scores(context, name, part, split, head_scores(model, matrix, embeddings.shape[:2]))
        print(f"{sample} | refit both multiscale readouts", flush=True)


def evaluate(data, previous, exploration, work, deliver, cohort):
    old = load_json(data / "classification-binary-refinement" / "locked_refinement.json")["recipes"]
    recipes = {name: old[name] for name in ORIGINALS}
    recipe = recipes["ensemble_1962"]
    recipes["ensemble_1962_v2_swap"] = {**recipe, "members": ["v2_gray_boost_55", *recipe["members"][1:]]}
    compare = load_json(exploration / "locked_exploration.json")
    if compare["manifest_sha256"] != cohort.digest:
        raise ValueError("The exploration and matched holdout manifest differ")
    rows, totals, locked = [], defaultdict(dict), {}
    for sample, split in folds(cohort):
        parts = ("validation", "test")
        validation, test = (split.indices[part] for part in parts)
        known = {**GPU_SCORES, **{m: m for m in (*HEADS, "boost", "boost_15", "boost_55", "v2_gray_boost_55")}}
        inputs = [{name: load_score_file(work / sample / folder / f"{part}.npz", split, part)
                   for name, folder in known.items()} for part in parts]
        rank_values = {name: tuple(fused(inputs[0], scored, plan) for scored in inputs) for name, plan in recipes.items()}
        cnn_candidates = {name: len(test) for name in recipes}
        for name in ("multiscale", "multiscale_ft_subtype", "multiscale_head_05", "boost_55"):
            rank_values[name] = tuple(scored[name] for scored in inputs)
            cnn_candidates[name] = 0 if name == "boost_55" else len(test)
        context = tuple(split.indices[part] for part in ("train", *parts))
        graphs, cnns = load_context(sample, context, data, previous, exploration, cohort)
        reference = ranked(graphs, cnns, np.arange(len(validation)), np.arange(len(test)))
        for name in V2_MODELS:
            rank_values[name], masks = route_scores(compare["plans"][name], *reference)
            cnn_candidates[name] = int(masks[1].sum())
        locked[sample] = {}
        for name, (val_scores, test_scores) in rank_values.items():
            locked[sample][name] = {}
            for policy in THRESHOLDS:
                boundary = cutoff(val_scores, split.y[validation], policy)
                if name in V2_MODELS and policy in ("100", "100_margin"):
                    if boundary != compare["contexts"][sample]["cutoffs"][name][policy]:
                        raise ValueError(f"Earlier v2 cutoff differs for {sample} / {name}")
                valid_counts = counts(split.codes[validation], val_scores > boundary)
                if policy.startswith("100") and valid_counts["protected_flagged"]:
                    raise ValueError(f"Protected validation candidate crossed cutoff for {sample} / {name}")
                tally = counts(split.codes[test], test_scores > boundary)
                tally.update({"cnn_candidates": cnn_candidates[name], "candidates": len(test)})
                locked[sample][name][policy] = boundary
                rows.append({"sample": sample, "model": name, "policy": policy, "cutoff": boundary,
                             "validation_protected_kept": valid_counts["protected_total"] - valid_counts["protected_flagged"],
                             "validation_protected_total": valid_counts["protected_total"], **tally})
                pooled = totals[name, policy]
                for k, v in tally.items():
                    pooled[k] = pooled.get(k, 0) + v
    deliver.mkdir(parents=True, exist_ok=True)
    write_rows(deliver / "by_sample.csv", rows)
    write_rows(deliver / "pooled.csv", ({"model": name, "policy": policy, **tally}
                                     for (name, policy), tally in totals.items()))
    write_json(deliver / "matched_cutoffs.json", {"manifest_sha256": cohort.digest, "recipes": recipes, "cutoffs": locked})
    print(f"Wrote {len(rows)} matched comparison rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("graphs", "heads", "assess"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/dna2graph-matched-holdouts"))
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-matched-holdouts"))
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    previous = args.data / "dna2graph-v2-comparison"
    exploration = args.data / "dna2graph-v2-exploration"
    if args.stage == "graphs":
        fit_features(args.data, previous, args.out, cohort)
    elif args.stage == "heads":
        fit_heads(args.out, cohort)
    else:
        evaluate(args.data, previous, exploration, args.out, args.deliver, cohort)


if __name__ == "__main__":
    main()
