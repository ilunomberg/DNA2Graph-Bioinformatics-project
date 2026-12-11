"""Lock graph and selective-CNN rules in validation and compare held-out performance."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .binary_data import Cohort
from .binary_refine_results import load_json
from .binary_results import counts, cutoff, percentile, protection_first, scores_fingerprint, validation_folds
from .inputs import write_json, write_rows
from .v2_benchmark import get_scores, load_local
from .v2_explore_data import contexts
from .v2_explore_tabular import TABULAR


GNN = ("walk_set", "walk_gnn", "walk_gnn_relative")
PRIOR = ("ours_graph", "v2_refit", "v2_settings_refit", "combined_graph", "ours_graph_gray", "v2_graph_gray")
GRAPH_ONLY = tuple(name for name in (*PRIOR, *TABULAR, *GNN) if name not in ("ours_graph_gray", "v2_graph_gray"))
CNN_WEIGHTS = (.20, .40, .60)
BUDGETS = (.10, .25, .50, 1.)
POLICIES = ("100", "100_margin")


def definitions():
    result = {name: {"kind": "graph" if name in GRAPH_ONLY else "graph_grayscale", "graph_model": name, "budget": 0., "cnn_weight": 0.}
              for name in (*PRIOR, *TABULAR, *GNN)}
    result["cnn_only"] = {"kind": "cnn", "budget": 1., "cnn_weight": 1.}
    for model, weight, budget in product(GRAPH_ONLY, CNN_WEIGHTS, BUDGETS):
        kind = "full" if budget == 1. else "gated"
        name = f"{model}__cnn{int(round(100*weight)):02d}__route{int(100*budget):03d}"
        result[name] = {"kind": kind, "graph_model": model, "budget": budget, "cnn_weight": weight}
    return result


def load_context(context, partitions, data, previous, work, cohort):
    _, validation, test = partitions
    with np.load(previous / "v2_shipped_scores.npz", allow_pickle=False) as rec:
        clean = rec["clean_score"]
    prior, _ = get_scores(context, validation, test, data, previous, cohort, clean)
    parts = {model: prior[model] for model in PRIOR}
    for model in (*TABULAR, *GNN):
        parts[model] = load_local(work / context / f"{model}.npz", validation, test, cohort)
    cnn_names = ("multiscale", "mask_ft_inverse") if context == "historical" else ("resnet18",)
    images = [prior[name] for name in cnn_names]
    return parts, images


def ranked(parts, images, cal, held):
    graph_parts = {name: (p[0][cal], p[1][held]) for name, p in parts.items()}
    cnn_parts = [(p[0][cal], p[1][held]) for p in images]
    graph_ranks = {name: (percentile(a, a), percentile(a, b)) for name, (a, b) in graph_parts.items()}
    cnn = tuple(np.mean([percentile(values[0], values[k]) for values in cnn_parts], axis=0)
                for k in (0, 1))
    return graph_parts, graph_ranks, cnn


def route_scores(plan, raw_graph, rank_graph, cnn):
    kind, budget = plan["kind"], plan["budget"]
    if kind == "cnn":
        return cnn, tuple(np.ones(len(x), dtype=bool) for x in cnn)
    graph = plan["graph_model"]
    if kind in ("graph", "graph_grayscale"):
        values = raw_graph[graph]
        return values, tuple(np.zeros(len(x), dtype=bool) for x in values)
    g = rank_graph[graph]
    selected = tuple(x >= 1 - budget for x in g)
    weight = plan["cnn_weight"]
    mixed = tuple(np.where(mask, (1 - weight)*a + weight*b, 0.)
                  for mask, a, b in zip(selected, g, cnn, strict=True))
    return mixed, selected


def grouped_validation(parts, cnn, y, codes, parent_ids, plans):
    _, folds, _ = validation_folds(y, parent_ids)
    maps = [ranked({name: (s[0], s[0]) for name, s in parts.items()}, [(s[0], s[0]) for s in cnn], cal, held)
            for cal, held in folds]
    rows = []
    for name, plan in plans.items():
        flags = {policy: np.zeros(len(y), dtype=bool) for policy in POLICIES}
        routed = np.zeros(len(y), dtype=bool)
        for (cal, held), score_map in zip(folds, maps, strict=True):
            vals, routing = route_scores(plan, *score_map)
            for policy in POLICIES:
                flags[policy][held] = vals[1] > cutoff(vals[0], y[cal], policy)
            routed[held] = routing[1]
        for policy, active in flags.items():
            rows.append({"model": name, "policy": policy, **plan, **counts(codes, active),
                         "cnn_calls": int(routed.sum()), "candidates": len(y)})
    return rows


def selection(rows):
    result = {}
    for kind in ("graph", "full", "gated"):
        pool = [r for r in rows if r["kind"] == kind and r["policy"] == "100" and r["not_real_flagged"] > 0]
        result[kind] = min(pool, key=lambda x: (*protection_first(x)[:3], x["cnn_calls"], x["model"]))["model"]
    return result


def lock(data, previous, work, deliver, cohort):
    plans = definitions()
    contexts_record, calibration_rows = {}, []
    for name, partitions in contexts(cohort):
        _, val_idx, _ = partitions
        components, cnn = load_context(name, partitions, data, previous, work, cohort)
        validation = grouped_validation(components, cnn, cohort.y[val_idx], cohort.codes[val_idx],
                                        cohort.parents[val_idx], plans)
        chosen = selection(validation)
        map_ = ranked(components, cnn, np.arange(len(val_idx)), np.arange(0))
        boundaries = {}
        for model, plan in plans.items():
            res, routed = route_scores(plan, *map_)
            boundaries[model] = {policy: cutoff(res[0], cohort.y[val_idx], policy) for policy in POLICIES}
            if any(np.any((res[0] > t) & (cohort.y[val_idx] == 0)) for t in boundaries[model].values()):
                raise ValueError(f"Calibration protection failed for {model}")
        fingerprint = scores_fingerprint({**{model: score[0] for model, score in components.items()},
                                         **{f"cnn_{i}": s[0] for i, s in enumerate(cnn)}})
        contexts_record[name] = {"selected_before_evaluation": chosen, "cutoffs": boundaries, "validation_sha256": fingerprint}
        calibration_rows.extend({"context": name, **r} for r in validation)
        print(f"Froze {name}: {chosen}", flush=True)
    deliver.mkdir(parents=True, exist_ok=True)
    write_json(work / "locked_exploration.json", {"manifest_sha256": cohort.digest, "contexts": contexts_record, "plans": plans})
    write_rows(deliver / "grouped_validation.csv", calibration_rows)


def assess(data, previous, work, deliver, cohort):
    spec = load_json(work / "locked_exploration.json")
    if spec["manifest_sha256"] != cohort.digest or spec["plans"] != definitions():
        raise ValueError("The cohort or model definitions changed after the cutoff lock")
    rows, stratified, pooled = [], [], defaultdict(dict)
    for name, partitions in contexts(cohort):
        _, validation, test = partitions
        components, cnn = load_context(name, partitions, data, previous, work, cohort)
        reference = spec["contexts"][name]
        fingerprint = scores_fingerprint({**{m: s[0] for m, s in components.items()},
                                         **{f"cnn_{i}": s[0] for i, s in enumerate(cnn)}})
        if fingerprint != reference["validation_sha256"]:
            raise ValueError("Validation scores changed after the cutoff lock")
        graph_map = ranked(components, cnn, np.arange(len(validation)), np.arange(len(test)))
        test_codes = cohort.codes[test]
        expert = np.array([cohort.rows[ix]["expert_label"] for ix in test])
        for model, plan in spec["plans"].items():
            values, routed = route_scores(plan, *graph_map)
            route_count = int(routed[1].sum())
            for policy, boundary in reference["cutoffs"][model].items():
                flags = values[1] > boundary
                tally = counts(test_codes, flags)
                if plan["kind"] == "gated" and np.any(flags & ~routed[1]):
                    raise ValueError("A gated decision used an unscheduled CNN result")
                row = {"context": name, "model": model, "policy": policy, **plan, **tally,
                       "cnn_calls": route_count, "candidates": len(test), "cutoff": boundary,
                       "selected_in_validation": model in reference["selected_before_evaluation"].values(),
                       "auc": roc_auc_score(cohort.y[test], values[1]),
                       "partial_auc_at_one_pct": roc_auc_score(cohort.y[test], values[1], max_fpr=.01)}
                rows.append(row)
                if name != "historical":
                    bucket = pooled[(model, policy)]
                    for key, value in {**tally, "cnn_calls": route_count, "candidates": len(test)}.items():
                        bucket[key] = bucket.get(key, 0) + value
                if model in (*reference["selected_before_evaluation"].values(), *GRAPH_ONLY, "cnn_only"):
                    for label in sorted(set(expert)):
                        group = expert == label
                        stratified.append({"context": name, "model": model, "policy": policy, "expert_label": label,
                                           "candidates": int(group.sum()), "flagged": int((flags & group).sum())})
    write_rows(deliver / "outer_comparison.csv", rows)
    write_rows(deliver / "selected_results_by_label.csv", stratified)
    write_rows(deliver / "sample_holdout_totals.csv", ({"model": name, "policy": policy, **spec["plans"][name], **r}
              for (name, policy), r in pooled.items()))
    write_json(deliver / "locked_exploration.json", spec)
    for name in ("walk_graph_provenance.json", "tabular_fit_times.csv"):
        (deliver / name).write_bytes((work / name).read_bytes())
    print(f"Wrote {len(rows)} outer comparisons from {len(spec['plans'])} fixed scoring recipes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "assess"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/dna2graph-v2-comparison"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-v2-exploration"))
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    (lock if args.stage == "lock" else assess)(args.data, args.previous, args.work, args.deliver, cohort)


if __name__ == "__main__":
    main()
