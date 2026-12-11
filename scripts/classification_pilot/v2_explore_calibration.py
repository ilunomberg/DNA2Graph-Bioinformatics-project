"""Measure limited target-sample calibration on TIFFs separate from evaluation."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .binary_data import Cohort, SEED, leave_sample_out
from .binary_refine_results import load_json
from .binary_results import counts
from .inputs import write_rows
from .v2_explore_compare import load_context, ranked, route_scores


MODELS = ("ours_graph", "v2_refit", "walk_gnn", "v2_sample_weighted", "v2_refit__cnn20__route010")
BUDGETS = (0, 3, 8, 16)
REPEATS = 30


def summarize_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"], row["context"], row["target_tiffs"]].append(row)
    result = []
    for (model, context, k), records in grouped.items():
        fraction = [r["not_real_flagged"]/r["not_real_total"] for r in records]
        result.append({"model": model, "context": context, "target_tiffs": k, "repeats": len(records),
                       "median_not_real_flag_rate": float(np.median(fraction)),
                       "median_protected_flagged": float(np.median([r["protected_flagged"] for r in records])),
                       "max_protected_flagged": max(r["protected_flagged"] for r in records),
                       "repeats_without_protected_flags": sum(r["protected_flagged"] == 0 for r in records),
                       "median_target_protected_labels": float(np.median([r["target_protected_labels"] for r in records]))})
    return result


def run(data, previous, work, deliver, cohort):
    policies = load_json(work / "locked_exploration.json")
    if policies["manifest_sha256"] != cohort.digest:
        raise ValueError("Cutoffs and calibration probe must use the same cohort")
    rows = []
    for j, (name, partitions) in enumerate(leave_sample_out(cohort)):
        _, val, test = partitions
        components, cnn = load_context(name, partitions, data, previous, work, cohort)
        score_map = ranked(components, cnn, np.arange(len(val)), np.arange(len(test)))
        scores = {model: route_scores(policies["plans"][model], *score_map)[0][1] for model in MODELS}
        original = {m: policies["contexts"][name]["cutoffs"][m]["100"] for m in MODELS}
        parents = cohort.parents[test]
        unique = np.unique(parents)
        codes, protected = cohort.codes[test], cohort.y[test] == 0
        if len(unique) <= BUDGETS[-1]:
            raise ValueError(f"Not enough TIFFs in {name} to reserve a calibration pool")
        rng = np.random.default_rng(SEED + j)
        for repeat in range(REPEATS):
            calibration = rng.permutation(unique)[:BUDGETS[-1]]
            evaluate = ~np.isin(parents, calibration)
            for k in BUDGETS:
                target = protected & np.isin(parents, calibration[:k])
                for model, score in scores.items():
                    boundary = max(original[model], np.max(score[target], initial=0.))
                    row = counts(codes[evaluate], score[evaluate] > boundary)
                    rows.append({"model": model, "context": name, "repeat": repeat, "target_tiffs": k,
                                 "eval_tiffs": len(unique)-BUDGETS[-1], "target_protected_labels": int(target.sum()), **row})
    aggregate = defaultdict(dict)
    for r in rows:
        t = aggregate[r["model"], r["repeat"], r["target_tiffs"]]
        for key in ("not_real_total", "not_real_flagged", "protected_flagged", "target_protected_labels"):
            t[key] = t.get(key, 0) + r[key]
    pooled = [{"model": m, "context": "pooled", "repeat": r, "target_tiffs": k, **counts}
              for (m, r, k), counts in aggregate.items()]
    write_rows(deliver / "target_calibration_repeats.csv", rows)
    write_rows(deliver / "target_calibration_summary.csv", summarize_rows(rows + pooled))
    print(f"Assessed {REPEATS} paired TIFF selections per sample for {len(MODELS)} fixed policies.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/dna2graph-v2-comparison"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-v2-exploration"))
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    run(args.data, args.previous, args.work, args.deliver, cohort)


if __name__ == "__main__":
    main()
