"""Ablate graph measurements and sample weighting under identical TIFF partitions."""

import argparse
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .binary_data import Cohort, SEED, fit_sample
from .binary_refine_results import load_json
from .inputs import write_json, write_rows
from .v2_benchmark import HGB, matrices
from .v2_explore_data import ABSOLUTE_SUMMARY, contexts, load_cache


# v2 concatenates the 143-column molecule_features prefix, followed by 157 extended features.
V2_BASE = 143
V2_DIRECTION_FIELDS = (113, 114, 115, 116, 118, 258, *range(270, 288))
TABULAR = ("v2_base", "v2_without_direction", "compact_graph", "relative_graph", "compact_logistic",
           "compact_v2_base", "compact_sample_weighted", "v2_sample_weighted")


def features(data, previous, work, cohort):
    prior = matrices(data, previous, cohort)
    v2, base = prior["v2_refit"], prior["v2_refit"][:, :V2_BASE]
    if v2.shape[1] != 300:
        raise ValueError("The v2 feature block boundaries require the supplied 300-column version")
    reduced = np.delete(v2, V2_DIRECTION_FIELDS, axis=1)
    compact = load_cache(work, cohort)["summaries"]
    return {"v2_base": base, "v2_without_direction": reduced, "compact_graph": compact,
            "relative_graph": compact[:, ABSOLUTE_SUMMARY:], "compact_logistic": compact,
            "compact_v2_base": np.column_stack((compact, base)), "compact_sample_weighted": compact,
            "v2_sample_weighted": v2}


def equal_sample_weight(weight, samples):
    groups, indexes = np.unique(samples, return_inverse=True)
    mass = np.bincount(indexes, weights=weight, minlength=len(groups))
    combined = weight / mass[indexes]
    return combined / combined.mean()


def fit(data, previous, work, cohort):
    all_features = features(data, previous, work, cohort)
    samples = np.array([row["sample"] for row in cohort.rows])
    results = []
    with threadpool_limits(limits=3):
        for context, (train, validation, test) in contexts(cohort):
            folder = work / context
            folder.mkdir(exist_ok=True)
            sampled, ordinary = fit_sample(cohort.codes[train], "sqrt", np.random.default_rng(SEED))
            balanced = equal_sample_weight(ordinary, samples[train])
            for name in TABULAR:
                path = folder / f"{name}.npz"
                if path.exists() and path.with_suffix(".json").exists():
                    continue
                x = all_features[name]
                weight = balanced if name.endswith("sample_weighted") else ordinary
                logistic = name == "compact_logistic"
                model = (make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=500)) if logistic else
                         HistGradientBoostingClassifier(**HGB, early_stopping=False, random_state=SEED))
                key = "logisticregression__sample_weight" if logistic else "sample_weight"
                at = time.perf_counter()
                model.fit(x[train[sampled]], cohort.y[train[sampled]], **{key: weight[sampled]})
                seconds = time.perf_counter() - at
                with threadpool_limits(limits=1):
                    val = model.predict_proba(x[validation])[:, 1]
                    elapsed = []
                    for _ in range(3):
                        t = time.perf_counter()
                        scores = model.predict_proba(x[test])[:, 1]
                        elapsed.append(time.perf_counter() - t)
                np.savez(path, validation=val, test=scores, validation_idx=validation, test_idx=test,
                         manifest_sha256=cohort.digest)
                joblib.dump(model, path.with_suffix(".joblib"), compress=3)
                log = {"context": context, "model": name, "features": x.shape[1], "fit_seconds": seconds,
                       "test_candidates": len(test), "prediction_median_seconds": float(np.median(elapsed))}
                write_json(path.with_suffix(".json"), log)
                print(f"Fitted {context} {name} ({x.shape[1]} columns)", flush=True)
            results.extend(load_json(folder / f"{name}.json") for name in TABULAR)
    write_rows(work / "tabular_fit_times.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/dna2graph-v2-comparison"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    fit(args.data, args.previous, args.out, cohort)


if __name__ == "__main__":
    main()
