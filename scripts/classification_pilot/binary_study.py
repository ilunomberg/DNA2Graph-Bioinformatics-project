"""Train binary feature models on the frozen nonlinear-candidate cohort."""

import argparse
from collections import Counter
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .binary_data import Cohort, SEED, fit_sample, model_id, write_scores
from .graph_study import load_features as checked_features
from .inputs import write_json


TABULAR = (
    ("logistic", "combined", "natural"), ("logistic", "combined", "inverse"),
    ("extra_trees", "combined", "natural"), ("extra_trees", "combined", "inverse"),
    ("histgb", "graph", "sqrt"), ("histgb", "gray", "sqrt"),
    ("histgb", "combined", "natural"), ("histgb", "combined", "sqrt"),
    ("histgb", "combined", "inverse"), ("histgb", "combined", "oversample"),
    ("histgb", "combined", "undersample"), ("histgb", "combined", "subtype"),
)


def feature_inputs(cohort, folder, split):
    # The development cache combines train and validation in an arbitrary row order.
    path = folder / ("historical_features.csv" if split == "test" else "dev_features.csv")
    scope = {"test"} if split == "test" else {"train", "validation"}
    rows, fields, matrix = checked_features(path, cohort.rows, scope)
    lookup = {row["key"]: i for i, row in enumerate(rows)}
    return fields, {s: matrix[[lookup[cohort.rows[i]["key"]] for i in cohort.indices[s]]] for s in scope}


def select_columns(fields, arm):
    return [i for i, field in enumerate(fields) if arm == "combined" or field.startswith(arm + "_")]


def estimator(architecture):
    if architecture == "histgb":
        return HistGradientBoostingClassifier(learning_rate=.07, max_iter=220, max_leaf_nodes=19,
                                              min_samples_leaf=15, l2_regularization=2,
                                              early_stopping=False, random_state=SEED)
    steps = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
    if architecture == "logistic":
        steps.append(StandardScaler())
        model = LogisticRegression(C=.5, max_iter=1000)
    elif architecture == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=350, min_samples_leaf=3, max_features="sqrt",
                                     random_state=SEED, n_jobs=5)
    else:
        raise ValueError(f"Unknown feature model {architecture}")
    return make_pipeline(*steps, model)


def fit_estimator(spec, matrix, codes, labels, seed):
    architecture, _, balance = spec
    sampled, weights = fit_sample(codes, balance, np.random.default_rng(seed))
    model = estimator(architecture)
    weight_param = "sample_weight" if architecture == "histgb" else f"{model.steps[-1][0]}__sample_weight"
    model.fit(matrix[sampled], labels[sampled], **{weight_param: weights[sampled]})
    return model, labels[sampled]


def tabular(stage, cohort, features, out):
    fields, inputs = feature_inputs(cohort, features, "test" if stage == "test" else "train")
    train_idx = cohort.indices["train"]
    for spec in TABULAR:
        name = model_id(spec)
        _, arm, _ = spec
        directory = out / name
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "model.joblib"
        columns = select_columns(fields, arm)
        schema = [fields[i] for i in columns]
        if stage == "fit" and all((directory / file).is_file() for file in ("model.joblib", "validation.npz", "fit.json")):
            continue
        start = time.perf_counter()
        with threadpool_limits(limits=4):
            if stage == "fit":
                model, labels = fit_estimator(spec, inputs["train"][:, columns], cohort.codes[train_idx],
                                              cohort.y[train_idx], SEED)
                joblib.dump({"model": model, "features": schema, "manifest_sha256": cohort.digest, "spec": spec}, checkpoint, compress=3)
                write_scores(out, name, "validation", cohort, model.predict_proba(inputs["validation"][:, columns])[:, 1])
                write_json(directory / "fit.json", {"spec": spec, "training_rows": dict(Counter(map(str, labels))),
                                                    "seconds": time.perf_counter() - start})
            else:
                bundle = joblib.load(checkpoint)
                if (bundle["features"], bundle["manifest_sha256"], bundle["spec"]) != (schema, cohort.digest, spec):
                    raise ValueError(f"Test data or model schema changed for {name}")
                write_scores(out, name, "test", cohort, bundle["model"].predict_proba(inputs["test"][:, columns])[:, 1])
        print(f"{stage} {name} in {time.perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "test" and not (args.out / "locked_policies.json").is_file():
        parser.error("Lock the validation policies before scoring test TIFFs")
    cohort = Cohort(args.data / "classification-pilot-staging")
    tabular(args.stage, cohort, args.data / "classification-graph-staging", args.out)


if __name__ == "__main__":
    main()
