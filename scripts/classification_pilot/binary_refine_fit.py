"""Search boost settings and refit the output layers of the existing CNNs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .binary_data import Cohort, SEED, fit_sample, write_scores
from .binary_results import counts, cutoff, protection_first, validation_folds
from .binary_study import feature_inputs
from .inputs import write_json, write_rows


BALANCES = ("oversample", "sqrt", "inverse", "subtype", "natural", "undersample")
ORIGINAL_SETTINGS = {"learning_rate": .07, "max_iter": 220, "max_leaf_nodes": 19,
                     "min_samples_leaf": 15, "l2_regularization": 2.0, "max_bins": 255, "max_features": 1.0}
GRID = {"learning_rate": (.035, .055, .085, .12), "max_iter": (120, 180, 250, 330),
        "max_leaf_nodes": (7, 13, 19, 31), "min_samples_leaf": (8, 15, 28, 45),
        "l2_regularization": (.5, 2., 6., 14.), "max_bins": (31, 63, 127, 255), "max_features": (.65, .85, 1.)}
HEAD_BALANCES = ("natural", "sqrt", "inverse")
HEAD_REGULARIZATION = (.0001, .001, .01, .1, 1.)
FAMILIES = ("mask", "multiscale")


def configurations():
    rng = np.random.default_rng(SEED + 931)
    for balance in BALANCES:
        yield balance, ORIGINAL_SETTINGS.copy()
        for _ in range(9):
            settings = {key: values[int(rng.integers(len(values)))] for key, values in GRID.items()}
            yield balance, settings


def fit_boost(x, codes, y, balance, settings, seed):
    selection, weights = fit_sample(codes, balance, np.random.default_rng(seed))
    model = HistGradientBoostingClassifier(**settings, early_stopping=False, random_state=seed)
    return model.fit(x[selection], y[selection], sample_weight=weights[selection])


def init_worker(x, y, codes, folds):
    global WORKER_DATA
    WORKER_DATA = (x, y, codes, folds)


def boost_fold(task):
    model_id, balance, settings, fold = task
    x, y, codes, folds = WORKER_DATA
    train, calibration, assessment = folds[fold]
    with threadpool_limits(limits=2):
        trained = fit_boost(x[train], codes[train], y[train], balance, settings, SEED + fold)
        scores = trained.predict_proba(x[assessment])[:, 1]
        threshold = cutoff(trained.predict_proba(x[calibration])[:, 1], y[calibration], "100")
    return {"model": model_id, "fold": fold, "balance": balance, "cutoff": threshold,
            "partial_auc_1pct": roc_auc_score(y[assessment], scores, max_fpr=.01),
            **counts(codes[assessment], scores > threshold)}


def aggregate(records):
    groups = {r["model"]: [] for r in records}
    for r in records:
        groups[r["model"]].append(r)
    return [{"model": name, "folds": len(rows), "balance": rows[0]["balance"],
             "partial_auc_1pct": float(np.mean([r["partial_auc_1pct"] for r in rows])),
             **{field: sum(r[field] for r in rows) for field in rows[0] if field.endswith(("_flagged", "_total"))}}
            for name, rows in groups.items()]


def shortlist(rows, size):
    retained = sorted(rows, key=protection_first)
    tail = sorted(rows, key=lambda row: (-row["partial_auc_1pct"], row["model"]))
    selected = dict.fromkeys([r["model"] for r in (*retained[:size // 2], *tail[:size // 2], *retained)])
    return list(selected)[:size]


def search_boost(data, out, cohort, workers):
    folder = data / "classification-graph-staging"
    fields, features = feature_inputs(cohort, folder, "train")
    train = cohort.indices["train"]
    x, y, codes = features["train"], cohort.y[train], cohort.codes[train]
    seed, _, assignment = validation_folds(y, cohort.parents[train])
    folds = []
    for i in range(5):
        assessment, calibration = assignment == i, assignment == (i + 1) % 5
        folds.append((~(assessment | calibration), calibration, assessment))
    specs = {f"boost_{i:02d}": {"balance": balance, "settings": settings}
             for i, (balance, settings) in enumerate(configurations())}
    write_json(out / "boost_search_plan.json", {"training_fold_seed": seed, "trials": specs,
                                                "first_stage_folds": list(range(3)), "second_stage_folds": [3, 4]})
    write_rows(out / "boost_training_tiffs.csv", [{"parent_id": parent, "fold": int(fold)}
               for parent, fold in sorted(set(zip(cohort.parents[train], assignment)))])
    started = time.perf_counter()
    first, second = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(x, y, codes, folds)) as executor:
        tasks = ((name, spec["balance"], spec["settings"], fold) for name, spec in specs.items() for fold in range(3))
        for i, record in enumerate(executor.map(boost_fold, tasks), 1):
            first.append(record)
            if i % 30 == 0:
                print(f"Boost screening {i}/{len(specs) * 3} training-only fits", flush=True)
        advanced = shortlist(aggregate(first), 12)
        tasks = ((name, specs[name]["balance"], specs[name]["settings"], fold) for name in advanced for fold in (3, 4))
        second = list(executor.map(boost_fold, tasks))
    first_pass = aggregate(first)
    final_pass = aggregate([r for r in first if r["model"] in advanced] + second)
    finalists = shortlist(final_pass, 8)
    for phase, rows in (("screened", first_pass), ("advanced", final_pass)):
        write_rows(out / f"boost_{phase}.csv", ({**r, **specs[r["model"]]["settings"],
                   "advanced": r["model"] in advanced, "finalist": r["model"] in finalists}
                   for r in sorted(rows, key=protection_first)))
    write_rows(out / "boost_fold_results.csv", first + second)
    for name in finalists:
        spec = specs[name]
        with threadpool_limits(limits=3):
            model = fit_boost(x, codes, y, spec["balance"], spec["settings"], SEED)
            val = model.predict_proba(features["validation"])[:, 1]
        write_scores(out, name, "validation", cohort, val)
        joblib.dump({"model": model, "features": fields, "manifest_sha256": cohort.digest, "spec": spec},
                    out / name / "model.joblib", compress=3)
        print(f"Refit {name} on all training TIFFs", flush=True)
    write_json(out / "boost_finalists.json", {"finalists": finalists, "trial_count": len(specs),
                                               "screening_fits": len(first) + len(second),
                                               "seconds": time.perf_counter() - started})


def load_embeddings(out, family, split, cohort):
    keys = [cohort.rows[i]["key"] for i in cohort.indices[split]]
    with np.load(out / f"{family}_{split}_embeddings.npz", allow_pickle=False) as archive:
        if archive["manifest_sha256"].item() != cohort.digest or archive["keys"].tolist() != keys:
            raise ValueError(f"Candidate ordering changed in {family} {split} embeddings")
        values = archive["embeddings"].astype(np.float32)
        source = archive["source_sha256"].item()
        rotations = archive["rotations"].tolist()
    if values.shape[:2] != (len(keys), len(rotations)) or rotations != ([0, 1] if split == "train" else [0, 1, 2, 3]):
        raise ValueError(f"Missing rotations in {family} {split} embeddings")
    return values, source


def head_scores(model, transformed, shape):
    return model.predict_proba(transformed)[:, 1].reshape(shape).mean(axis=1)


def crossfit_head(scores, codes, y, folds):
    decisions = np.zeros(len(y), dtype=bool)
    for fit, held in folds:
        decisions[held] = scores[held] > cutoff(scores[fit], y[fit], "100")
    return counts(codes, decisions)


def fit_heads(out, cohort, family):
    if (out / f"{family}_head_finalists.json").exists():
        print(f"Skip completed {family} output layer search", flush=True)
        return
    train = cohort.indices["train"]
    valid = cohort.indices["validation"]
    train_emb, source = load_embeddings(out, family, "train", cohort)
    valid_emb, same_source = load_embeddings(out, family, "validation", cohort)
    if source != same_source or train_emb.shape[2] != valid_emb.shape[2]:
        raise ValueError(f"Train and validation embeddings differ for {family}")
    _, folds, _ = validation_folds(cohort.y[valid], cohort.parents[valid])
    x = train_emb.reshape(-1, train_emb.shape[2])
    v = valid_emb.reshape(-1, valid_emb.shape[2])
    results = []
    with threadpool_limits(limits=3):
        scaler = StandardScaler().fit(x)
        x = scaler.transform(x)
        v = scaler.transform(v)
        for b, balance in enumerate(HEAD_BALANCES):
            _, weights = fit_sample(cohort.codes[train], balance, np.random.default_rng(SEED))
            view_weights = np.repeat(weights, train_emb.shape[1])
            y_train = np.repeat(cohort.y[train], train_emb.shape[1])
            for j, c in enumerate(HEAD_REGULARIZATION):
                name = f"{family}_head_{b * len(HEAD_REGULARIZATION) + j:02d}"
                model = LogisticRegression(C=c, max_iter=500, tol=.0001).fit(x, y_train, sample_weight=view_weights)
                scores = head_scores(model, v, valid_emb.shape[:2])
                write_scores(out, name, "validation", cohort, scores)
                joblib.dump({"model": model, "scaler": scaler, "source_sha256": source,
                             "manifest_sha256": cohort.digest, "family": family, "balance": balance, "c": c},
                            out / name / "model.joblib", compress=3)
                results.append({"model": name, "family": family, "balance": balance, "inverse_regularization": c,
                                "partial_auc_1pct": roc_auc_score(cohort.y[valid], scores, max_fpr=.01),
                                **crossfit_head(scores, cohort.codes[valid], cohort.y[valid], folds)})
                print(f"Fit {name} | {balance} | C={c:g}", flush=True)
    finalists = shortlist(results, 4)
    write_rows(out / f"{family}_head_search.csv", ({**r, "finalist": r["model"] in finalists}
               for r in sorted(results, key=protection_first)))
    write_json(out / f"{family}_head_finalists.json", {"finalists": finalists, "trial_count": len(results)})


def score_test(data, out, cohort):
    frozen = json.loads((out / "locked_refinement.json").read_text(encoding="utf-8"))
    if frozen["manifest_sha256"] != cohort.digest:
        raise ValueError("Candidate manifest changed after lock")
    fields, features = feature_inputs(cohort, data / "classification-graph-staging", "test")
    with threadpool_limits(limits=3):
        for name in frozen["boost_finalists"]:
            bundle = joblib.load(out / name / "model.joblib")
            if bundle["manifest_sha256"] != cohort.digest or bundle["features"] != fields:
                raise ValueError(f"Historical feature columns mismatch for {name}")
            write_scores(out, name, "test", cohort, bundle["model"].predict_proba(features["test"])[:, 1])
        for family in FAMILIES:
            test, source = load_embeddings(out, family, "test", cohort)
            matrix = test.reshape(-1, test.shape[2])
            for name in frozen["head_finalists"][family]:
                bundle = joblib.load(out / name / "model.joblib")
                if (bundle["manifest_sha256"], bundle["source_sha256"], bundle["family"]) != (cohort.digest, source, family):
                    raise ValueError(f"Historical embeddings mismatch for {name}")
                scores = head_scores(bundle["model"], bundle["scaler"].transform(matrix), test.shape[:2])
                write_scores(out, name, "test", cohort, scores)
    print("Scored the shortlisted boost models and CNN output layers.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("boost", "heads", "test"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--family", choices=FAMILIES)
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "boost":
        if not (args.out / "boost_finalists.json").is_file():
            search_boost(args.data, args.out, cohort, args.workers)
    elif args.stage == "heads":
        for family in ((args.family,) if args.family else FAMILIES):
            fit_heads(args.out, cohort, family)
    else:
        score_test(args.data, args.out, cohort)


if __name__ == "__main__":
    main()
