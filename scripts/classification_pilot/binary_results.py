"""Lock binary review policies on validation TIFFs and assess the historical test."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import beta
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .binary_data import AMBIGUOUS, CNN, Cohort, NOT_REAL, SEED, model_id
from .binary_study import TABULAR, feature_inputs, fit_estimator, select_columns
from .inputs import read_csv, write_json, write_rows


POLICIES = {"100_margin": (1000, .5), "100": (1000, 0), "99.5": (995, 0), "99": (990, 0)}
PRIMARY = "100_margin"
PREVIOUS = "previous_eight_class_blend"
CONTROL = "retain_all"
ARCHIVES = ("classification-multiscale-staging", "classification-mask-only-staging")
BASE_MODELS = [model_id(spec) for spec in (*TABULAR, *CNN)]


def load_score_file(path, cohort, split):
    keys = [cohort.rows[i]["key"] for i in cohort.indices[split]]
    with np.load(path, allow_pickle=False) as stored:
        if stored["digest"].item() != cohort.digest or stored["keys"].tolist() != keys:
            raise ValueError(f"Score file cohort or order differs in {path}")
        values = stored["scores"]
    if values.shape != (len(keys),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Invalid score values in {path}")
    return values


def previous_scores(data, cohort, split):
    components = []
    rows = [cohort.rows[i] for i in cohort.indices[split]]
    for folder in ARCHIVES:
        saved = read_csv(data / folder / "efficientnet_b0" / f"{split}_predictions.csv")
        lookup = {row["key"]: row for row in saved}
        if len(saved) != len(rows) or set(lookup) != {row["key"] for row in rows}:
            raise ValueError(f"Prior {folder} scores have different candidate keys")
        for row in rows:
            if any(row[key] != lookup[row["key"]][key] for key in ("parent_id", "split", "expert_code", "original_prediction")):
                raise ValueError(f"Prior {folder} scores have different metadata for {row['key']}")
        components.append(np.array([float(lookup[row["key"]]["score_1"]) for row in rows]))
    scores = np.mean(components, axis=0)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid previous blend scores")
    return scores


def sources(data, out, cohort, split):
    scores = {model: load_score_file(out / model / f"{split}.npz", cohort, split) for model in BASE_MODELS}
    scores[PREVIOUS] = previous_scores(data, cohort, split)
    scores[CONTROL] = np.zeros(len(cohort.indices[split]))
    return scores


def cutoff(scores, labels, policy):
    permille, margin = POLICIES[policy]
    protected = np.sort(scores[labels != 1])[::-1]
    if not len(protected):
        raise ValueError("No protected examples available for calibration")
    k = (1000 - permille) * len(protected) // 1000
    boundary = float(protected[k])
    if margin:
        boundary = max(boundary, float(expit(logit(boundary) + margin)))
    return boundary


def percentile(reference, scores):
    ordered = np.sort(reference)
    low, high = (np.searchsorted(ordered, scores, side=side) for side in ("left", "right"))
    return (low + high) / (2 * len(ordered))


def ensemble_scores(reference, target, recipe):
    ranks = np.array([percentile(reference[name], target[name]) for name in recipe["members"]])
    if recipe["rule"] == "mean":
        return ranks.mean(axis=0)
    if recipe["rule"] == "min":
        return ranks.min(axis=0)
    raise ValueError(f"Unknown ensemble rule {recipe['rule']}")


def validation_folds(y, parents):
    counts = np.bincount(y)
    options = []
    for seed in range(SEED, SEED + 32):
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, parents))
        balance = np.array([np.bincount(y[held], minlength=2) for _, held in folds])
        if balance.min() > 0:
            options.append((np.std(balance / counts, axis=0).sum(), seed, folds))
    _, seed, folds = min(options, key=lambda option: option[:2])
    bins = np.full(len(y), -1)
    for fold, (fit, held) in enumerate(folds):
        if set(parents[fit]) & set(parents[held]) or np.any(bins[held] >= 0):
            raise ValueError("Validation TIFFs are not isolated by fold")
        bins[held] = fold
    if np.any(bins < 0):
        raise ValueError("Validation fold coverage is incomplete")
    return seed, folds, bins


def counts(codes, flags):
    not_real = codes == NOT_REAL
    ambiguous = np.isin(codes, AMBIGUOUS)
    confirmed = ~(not_real | ambiguous)
    flagged = {"not_real": not_real, "confirmed_real": confirmed, "ambiguous": ambiguous, "protected": ~not_real}
    return {f"{name}_{suffix}": int(values.sum())
            for name, mask in flagged.items() for suffix, values in (("total", mask), ("flagged", mask & flags))}


def validate_models(models, recipes, codes, folds):
    labels = (codes == NOT_REAL).astype(int)
    evaluated = []
    for name in (*models, *recipes):
        flags = {policy: np.zeros(len(labels), dtype=bool) for policy in POLICIES}
        for fit, held in folds:
            if name in recipes:
                recipe = recipes[name]
                reference = {key: models[key][fit] for key in recipe["members"]}
                held_scores = ensemble_scores(reference, {key: models[key][held] for key in reference}, recipe)
                fit_scores = ensemble_scores(reference, reference, recipe)
            else:
                fit_scores, held_scores = models[name][fit], models[name][held]
            for policy, decisions in flags.items():
                decisions[held] = held_scores > cutoff(fit_scores, labels[fit], policy)
        evaluated.extend({"model": name, "policy": policy, **counts(codes, decisions)}
                         for policy, decisions in flags.items())
    return evaluated


def protection_first(row):
    return row["confirmed_real_flagged"], row["ambiguous_flagged"], -row["not_real_flagged"], row["model"]


def select_recipes(evaluated, scores, y):
    conservative = sorted((row for row in evaluated if row["policy"] == PRIMARY and row["model"] in BASE_MODELS),
                          key=protection_first)
    families = {
        "features": {model_id(spec) for spec in TABULAR},
        "images": {model_id(spec) for spec in CNN if spec[1] in ("whole", "multiscale", "multiscale_full")},
        "mask": {model_id(spec) for spec in CNN if spec[1] in ("mask", "mask_rgb", "whole_mask")},
    }
    chosen = {family: next(row["model"] for row in conservative if row["model"] in members)
              for family, members in families.items()}
    tail_ranked = {family: min(members, key=lambda member: (-roc_auc_score(y, scores[member], max_fpr=.01), member))
                   for family, members in families.items() if family != "features"}
    pairs = {"features_images": (chosen["features"], chosen["images"]),
             "images_mask": (chosen["images"], chosen["mask"]), "all_inputs": tuple(chosen.values())}
    alternatives = {"features_tail_image": (chosen["features"], tail_ranked["images"]),
                    "tail_image_mask": (tail_ranked["images"], tail_ranked["mask"])}
    for name, members in alternatives.items():
        if members not in pairs.values():
            pairs[name] = members
    recipes = {f"{group}__rank_{rule}": {"rule": rule, "members": members}
               for group, members in pairs.items() for rule in ("mean", "min")}
    return recipes, chosen, tail_ranked


def install_recipes(reference, target, recipes):
    return {**target, **{name: ensemble_scores(reference, target, recipe) for name, recipe in recipes.items()}}


def scores_fingerprint(models):
    result = sha256()
    for key, scores in sorted(models.items()):
        result.update(key.encode("utf-8"))
        result.update(np.asarray(scores, dtype="<f8").tobytes())
    return result.hexdigest()


def lock(data, out, deliver, cohort):
    destination = out / "locked_policies.json"
    if destination.exists():
        raise FileExistsError(f"Policies already frozen in {destination}; use a fresh experiment directory to recalibrate")
    validation = sources(data, out, cohort, "validation")
    index = cohort.indices["validation"]
    y = cohort.y[index]
    seed, folds, bins = validation_folds(y, cohort.parents[index])
    base_rows = validate_models(validation, {}, cohort.codes[index], folds)
    recipes, chosen, tail_ranked = select_recipes(base_rows, validation, y)
    crossfit = validate_models(validation, recipes, cohort.codes[index], folds)
    all_scores = install_recipes(validation, validation, recipes)
    cutoffs = {model: {policy: cutoff(scores, y, policy) for policy in POLICIES} for model, scores in all_scores.items()}
    eligible = [row for row in crossfit if row["model"] != CONTROL and row["policy"] == PRIMARY
                and row["not_real_flagged"] > 0]
    leader = min(eligible, key=protection_first)
    fitted_only = min((row for row in eligible if row["model"] in BASE_MODELS), key=protection_first)
    config = {"manifest_sha256": cohort.digest, "validation_scores_sha256": scores_fingerprint(validation),
              "validation_fold_seed": seed, "policy": PRIMARY, "validation_selected": leader["model"],
              "validation_selected_single_fit": fitted_only["model"], "family_choices": chosen,
              "tail_ranked_choices": tail_ranked,
              "ensemble_recipes": recipes, "cutoffs": cutoffs, "targets_permille_and_log_odds_margin": POLICIES,
              "flag_action": "prioritize expert review", "automatic_action": "retain candidate",
              "selection": "Fewest confirmed-real flags, then fewest ambiguous flags, then most Not-real flags, then model name. Review candidates must flag at least one Not-real in cross-validation."}
    deliver.mkdir(parents=True, exist_ok=True)
    write_rows(deliver / "validation_crossfit.csv", sorted(crossfit, key=lambda r: (r["policy"], protection_first(r))))
    write_rows(deliver / "validation_tiff_folds.csv", ({"parent_id": parent, "fold": fold}
               for parent, fold in sorted({(cohort.parents[i], int(bins[j])) for j, i in enumerate(index)})))
    write_json(deliver / "locked_policies.json", config)
    write_json(destination, config)
    print(f"Frozen {len(all_scores)} classifiers/controls: {leader['model']} ({PRIMARY}) selected for review", flush=True)


def grouped_uncertainty(codes, flags, parent_codes, draws):
    count = draws.shape[1]
    artifact = codes == NOT_REAL
    protected = ~artifact
    rows = {}
    for name, mask in (("protected", protected), ("not_real", artifact)):
        top = np.bincount(parent_codes[mask & flags], minlength=count)
        bottom = np.bincount(parent_codes[mask], minlength=count)
        numerator, denominator = draws @ top, draws @ bottom
        fraction = numerator[denominator > 0] / denominator[denominator > 0]
        low, high = np.quantile(fraction, [.025, .975])
        positive, active = np.count_nonzero(top), np.count_nonzero(bottom)
        rows.update({f"{name}_flag_rate_ci_low": float(low), f"{name}_flag_rate_ci_high": float(high),
                     f"{name}_tiffs_flagged": int(positive), f"{name}_tiffs_with_support": int(active)})
        if name == "protected":
            rows["protected_tiff_flag_risk_95pct_upper"] = float(beta.ppf(.95, positive + 1, active - positive)) if positive < active else 1.
    return rows


def paired_deltas(codes, a, b, parent_codes, draws):
    out = {}
    for kind, group in (("protected", codes != NOT_REAL), ("not_real", codes == NOT_REAL)):
        n = draws.shape[1]
        difference = (np.bincount(parent_codes[group & a], minlength=n) -
                      np.bincount(parent_codes[group & b], minlength=n))
        support = np.bincount(parent_codes[group], minlength=n)
        denominator = draws @ support
        delta = (draws @ difference)[denominator > 0] / denominator[denominator > 0]
        low, high = np.quantile(delta, [.025, .975])
        out.update({f"{kind}_flag_count_change": int(difference.sum()),
                    f"{kind}_flag_rate_change": float(difference.sum() / support.sum()),
                    f"{kind}_flag_rate_change_ci_low": float(low), f"{kind}_flag_rate_change_ci_high": float(high)})
    return out


def ranking(y, scores):
    return {"artifact_auc": roc_auc_score(y, scores), "artifact_partial_auc_at_1pct_protected_loss": roc_auc_score(y, scores, max_fpr=.01),
            "average_precision_protected": average_precision_score(1-y, -scores)}


def historical_capacity(y, scores):
    """Use test labels only to describe ranking, never to set a review cutoff."""
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return {f"artifact_flags_at_{n}_test_protected_flags": int(round(y.sum() * max(tpr[fpr <= n / (1 - y).sum() + 1e-12])))
            for n in (0, 1, 2, 5)}


def feature_robustness(data, _out, deliver, cohort):
    """Repeat each feature fit with disjoint fit, calibration, and assessment TIFFs."""
    folder = data / "classification-graph-staging"
    fields, features = feature_inputs(cohort, folder, "train")
    index = np.concatenate([cohort.indices[split] for split in ("train", "validation")])
    matrix = np.vstack([features[split] for split in ("train", "validation")])
    assignments = read_csv(folder / "development_folds.csv")
    lookup = {row["parent_id"]: int(row["outer_fold"]) for row in assignments}
    if len(lookup) != len(assignments) or lookup.keys() != set(cohort.parents[index]) or set(lookup.values()) != set(range(5)):
        raise ValueError("Development TIFF folds differ from the feature cohort")
    bins = np.array([lookup[parent] for parent in cohort.parents[index]])
    labels, codes = cohort.y[index], cohort.codes[index]
    deliver.mkdir(parents=True, exist_ok=True)
    by_fold, summary = [], []
    for spec in TABULAR:
        name = model_id(spec)
        columns = select_columns(fields, spec[1])
        x = matrix[:, columns]
        decisions = {policy: np.zeros(len(labels), dtype=bool) for policy in POLICIES}
        with threadpool_limits(limits=4):
            for fold in range(5):
                held, calibration = bins == fold, bins == (fold + 1) % 5
                fit = ~(held | calibration)
                model, _ = fit_estimator(spec, x[fit], codes[fit], labels[fit], SEED + fold)
                before, after = model.predict_proba(x[calibration])[:, 1], model.predict_proba(x[held])[:, 1]
                for policy, flags in decisions.items():
                    boundary = cutoff(before, labels[calibration], policy)
                    flags[held] = after > boundary
                    by_fold.append({"model": name, "policy": policy, "assessment_fold": fold,
                                    "calibration_fold": (fold + 1) % 5, "fit_candidates": int(fit.sum()),
                                    "calibration_candidates": int(calibration.sum()), "threshold": boundary,
                                    **counts(codes[held], flags[held])})
        summary.extend({"model": name, "policy": policy, **counts(codes, flags)} for policy, flags in decisions.items())
        print(f"Five assessment TIFF folds: {name}", flush=True)
    write_rows(deliver / "feature_robustness_by_fold.csv", by_fold)
    write_rows(deliver / "feature_robustness.csv", sorted(summary, key=lambda row: (row["policy"], protection_first(row))))


def tradeoff_plot(deliver, config, scores, y, test_flags):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    primary = config["validation_selected"]
    chosen = {primary: "Validation-selected policy"}
    chosen.setdefault(PREVIOUS, "Previous 8-class blend")
    for arm, name in config["family_choices"].items():
        chosen.setdefault(name, {"features": "Best feature model on validation", "images": "Best image model on validation",
                                 "mask": "Best mask model on validation"}[arm])
    protected, artifacts = int((y == 0).sum()), int((y == 1).sum())
    fig, axis = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    colors = ("#00665d", "#765694", "#416894", "#bc5a27", "#747479")
    bound = max(8, *(int(np.sum(test_flags[name, PRIMARY] & (y == 0))) for name in chosen))
    top = .4
    for (name, label), color in zip(chosen.items(), colors):
        fpr, tpr, _ = roc_curve(y, scores[name], drop_intermediate=False)
        axis.step(fpr * protected, tpr, where="post", color=color, label=label, linewidth=1.8)
        flags = test_flags[name, PRIMARY]
        misses = int(np.sum(flags & (y == 0)))
        flagged = np.sum(flags & (y == 1)) / artifacts
        top = max(top, flagged, max(tpr[fpr * protected <= bound + 1e-8]))
        axis.scatter(misses, flagged, color=color, edgecolor="white", zorder=5, s=64)
    axis.set(title="Nonlinear candidate review on historical test TIFFs",
             xlabel=f"Protected candidates flagged (of {protected})", ylabel=f"Not-real candidates flagged (of {artifacts:,})")
    axis.set_xlim(-.18, bound + .2)
    axis.set_ylim(0, min(1.02, np.ceil(10 * top) / 10 + .025))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(color="#e2e8ec", linewidth=.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", fontsize=9, framealpha=.95, title="Dots show cutoffs set on validation")
    fig.savefig(deliver / "retention_tradeoffs.png", dpi=170)
    plt.close(fig)


def assess(data, out, deliver, cohort):
    config = json.loads((out / "locked_policies.json").read_text(encoding="utf-8"))
    validation = sources(data, out, cohort, "validation")
    if config["manifest_sha256"] != cohort.digest or config["validation_scores_sha256"] != scores_fingerprint(validation):
        raise ValueError("Validation scores or cohort changed after policy lock")
    test = install_recipes(validation, sources(data, out, cohort, "test"), config["ensemble_recipes"])
    val = install_recipes(validation, validation, config["ensemble_recipes"])
    results, strata, losses, rankings, uncertainty = [], [], [], [], []
    test_flags = {}
    selected = config["validation_selected"]
    for split, scores_by_model in (("validation", val), ("test", test)):
        idx = cohort.indices[split]
        codes, labels = cohort.codes[idx], cohort.y[idx]
        samples = np.array([cohort.rows[i]["sample"] for i in idx])
        names = {code: next(cohort.rows[i]["expert_label"] for i in idx if cohort.codes[i] == code) for code in np.unique(codes)}
        parents, parent_codes = np.unique(cohort.parents[idx], return_inverse=True)
        draws = np.random.default_rng(SEED).multinomial(len(parents), [1 / len(parents)] * len(parents), size=4000)
        for model, scores in scores_by_model.items():
            arr = {"split": split, "model": model, **ranking(labels, scores)}
            if split == "test":
                arr.update(historical_capacity(labels, scores))
            rankings.append(arr)
            for policy, boundary in config["cutoffs"][model].items():
                flags = scores > boundary
                reported = {"split": split, "model": model, "policy": policy}
                outcome = counts(codes, flags)
                if split == "validation" and outcome["protected_flagged"] > (1000 - POLICIES[policy][0]) * outcome["protected_total"] // 1000:
                    raise ValueError(f"Invalid validation cutoff for {model} at {policy}")
                results.append({**reported, "cutoff": boundary, **outcome})
                for sample in sorted(set(samples)):
                    active = samples == sample
                    strata.append({**reported, "dimension": "sample", "group": sample, "candidates": int(active.sum()),
                                   "flagged": int(flags[active].sum()), **counts(codes[active], flags[active])})
                for code, name in names.items():
                    active = codes == code
                    strata.append({**reported, "dimension": "expert_class", "group": name, "candidates": int(active.sum()),
                                   "flagged": int(flags[active].sum())})
                if split == "test":
                    test_flags[model, policy] = flags
                    uncertainty.append({**reported, **grouped_uncertainty(codes, flags, parent_codes, draws)})
                for k in np.flatnonzero(flags & (labels == 0)):
                    row = cohort.rows[idx[k]]
                    losses.append({**reported, **{field: row[field] for field in ("key", "parent_id", "sample", "roi_name", "expert_label")},
                                   "score": scores[k], "cutoff": boundary})
    output_tables = (("policy_results.csv", results), ("strata.csv", strata), ("protected_flags.csv", losses),
                     ("ranking_metrics.csv", rankings), ("test_tiff_uncertainty.csv", uncertainty))
    for filename, rows in output_tables:
        write_rows(deliver / filename, rows)

    idx = cohort.indices["test"]
    parents, parent_codes = np.unique(cohort.parents[idx], return_inverse=True)
    draws = np.random.default_rng(SEED).multinomial(len(parents), [1 / len(parents)] * len(parents), size=4000)
    finalists = dict.fromkeys((selected, config["validation_selected_single_fit"], *config["family_choices"].values()))
    write_rows(deliver / "paired_test_deltas.csv", (
        {"model": model, "reference": PREVIOUS, "policy": policy,
         **paired_deltas(cohort.codes[idx], test_flags[model, policy], test_flags[PREVIOUS, policy], parent_codes, draws)}
        for model in finalists if model != PREVIOUS for policy in POLICIES))
    crossfit = {row["model"]: row for row in read_csv(deliver / "validation_crossfit.csv") if row["policy"] == PRIMARY}
    comparison = []
    for model in test:
        historical = next(row for row in results if row["split"] == "test" and row["model"] == model and row["policy"] == PRIMARY)
        comparison.append({"model": model, "validation_selected": model == selected,
                           **{f"validation_crossfit_{key}": crossfit[model][key]
                              for key in historical if key.endswith(("_flagged", "_total"))},
                           **{f"historical_test_{key}": value for key, value in historical.items()
                              if key.endswith(("_flagged", "_total"))}})
    write_rows(deliver / "primary_comparison.csv", comparison)
    fit_runs = []
    for name in BASE_MODELS:
        arch, arm, balance = name.split("__")
        fit = json.loads((out / name / "fit.json").read_text(encoding="utf-8"))
        training = fit.get("training_rows") or fit["history"][-1]["training_rows"]
        checkpoint = "model.pt" if "epochs" in fit else "model.joblib"
        fit_runs.append({"model": name, "architecture": arch, "input": arm, "balance": balance,
                         "training_not_real_per_fit_or_epoch": training["1"], "training_protected_per_fit_or_epoch": training["0"],
                         "epochs": fit.get("epochs", ""), "seconds": fit["seconds"], "checkpoint": str(out / name / checkpoint)})
    write_rows(deliver / "training_runs.csv", fit_runs)
    tradeoff_plot(deliver, config, test, cohort.y[idx], test_flags)
    order = np.argsort(-test[selected], kind="stable")
    records = []
    queue = []
    for rank, k in enumerate(order, 1):
        row = cohort.rows[idx[k]]
        fields = {field: row[field] for field in ("key", "parent_id", "sample", "roi_name", "expert_label")}
        records.append({**fields, **{name: values[k] for name, values in test.items()}})
        if test_flags[selected, PRIMARY][k]:
            queue.append({"rank": rank, **fields, "score": test[selected][k]})
    write_rows(deliver / "historical_test_scores.csv", records)
    write_rows(deliver / "historical_test_review_queue.csv", queue, ["rank", "key", "parent_id", "sample", "roi_name", "expert_label", "score"])
    print(f"Scored {len(test)} classifiers/controls on {len(idx)} historical test candidates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "assess", "feature-robustness"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deliver", type=Path, required=True)
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    stages = {"lock": lock, "assess": assess, "feature-robustness": feature_robustness}
    stages[args.stage](args.data, args.out, args.deliver, cohort)


if __name__ == "__main__":
    main()
