"""Lock the 100%-retention refinement search, then compare historical TIFFs."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .binary_data import Cohort, SEED
from .binary_refine_fit import FAMILIES, crossfit_head
from .binary_results import (counts, cutoff, ensemble_scores, grouped_uncertainty, load_score_file, paired_deltas,
                             percentile, previous_scores, protection_first, scores_fingerprint, validation_folds)
from .inputs import read_csv, write_json, write_rows


BASELINE = "original_three_input"
OLD_MEMBERS = {"boost": "histgb__combined__oversample", "multiscale": "efficientnet_b0__multiscale_full__sqrt",
               "mask": "efficientnet_b0__mask_rgb__sqrt"}
OLD_PAIR = "original_features_resnet"
ARCHIVE = "previous_eight_class_blend"
RETAIN = "retain_all"
WEIGHTS = ((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (3, 1, 1), (1, 3, 1), (1, 1, 3),
           (3, 2, 1), (3, 1, 2), (2, 3, 1), (1, 3, 2), (2, 1, 3), (1, 2, 3))
AGREEMENT = (0., .25, .55)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_recipes():
    return {BASELINE: {"members": tuple(OLD_MEMBERS), "rule": "mean"},
            OLD_PAIR: {"members": ("boost", "original_resnet"), "rule": "mean"}}


def originals(data, previous, cohort, split):
    choices = {**OLD_MEMBERS, "original_resnet": "resnet18__whole__sqrt"}
    scores = {name: load_score_file(previous / identity / f"{split}.npz", cohort, split)
              for name, identity in choices.items()}
    scores[ARCHIVE] = previous_scores(data, cohort, split)
    scores[RETAIN] = np.zeros(len(cohort.indices[split]))
    return scores


def read_scores(data, previous, out, cohort, split, spec):
    scores = originals(data, previous, cohort, split)
    names = [*spec["boost_finalists"], *spec["cnn_variants"],
             *(name for family in FAMILIES for name in spec["head_finalists"][family])]
    scores.update({name: load_score_file(out / name / f"{split}.npz", cohort, split) for name in names})
    return scores


def weighted_rank(ranks, recipe):
    average = np.average(ranks, axis=0, weights=recipe["weights"])
    penalty = recipe["agreement"]
    return (1 - penalty) * average + penalty * ranks.min(axis=0) if penalty else average


def fused(reference, target, recipe):
    if recipe.get("rule") == "mean":
        return ensemble_scores(reference, target, recipe)
    ranks = np.array([percentile(reference[name], target[name]) for name in recipe["members"]])
    return weighted_rank(ranks, recipe)


def fold_ranks(scores, folds):
    return [({name: percentile(s[cal], s[cal]) for name, s in scores.items()},
             {name: percentile(s[cal], s[held]) for name, s in scores.items()}) for cal, held in folds]


def crossfit_ensemble(recipe, ranks, codes, y, folds):
    flags = np.zeros(len(y), dtype=bool)
    for (cal, held), (cal_ranks, held_ranks) in zip(folds, ranks, strict=True):
        a = np.array([cal_ranks[name] for name in recipe["members"]])
        b = np.array([held_ranks[name] for name in recipe["members"]])
        if recipe.get("rule") == "mean":
            before, after = a.mean(axis=0), b.mean(axis=0)
        else:
            before, after = weighted_rank(a, recipe), weighted_rank(b, recipe)
        flags[held] = after > cutoff(before, y[cal], "100")
    return counts(codes, flags)


def members_by_family(rows, model_groups):
    choices = {}
    for family, members in model_groups.items():
        direct = sorted((row for row in rows if row["model"] in members and row["model"] != family), key=protection_first)
        tail = sorted(direct, key=lambda row: (-row["partial_auc_1pct"], row["model"]))
        # Include the baseline, the two cutoff leaders, and the strongest low-false-positive ranker.
        chosen = dict.fromkeys((family, *(r["model"] for r in direct[:2]), *(r["model"] for r in tail)))
        choices[family] = list(chosen)[:4]
    return choices


def prioritize_ensembles(rows, recipes):
    by_retention = sorted(rows, key=protection_first)
    kept = [row["model"] for row in by_retention[:6]]
    signatures = {tuple(recipes[name]["members"]) for name in kept}
    for row in by_retention:
        name = row["model"]
        signature = tuple(recipes[name]["members"])
        if signature not in signatures:
            kept.append(name)
            signatures.add(signature)
        if len(kept) >= 10:
            break
    by_capacity = sorted(rows, key=lambda row: (-row["not_real_flagged"], *protection_first(row)))
    for row in by_capacity:
        if row["model"] not in kept:
            kept.append(row["model"])
        if len(kept) >= 12:
            break
    return kept


def gpu_names():
    yield "mask_original_rot"
    yield "multiscale_original_rot"
    for name in ("mask_ft_inverse", "mask_ft_subtype", "mask_ft_focal", "multiscale_ft_subtype", "multiscale_ft_focal"):
        yield name
        yield name + "_rot"


def lock(data, previous, out, deliver, cohort):
    path = out / "locked_refinement.json"
    if path.exists():
        raise FileExistsError(f"Policies already frozen in {path}")
    spec = {"boost_finalists": load_json(out / "boost_finalists.json")["finalists"],
            "head_finalists": {family: load_json(out / f"{family}_head_finalists.json")["finalists"] for family in FAMILIES},
            "cnn_variants": list(gpu_names())}
    val = read_scores(data, previous, out, cohort, "validation", spec)
    index = cohort.indices["validation"]
    codes, y = cohort.codes[index], cohort.y[index]
    seed, folds, bins = validation_folds(y, cohort.parents[index])
    rows = [{"model": name, "partial_auc_1pct": roc_auc_score(y, scores, max_fpr=.01),
             **crossfit_head(scores, codes, y, folds)} for name, scores in val.items()]
    members = {"boost": ["boost", *spec["boost_finalists"]],
               **{family: [family, *spec["head_finalists"][family],
                           *(n for n in spec["cnn_variants"] if n.startswith(family + "_"))]
                  for family in ("multiscale", "mask")}}
    pools = members_by_family(rows, members)
    ranks = fold_ranks(val, folds)
    fixed_recipes = original_recipes()
    fixed_rows = [{"model": name, **crossfit_ensemble(recipe, ranks, codes, y, folds)}
                  for name, recipe in fixed_recipes.items()]
    recipes, sweep = {}, []
    pools_in_input_order = [pools[family] for family in OLD_MEMBERS]
    for triplet, weights, agreement in product(product(*pools_in_input_order), WEIGHTS, AGREEMENT):
        if triplet == tuple(OLD_MEMBERS) and weights == (1, 1, 1) and agreement == 0:
            continue
        name = f"ensemble_{len(recipes) + 1:04d}"
        recipe = {"members": triplet, "weights": weights, "agreement": agreement}
        recipes[name] = recipe
        sweep.append({"model": name, **crossfit_ensemble(recipe, ranks, codes, y, folds)})
    finalists = prioritize_ensembles(sweep, recipes)
    selected_recipes = {**fixed_recipes, **{name: recipes[name] for name in finalists}}
    finalists_rows = rows + fixed_rows + [r for r in sweep if r["model"] in finalists]
    # Members and operating points are fixed before any new historical test scores are generated.
    leader = min((r for r in finalists_rows if r["model"] != RETAIN and r["not_real_flagged"] > 0), key=protection_first)
    combined = {**val, **{name: fused(val, val, recipe) for name, recipe in selected_recipes.items()}}
    cutoffs = {name: cutoff(scores, y, "100") for name, scores in combined.items()}
    if any(np.any((scores > cutoffs[name]) & (y == 0)) for name, scores in combined.items()):
        raise ValueError("Cutoff failed the 100% calibration rule")
    reference = load_json(previous / "locked_policies.json")["cutoffs"]["all_inputs__rank_mean"]["100"]
    if cutoffs[BASELINE] != reference:
        raise ValueError("Original ensemble cutoff did not reproduce")
    spec.update({"manifest_sha256": cohort.digest, "validation_scores_sha256": scores_fingerprint(val),
                 "validation_fold_seed": seed, "cutoff_policy": "100% protected retention on calibration; strict >; no margin",
                 "selection": "Fewest confirmed-real flags, then fewest ambiguous flags, then most Not-real flags in grouped validation",
                 "validation_selected": leader["model"], "baseline": BASELINE, "cutoffs": cutoffs, "pools": pools,
                 "recipe_count": len(sweep), "recipes": selected_recipes})
    deliver.mkdir(parents=True, exist_ok=True)
    write_rows(deliver / "grouped_validation_finalists.csv", sorted(finalists_rows, key=protection_first))
    write_rows(deliver / "grouped_validation_tiffs.csv", [{"parent_id": parent, "fold": int(fold)} for parent, fold in
               sorted(set(zip(cohort.parents[index], bins)))])
    write_rows(deliver / "ensemble_sweep.csv", ({**row, "boost": recipe["members"][0], "multiscale": recipe["members"][1],
               "mask": recipe["members"][2], "boost_weight": recipe["weights"][0], "multiscale_weight": recipe["weights"][1],
               "mask_weight": recipe["weights"][2], "agreement": recipe["agreement"], "finalist": row["model"] in finalists}
               for row in sorted(sweep, key=protection_first) for recipe in (recipes[row["model"]],)))
    tables = ("boost_screened.csv", "boost_advanced.csv", "boost_fold_results.csv", "boost_training_tiffs.csv",
              *(f"{family}_head_search.csv" for family in FAMILIES))
    for table in tables:
        (deliver / table).write_bytes((out / table).read_bytes())
    write_json(deliver / "locked_refinement.json", spec)
    write_json(path, spec)
    print(f"Froze {len(cutoffs)} comparisons after {len(sweep)} new fusions; selected {leader['model']} on grouped validation.", flush=True)


def description(name, spec, out):
    known = {BASELINE: "Original three-input ensemble", OLD_PAIR: "Original features + ResNet18 average",
             ARCHIVE: "Previous eight-class blend", RETAIN: "Retain all",
             "boost": "Original histogram boosting", "original_resnet": "Original ResNet18",
             "mask": "Original mask EfficientNet-B0", "multiscale": "Original multiscale EfficientNet-B0"}
    if name in known:
        return known[name], "Original models and controls"
    if name in spec["recipes"]:
        r = spec["recipes"][name]
        weights = "/".join(map(str, r["weights"]))
        return f"Blend {int(name.split('_')[-1])} · weights {weights} · agreement {r['agreement']:.0%}", "Ensemble finalists"
    if name.startswith("boost_"):
        config = load_json(out / "boost_search_plan.json")["trials"][name]
        return f"Boost {name[-2:]} · {config['balance']} · {config['settings']['max_leaf_nodes']} leaves", "Boosting finalists"
    family = "Mask" if name.startswith("mask_") else "Multiscale"
    if "_head_" in name:
        point = next(row for row in read_csv(out / f"{family.lower()}_head_search.csv") if row["model"] == name)
        return f"{family} readout · {point['balance']} · C={float(point['inverse_regularization']):g}", "EfficientNet-B0 refinements"
    base, _, mode = name.partition("_ft_")
    del base
    if not mode:
        return f"{family} original · rotation average", "EfficientNet-B0 refinements"
    target = mode.removesuffix("_rot")
    suffix = " · rotation average" if mode.endswith("_rot") else ""
    return f"{family} fine-tune · {target}{suffix}", "EfficientNet-B0 refinements"


def assess(data, previous, out, deliver, cohort):
    spec = load_json(out / "locked_refinement.json")
    validation = read_scores(data, previous, out, cohort, "validation", spec)
    if (spec["manifest_sha256"], spec["validation_scores_sha256"]) != (cohort.digest, scores_fingerprint(validation)):
        raise ValueError("Calibration cohort or score data changed after the policies were locked")
    base_test = read_scores(data, previous, out, cohort, "test", spec)
    test = {**base_test, **{name: fused(validation, base_test, recipe) for name, recipe in spec["recipes"].items()}}
    idx = cohort.indices["test"]
    codes = cohort.codes[idx]
    cv = {r["model"]: r for r in read_csv(deliver / "grouped_validation_finalists.csv")}
    decisions = {model: scores > spec["cutoffs"][model] for model, scores in test.items()}
    parents, parent_ids = np.unique(cohort.parents[idx], return_inverse=True)
    draws = np.random.default_rng(SEED).multinomial(len(parents), [1 / len(parents)] * len(parents), size=4000)
    rows, protected_cases, diffs, strata = [], [], [], []
    samples = np.array([cohort.rows[i]["sample"] for i in idx])
    for name, flags in decisions.items():
        record = counts(codes, flags)
        label, group = description(name, spec, out)
        rows.append({"model": name, "label": label, "group": group, "cutoff": spec["cutoffs"][name],
                     "grouped_val_not_real_flagged": int(cv[name]["not_real_flagged"]),
                     "grouped_val_protected_flagged": int(cv[name]["protected_flagged"]),
                     "grouped_val_confirmed_real_flagged": int(cv[name]["confirmed_real_flagged"]),
                     **record, **grouped_uncertainty(codes, flags, parent_ids, draws)})
        if name != BASELINE:
            diffs.append({"model": name, "baseline": BASELINE, **paired_deltas(codes, flags, decisions[BASELINE], parent_ids, draws)})
        for sample in sorted(set(samples)):
            active = samples == sample
            strata.append({"model": name, "sample": sample, **counts(codes[active], flags[active])})
        for k in np.flatnonzero(flags & (cohort.y[idx] == 0)):
            row = cohort.rows[idx[k]]
            protected_cases.append({"model": name, **{f: row[f] for f in ("key", "parent_id", "sample", "expert_label")},
                                    "score": test[name][k], "cutoff": spec["cutoffs"][name]})
    baseline = next(row for row in rows if row["model"] == BASELINE)
    if (baseline["not_real_flagged"], baseline["protected_flagged"], baseline["grouped_val_not_real_flagged"],
            baseline["grouped_val_protected_flagged"]) != (446, 0, 476, 0):
        raise ValueError("Reference predictions did not reproduce the original 100% study")
    zero_flags = [r for r in rows if r["model"] != RETAIN and r["protected_flagged"] == r["grouped_val_protected_flagged"] == 0]
    historical_leader = min(zero_flags, key=lambda r: (-r["not_real_flagged"], -r["grouped_val_not_real_flagged"], r["model"]))
    val_leader = next(row for row in rows if row["model"] == spec["validation_selected"])
    write_rows(deliver / "model_comparison_100.csv", sorted(rows, key=protection_first))
    write_rows(deliver / "protected_test_flags.csv", protected_cases)
    write_rows(deliver / "historical_paired_deltas.csv", diffs)
    write_rows(deliver / "historical_sample_results.csv", strata)
    write_json(deliver / "result_summary.json", {"baseline": baseline, "validation_selected": val_leader,
                                                 "highest_historical_capacity_with_zero_flags_in_both": historical_leader,
                                                 "historical_tiffs": len(parents)})
    name = historical_leader["model"]
    order = np.argsort(-test[name], kind="stable")
    write_rows(deliver / "historical_review_queue.csv", [{"model": name,
                **{f: cohort.rows[idx[k]][f] for f in ("key", "parent_id", "sample", "roi_name", "expert_label")},
                "score": test[name][k]} for k in order if decisions[name][k]])
    print(f"Assessed {len(test)} 100% cutoffs. Validation chose {val_leader['model']}.", flush=True)
    print(f"Highest historical capacity with zero protected flags in both: {name}, {historical_leader['not_real_flagged']}/1607.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "assess"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/classification-binary-staging"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deliver", type=Path, required=True)
    args = parser.parse_args()
    cohort = Cohort(args.data / "classification-pilot-staging")
    (lock if args.stage == "lock" else assess)(args.data, args.previous, args.out, args.deliver, cohort)


if __name__ == "__main__":
    main()
