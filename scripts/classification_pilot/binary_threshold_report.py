"""Build the five-model threshold sweep from frozen binary-refinement scores."""

import argparse
from html import escape
import json
from pathlib import Path

import numpy as np
from plotly.offline import get_plotlyjs

from .binary_data import AMBIGUOUS, NOT_REAL, Cohort
from .binary_refine_results import fold_ranks, fused, load_json, read_scores, weighted_rank
from .binary_results import counts, scores_fingerprint, validation_folds
from .inputs import read_csv, write_rows


MODELS = (
    ("ensemble_1962", "Blend 1962", "Most false detections flagged with zero protected flags at the original 100% cutoff."),
    ("ensemble_1068", "Blend 1068", "The next-highest test result with zero protected flags at the original 100% cutoff."),
    ("ensemble_0807", "Blend 807", "A higher-flagging alternative that flagged one real structure at the original cutoff."),
    ("ensemble_0883", "Blend 883", "The refinement selected on grouped validation before historical testing."),
    ("original_three_input", "Original three-input ensemble", "The baseline from before the model refinement."),
)
TARGETS = (1000, 995, 990, 980, 970, 950, 920, 900)


def cutoff_at(scores, labels, permille):
    protected = np.sort(scores[labels != NOT_REAL])[::-1]
    allowed = (1000 - permille) * len(protected) // 1000
    return float(protected[allowed])


def fold_fusion(recipe, ranks):
    selected = np.array([ranks[name] for name in recipe["members"]])
    return selected.mean(axis=0) if recipe.get("rule") == "mean" else weighted_rank(selected, recipe)


def grouped_flags(recipe, ranks, folds, labels, target):
    decisions = np.zeros(len(labels), dtype=bool)
    for (cal, held), (cal_ranks, held_ranks) in zip(folds, ranks, strict=True):
        boundary = cutoff_at(fold_fusion(recipe, cal_ranks), labels[cal], target)
        decisions[held] = fold_fusion(recipe, held_ranks) > boundary
    return decisions


def historical_curve(scores, codes):
    """Count every reachable decision and switch tied scores as a group."""
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
    groups = codes[order]
    not_real = groups == NOT_REAL
    ambiguous = np.isin(groups, AMBIGUOUS)
    confirmed = ~(not_real | ambiguous)
    return {"real_kept": np.r_[confirmed.sum(), confirmed.sum() - confirmed.cumsum()[ends]].tolist(),
            "ambiguous_kept": np.r_[ambiguous.sum(), ambiguous.sum() - ambiguous.cumsum()[ends]].tolist(),
            "not_real_flagged": np.r_[0, not_real.cumsum()[ends]].tolist(),
            "cutoff": np.r_[ordered[0], np.nextafter(ordered[ends], -np.inf)].tolist()}


def meet_counts(codes, flags):
    result = counts(codes, flags)
    for kind in ("confirmed_real", "ambiguous", "protected"):
        result[f"{kind}_kept"] = result[f"{kind}_total"] - result[f"{kind}_flagged"]
    return result


def build_data(data, previous, refinement, results):
    cohort = Cohort(data / "classification-pilot-staging")
    frozen = load_json(refinement / "locked_refinement.json")
    validation = read_scores(data, previous, refinement, cohort, "validation", frozen)
    if (frozen["manifest_sha256"], frozen["validation_scores_sha256"]) != (cohort.digest, scores_fingerprint(validation)):
        raise ValueError("The candidate manifest or saved validation scores changed")
    test = read_scores(data, previous, refinement, cohort, "test", frozen)
    v_index, t_index = cohort.indices["validation"], cohort.indices["test"]
    labels, v_codes, t_codes = cohort.y[v_index], cohort.codes[v_index], cohort.codes[t_index]
    seed, folds, _ = validation_folds(labels, cohort.parents[v_index])
    if seed != frozen["validation_fold_seed"]:
        raise ValueError("The grouped validation folds changed")
    saved = {r["model"]: r for r in read_csv(results / "model_comparison_100.csv")}
    relevant = {name for model, _, _ in MODELS for name in frozen["recipes"][model]["members"]}
    ranks = fold_ranks({name: validation[name] for name in relevant}, folds)
    models, results_rows = [], []
    for model, label, role in MODELS:
        recipe = frozen["recipes"][model]
        val_scores = fused(validation, validation, recipe)
        historic_scores = fused(validation, test, recipe)
        points = []
        for permille in TARGETS:
            boundary = cutoff_at(val_scores, labels, permille)
            val = meet_counts(v_codes, val_scores > boundary)
            grouped = meet_counts(v_codes, grouped_flags(recipe, ranks, folds, labels, permille))
            historic = meet_counts(t_codes, historic_scores > boundary)
            if val["protected_kept"] * 1000 < val["protected_total"] * permille:
                raise ValueError(f"Calibration misses the target for {model} at {permille / 10:g}%")
            if permille == 1000:
                if boundary != frozen["cutoffs"][model]:
                    raise ValueError(f"The original 100% cutoff changed for {model}")
                for field in ("not_real_flagged", "confirmed_real_flagged", "ambiguous_flagged", "protected_flagged"):
                    if historic[field] != int(saved[model][field]):
                        raise ValueError(f"Historical baseline changed for {model} and {field}")
                if grouped["protected_flagged"] != int(saved[model]["grouped_val_protected_flagged"]):
                    raise ValueError(f"Grouped validation baseline changed for {model}")
            record = {"model": model, "label": label, "validation_target_pct": permille / 10,
                      "score_cutoff": boundary, "calibration_protected_kept": val["protected_kept"],
                      "calibration_protected_total": val["protected_total"],
                      **{f"grouped_validation_{key}": value for key, value in grouped.items()},
                      **{f"test_{key}": value for key, value in historic.items()}}
            points.append(record)
            results_rows.append(record)
        models.append({"model": model, "label": label, "role": role, "points": points,
                       "curve": historical_curve(historic_scores, t_codes)})
    return models, results_rows


def format_test(row):
    n = row["test_not_real_flagged"]
    d = row["test_not_real_total"]
    return f"{n:,} of {d:,} ({n / d:.1%})"


def report(path, models, rows):
    template = Path(__file__).with_name("binary_threshold_report.html").read_text(encoding="utf-8")
    baseline = [m["points"][0] for m in models]
    overview = "\n".join(f"<tr><th scope='row'>{escape(p['label'])}</th><td>{format_test(p)}</td>"
                         f"<td>{p['test_confirmed_real_kept']} / {p['test_confirmed_real_total']}</td>"
                         f"<td>{p['test_ambiguous_kept']} / {p['test_ambiguous_total']}</td></tr>" for p in baseline)
    sections = []
    for i, model in enumerate(models):
        body = []
        for point in model["points"]:
            body.append(f"<tr><th scope='row'>{point['validation_target_pct']:g}%</th><td>{format_test(point)}</td>"
                        f"<td>{point['test_confirmed_real_kept']} / {point['test_confirmed_real_total']}</td>"
                        f"<td>{point['test_ambiguous_kept']} / {point['test_ambiguous_total']}</td>"
                        f"<td>{point['grouped_validation_confirmed_real_kept']} / {point['grouped_validation_confirmed_real_total']}</td>"
                        f"<td>{point['grouped_validation_ambiguous_kept']} / {point['grouped_validation_ambiguous_total']}</td></tr>")
        sections.append(f"""
        <section class="model" aria-labelledby="model-heading-{i}">
          <h2 id="model-heading-{i}">{escape(model['label'])}</h2>
          <p class="muted">{escape(model['role'])}</p>
          <div class="chart-grid">
            <div class="chart" id="chart-{i}" role="img" aria-label="Trade-off between false detections flagged and real structures kept for {escape(model['label'])}"></div>
            <dl class="readout" id="readout-{i}">
              <div><dt>False detections flagged</dt><dd data-value="not-real">{format_test(model['points'][0])}</dd></div>
              <div><dt>Real structures kept</dt><dd data-value="confirmed">{model['points'][0]['test_confirmed_real_kept']} of 249</dd></div>
              <div><dt>Ambiguous candidates kept</dt><dd data-value="ambiguous">{model['points'][0]['test_ambiguous_kept']} of 14</dd></div>
              <div><dt>Grouped validation protected kept</dt><dd data-value="grouped">{model['points'][0]['grouped_validation_protected_kept']} of 271</dd></div>
            </dl>
          </div>
          <details>
            <summary>Exact counts at every cutoff</summary>
            <div class="table-scroll"><table><thead><tr><th rowspan="2" scope="col">Validation<br>target</th>
            <th colspan="3" scope="colgroup">Historical test</th><th colspan="2" scope="colgroup">Grouped validation</th></tr>
            <tr><th scope="col">Not-real flagged</th><th scope="col">Real kept</th><th scope="col">Ambiguous kept</th>
            <th scope="col">Real kept</th><th scope="col">Ambiguous kept</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>
          </details>
        </section>""")
    v1068 = next(r for r in rows if r["model"] == "ensemble_1068" and r["validation_target_pct"] == 99)
    v1962 = next(r for r in rows if r["model"] == "ensemble_1962" and r["validation_target_pct"] == 98)
    findings = (f"At the 99% validation target, Blend 1068 flagged {format_test(v1068)} and kept all 263 protected candidates "
                f"on the historical test images. In grouped validation it flagged {v1068['grouped_validation_confirmed_real_flagged']} "
                f"real structures and {v1068['grouped_validation_ambiguous_flagged']} ambiguous candidates. At the 98% target, "
                f"Blend 1962 flagged {format_test(v1962)} and flagged {v1962['test_confirmed_real_flagged']} real structures "
                f"and {v1962['test_ambiguous_flagged']} ambiguous candidate on the historical test images.")
    lower = min(r["test_confirmed_real_kept"] for r in rows) - 1
    values = {"PLOTLY": get_plotlyjs(), "DATA": json.dumps({"models": models, "min_real": lower}, separators=(",", ":")),
              "OVERVIEW": overview, "SECTIONS": "\n".join(sections), "FINDINGS": escape(findings),
              "OPTIONS": "".join(f"<option value='{i}'>{p / 10:g}%</option>" for i, p in enumerate(TARGETS))}
    for key, replacement in values.items():
        template = template.replace(f"@@{key}@@", replacement)
    path.write_text(template, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--previous", type=Path, default=Path("data/classification-binary-staging"))
    parser.add_argument("--refinement", type=Path, default=Path("data/classification-binary-refinement"))
    parser.add_argument("--results", type=Path, default=Path("output/nonlinear-binary-refinement"))
    parser.add_argument("--deliver", type=Path, required=True)
    args = parser.parse_args()
    models, rows = build_data(args.data, args.previous, args.refinement, args.results)
    args.deliver.mkdir(parents=True, exist_ok=True)
    write_rows(args.deliver / "threshold_results.csv", rows)
    report(args.deliver / "threshold_tradeoffs.html", models, rows)
    print(f"Verified all five frozen cutoffs and built the plots from {len(rows)} validation-defined points.")


if __name__ == "__main__":
    main()
