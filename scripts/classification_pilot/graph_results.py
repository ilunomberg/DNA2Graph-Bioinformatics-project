"""Summarize paired TIFF-level uncertainty and plot the graph comparison."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .graph_study import BUBBLE, SEED, target_arrays
from .inputs import read_csv, write_rows


DISPLAY = {
    "graph": "Graph", "gray": "Grayscale along trace", "combined": "Graph + grayscale",
    "saved_multiscale": "Multiscale CNN", "saved_mask": "Mask-only CNN", "saved_blend": "CNN score blend",
}
COLORS = ("#4e7894", "#879fb0", "#1a5859", "#75659d", "#aa97bd", "#483667")


def paired_intervals(out, cohort, model_pairs, iterations=1_000):
    models = {model for pair in model_pairs for model in pair}
    tables = {model: read_csv(out / f"{cohort}_{model}_predictions.csv") for model in models}
    reference = next(iter(tables.values()))
    labels, parents = target_arrays(reference)
    if any([row["key"] for row in rows] != [row["key"] for row in reference] for rows in tables.values()):
        raise ValueError(f"{cohort} scores have different candidate order")
    _, parent_ids = np.unique(parents, return_inverse=True)
    parent_count = parent_ids.max() + 1
    predicted = {model: np.array([int(row["predicted_code"]) - 1 for row in rows])
                 for model, rows in tables.items()}
    confusion_indices = {model: 8 * labels + prediction for model, prediction in predicted.items()}
    ranked = {model: np.argsort(-np.array([float(row["score_4"]) for row in rows]), kind="stable")
              for model, rows in tables.items()}
    tie_ends = {}
    for model, order in ranked.items():
        scores = np.array([float(row["score_4"]) for row in tables[model]])[order]
        tie_ends[model] = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    flags = {model: np.array([row["flag_99"] == "True" for row in rows]) for model, rows in tables.items()}

    def measure(weights):
        positive = weights[labels == BUBBLE].sum()
        metrics = {}
        for model in models:
            confusion = np.bincount(confusion_indices[model], weights=weights, minlength=64).reshape(8, 8)
            correct = np.diag(confusion)
            totals = confusion.sum(axis=0) + confusion.sum(axis=1)
            macro = np.mean(np.divide(2 * correct, totals, out=np.zeros(8), where=totals != 0))
            order, ends = ranked[model], tie_ends[model]
            ranked_weights = weights[order]
            detected = np.cumsum(ranked_weights * (labels[order] == BUBBLE))[ends]
            seen = np.cumsum(ranked_weights)[ends]
            precision = detected / np.maximum(seen, 1)
            ap = np.diff(np.r_[0, detected]) @ precision / positive if positive else np.nan
            metrics[model] = np.array([macro, ap, weights[flags[model] & (labels == 0)].sum(),
                                       weights[flags[model] & (labels != 0)].sum()])
        return np.array([metrics[model] - metrics[reference] for model, reference in model_pairs])

    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(iterations):
        parent_weight = np.bincount(rng.integers(parent_count, size=parent_count), minlength=parent_count)
        deltas.append(measure(parent_weight[parent_ids]))
    estimates = measure(np.ones(len(labels)))
    lower, upper = np.nanpercentile(deltas, [2.5, 97.5], axis=0)
    return [{"cohort": cohort, "model": model, "reference": baseline, "metric": name,
             "delta": estimates[pair, metric], "lower_95": lower[pair, metric], "upper_95": upper[pair, metric]}
            for pair, (model, baseline) in enumerate(model_pairs)
            for metric, name in enumerate(("macro_f1", "bubble_ap", "not_real_flagged_99", "other_flagged_99"))]


def plot(out):
    summary = {(row["cohort"], row["model"]): row for row in read_csv(out / "summary.csv")}
    classes = {(row["cohort"], row["model"]): row for row in read_csv(out / "per_class.csv")
               if row["code"] == "4"}
    screening = {(row["cohort"], row["model"]): row for row in read_csv(out / "not_real_screening.csv")
                 if row["target_retention"] == "0.99"}
    max_capture = max(int(row["not_real_flagged"]) / int(row["not_real_total"])
                      for (cohort, _), row in screening.items() if cohort != "original_validation")
    figure, axes = plt.subplots(2, 2, figsize=(11.6, 8), layout="constrained")
    cohorts = (("development", list(DISPLAY)[:3], "Grouped development folds"),
               ("historical", list(DISPLAY), "Previously used test TIFFs"))
    for row_index, (cohort, models, title) in enumerate(cohorts):
        pos = np.arange(len(models))
        ax = axes[row_index, 0]
        macro = [float(summary[cohort, model]["macro_f1"]) for model in models]
        ax.barh(pos, macro, color=COLORS[:len(models)], height=.55)
        for i, (model, score) in enumerate(zip(models, macro)):
            bubble = classes[cohort, model]
            ax.text(score + .015, i, f"{score:.3f}  ·  Bubble {bubble['correct']}/{bubble['support']}",
                    va="center", fontsize=9)
        ax.set_xlim(0, .75)
        ax.set_xlabel("Macro F1")
        ax.set_title(title, loc="left")
        ax.set_yticks(pos, [DISPLAY[model] for model in models])
        ax.invert_yaxis()

        ax = axes[row_index, 1]
        screen = [screening[cohort, model] for model in models]
        captured = [int(item["not_real_flagged"]) / int(item["not_real_total"]) for item in screen]
        ax.barh(pos, captured, color=COLORS[:len(models)], height=.55)
        for i, (share, item) in enumerate(zip(captured, screen)):
            count = int(item["others_flagged"])
            noun = "other" if count == 1 else "others"
            ax.text(share + .015, i, f"{share:.0%}  ·  {count} {noun} flagged",
                    va="center", fontsize=9)
        ax.set_xlim(0, max(.55, max_capture + .32))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Share of Not-real candidates flagged")
        ax.set_title("Review cutoff calibrated for 99% retention", loc="left")
        ax.set_yticks(pos, [DISPLAY[model] for model in models])
        ax.invert_yaxis()
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.tick_params(axis="y", length=0)
    figure.suptitle("DNA2Graph nonlinear-candidate classifier pilot", fontsize=17, fontweight="bold")
    figure.savefig(out / "comparison.png", dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dev = (("combined", "graph"), ("combined", "gray"))
    historical = (*dev, ("combined", "saved_multiscale"), ("saved_blend", "saved_multiscale"))
    write_rows(args.out / "paired_tiff_intervals.csv",
               paired_intervals(args.out, "development", dev) + paired_intervals(args.out, "historical", historical))
    plot(args.out)
