"""Plot the shared whole-sample comparison at the 100% validation cutoff."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


MODELS = (
    ("ensemble_1962", "Blend 1962"),
    ("ensemble_1068", "Blend 1068"),
    ("ensemble_0656", "Blend 656"),
    ("ensemble_0807", "Blend 807"),
    ("ensemble_0883", "Blend 883"),
    ("original_three_input", "Original three-input ensemble"),
    ("multiscale", "Our multiscale EfficientNet-B0"),
    ("ensemble_1962_v2_swap", "Blend 1962 with v2 graph features"),
    ("v2_sample_weighted", "v2 with equal sample weight"),
    ("v2_refit__cnn20__route010", "v2 + selective ResNet18"),
)
INK = "#172b39"
GREY = "#536a79"
COLORS = {"ours": "#527da0", "v2": "#13776d"}


def rate(row):
    return 100 * int(row["not_real_flagged"]) / int(row["not_real_total"])


def main(folder):
    with (folder / "pooled.csv").open(encoding="utf-8", newline="") as handle:
        rows = {r["model"]: r for r in csv.DictReader(handle) if r["policy"] == "100"}
    groups = len(json.loads((folder / "matched_cutoffs.json").read_text(encoding="utf-8"))["cutoffs"])
    totals = rows[MODELS[0][0]]
    amounts = [rate(rows[model]) for model, _ in MODELS]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": (2.1, 1)})
    fig.subplots_adjust(left=.295, right=.95, top=.75, bottom=.16, wspace=.23)
    fig.text(.055, .92, "The same test samples for every classifier", fontsize=18, weight="semibold", color=INK)
    fig.text(.055, .855, "Cutoffs kept 100% of real and ambiguous candidates in validation from the other samples.",
             fontsize=10, color=GREY)
    fig.text(.055, .045, f"{groups} held-out sample groups · {int(totals['not_real_total']):,} false detections · "
             f"{int(totals['confirmed_real_total']):,} real · {int(totals['ambiguous_total']):,} ambiguous",
             fontsize=10, color=GREY)
    fill = [COLORS["ours"]] * 7 + [COLORS["v2"]] * 3
    left.barh(range(len(MODELS)), amounts, height=.59, color=fill, zorder=2)
    ceiling = max(max(amounts) * 1.22, 7)
    left.set_xlim(0, ceiling)
    left.set_yticks(range(len(MODELS)), [label for _, label in MODELS])
    left.invert_yaxis()
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.set_title("False detections ruled out", loc="left", weight="semibold", color=INK, fontsize=11, pad=12)
    left.grid(axis="x", color="#e0e8ed")
    for i, amount in enumerate(amounts):
        left.text(amount + ceiling * .025, i, f"{amount:.1f}%", va="center", color=INK, fontsize=9)
    right.set_ylim(left.get_ylim())
    right.set_xlim(0, 1)
    right.set_title("Candidates wrongly ruled out", loc="left", weight="semibold", color=INK, fontsize=11, pad=12)
    for i, (model, _) in enumerate(MODELS):
        row = rows[model]
        real, ambiguous = int(row["confirmed_real_flagged"]), int(row["ambiguous_flagged"])
        right.text(0, i, f"{real} real  ·  {ambiguous} ambiguous", va="center", fontsize=10,
                   color=GREY if real + ambiguous else COLORS["v2"], weight="normal" if real + ambiguous else "semibold")
    left.tick_params(axis="both", length=0, pad=7, colors=GREY)
    for side in ("top", "right", "left"):
        left.spines[side].set_visible(False)
    left.spines["bottom"].set_color("#c8d6df")
    right.set_axis_off()
    fig.savefig(folder / "matched_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-matched-holdouts"))
    main(parser.parse_args().deliver)
