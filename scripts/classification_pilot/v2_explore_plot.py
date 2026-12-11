"""Plot the sample-holdout comparisons at the primary validation cutoff."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


MODELS = (
    ("ours_graph", "Our graph features"),
    ("v2_refit", "Federico’s v2 features, refit"),
    ("v2_sample_weighted", "v2 with equal sample weight"),
    ("walk_set", "Walk pooling"),
    ("walk_gnn", "Walk graph neural net"),
    ("cnn_only", "ResNet18 only"),
    ("v2_refit__cnn20__route010", "v2 + selective ResNet18"),
)
INK = "#182b39"
GREY = "#596b76"
TEAL = "#06776d"
BLUE = "#6e8fa7"


def rate(row, numerator, denominator):
    return 100 * int(row[numerator]) / int(row[denominator])


def comparisons(ax, rows):
    names = [name for _, name in MODELS]
    models = [rows[key] for key, _ in MODELS]
    rejected = [rate(row, "not_real_flagged", "not_real_total") for row in models]
    losses = [int(row["protected_flagged"]) for row in models]
    ax.barh(names, rejected, color=[TEAL if loss == 0 else BLUE for loss in losses], height=.58)
    for i, (value, loss) in enumerate(zip(rejected, losses, strict=True)):
        ax.text(value + .35, i, f"{value:.1f}%   ·   {loss} protected flagged", va="center",
                color=TEAL if loss == 0 else INK, fontsize=9, weight="semibold" if loss == 0 else "normal")
    ax.invert_yaxis()
    ax.set_xlim(0, 27.5)
    ax.set_xticks(range(0, 26, 5), labels=[f"{n}%" for n in range(0, 26, 5)])
    ax.set_xlabel("False detections flagged", loc="left", color=GREY)
    ax.set_title("Graph and image models", loc="left", weight="semibold", pad=15)
    ax.grid(axis="x")


def routing(ax, rows):
    models = [rows[f"v2_refit__cnn20__route{budget:03d}"] for budget in (10, 25, 50, 100)]
    calls = [rate(row, "cnn_calls", "candidates") for row in models]
    rejected = [rate(row, "not_real_flagged", "not_real_total") for row in models]
    losses = [int(row["protected_flagged"]) for row in models]
    ax.plot(calls, rejected, color="#9fb0bb", lw=1.5)
    for x, y, loss in zip(calls, rejected, losses, strict=True):
        ax.scatter(x, y, s=74, zorder=3, color=TEAL if loss == 0 else BLUE, edgecolors="white", linewidths=1)
    ax.annotate(f"{calls[0]:.1f}% sent to CNN\n{rejected[0]:.1f}% flagged\n0 protected flagged",
                (calls[0], rejected[0]), xytext=(10, -5), textcoords="offset points", va="top",
                color=TEAL, weight="semibold", fontsize=9)
    ax.annotate(f"{rejected[1]:.1f}% flagged at all three larger settings\n1 real and 1 ambiguous flagged",
                (calls[1], rejected[1]), xytext=(0, 13), textcoords="offset points", va="bottom",
                color=INK, fontsize=9)
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 8)
    ax.set_xticks(range(0, 101, 25))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Candidates sent to the CNN", loc="left", color=GREY)
    ax.set_ylabel("False detections flagged", color=GREY)
    ax.set_title("Sending more candidates to the CNN", loc="left", weight="semibold", pad=15)
    ax.grid(axis="y")


def plot(folder):
    with (folder / "sample_holdout_totals.csv").open(encoding="utf-8", newline="") as handle:
        rows = {r["model"]: r for r in csv.DictReader(handle) if r["policy"] == "100"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#ccd8df", "axes.titlecolor": INK, "axes.axisbelow": True,
                         "grid.color": "#e4ebef", "xtick.color": GREY, "ytick.color": GREY})
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": (1.14, 1)})
    fig.subplots_adjust(left=.18, right=.97, top=.74, bottom=.22, wspace=.34)
    fig.text(.042, .93, "How the classifiers transfer across sample groups", size=19, weight="semibold")
    fig.text(.043, .865, "Each cutoff kept 100% of protected validation candidates. "
             "Results combine three whole-sample holdouts.", color=GREY, size=11)
    fig.text(.043, .065, "Test set  ·  10,660 false detections  ·  1,688 real structures  ·  98 ambiguous candidates",
             color=GREY, size=10)
    comparisons(left, rows)
    routing(right, rows)
    for ax in (left, right):
        ax.tick_params(length=0, pad=6)
    fig.savefig(folder / "exploration.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-v2-exploration"))
    plot(parser.parse_args().deliver)
