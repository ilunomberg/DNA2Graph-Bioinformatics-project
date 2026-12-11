"""Draw the shared-candidate and leave-one-sample-out comparisons."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

from .inputs import read_csv


HISTORICAL = (
    ("v2_shipped", "shipped", "v2 shipped cutoff"), ("blend_1962", "100", "Blend 1962"),
    ("both_plus_cnns", "100", "Both graph feature sets + CNNs"), ("refit_plus_cnns", "100", "v2 refit + CNNs"),
    ("combined_graph", "100", "Both graph feature sets"), ("ours_graph", "100", "Our graph features"),
    ("v2_refit", "100", "v2 graph features refit"), ("shipped_plus_cnns", "100", "v2 shipped + CNNs"),
    ("v2_shipped", "100", "v2 shipped recalibrated"),
)
HELD = (
    ("ours_graph", "Our graph features"), ("v2_refit", "v2 graph features refit"),
    ("combined_graph", "Both graph feature sets"), ("v2_graph_gray", "v2 graph + grayscale measurements"),
    ("ours_plus_resnet", "Our graph + ResNet18"), ("v2_plus_resnet", "v2 refit + ResNet18"),
    ("both_plus_resnet", "Both graph feature sets + ResNet18"),
)
SAMPLES = ("Rac19_A1", "Rac19_A3", "Rac19_A5")


def plot(directory):
    rows = {(row["context"], row["model"], row["policy"]): row for row in read_csv(directory / "comparison.csv")}
    ink, muted, blue, teal, amber, grid = "#17233A", "#52637A", "#597B9D", "#0B7772", "#B3693C", "#E0E7EE"
    fig = plt.figure(figsize=(10.8, 8.7), facecolor="white")
    gs = fig.add_gridspec(2, 1, left=.328, right=.97, top=.86, bottom=.08, height_ratios=(1.07, 1), hspace=.60)
    a, b = [fig.add_subplot(g) for g in gs]
    for i, (model, policy, label) in enumerate(HISTORICAL):
        r = rows["historical", model, policy]
        n, d = int(r["not_real_flagged"]), int(r["not_real_total"])
        protected = int(r["protected_flagged"])
        color = amber if protected else teal if model == "blend_1962" else blue
        a.barh(i, n / d, height=.54, color=color, zorder=3)
        a.text(n / d + .007, i, f"{n} ({n/d:.1%})   |   {protected} protected", va="center", fontsize=9.6, color=ink)
    a.set_title("Same 30 test TIFFs", loc="left", fontsize=13.3, fontweight="bold", color=ink, pad=12)
    a.set_yticks(range(len(HISTORICAL)), labels=[label for _, _, label in HISTORICAL])
    a.invert_yaxis()
    a.set_xlim(0, .555)
    a.xaxis.set_major_formatter(PercentFormatter(1))
    a.set_xlabel("Share of 1,607 Not-real candidates flagged", color=ink, labelpad=6)
    a.grid(axis="x", color=grid, linewidth=.8)
    for axis in (a, b):
        axis.tick_params(length=0, pad=8, colors=muted, labelsize=10)
        for side in axis.spines.values():
            side.set_visible(False)

    rates, protected = [], []
    for model, _ in HELD:
        sample_rows = [rows[s, model, "100"] for s in SAMPLES]
        rates.append([int(r["not_real_flagged"]) / int(r["not_real_total"]) for r in sample_rows])
        protected.append([int(r["protected_flagged"]) for r in sample_rows])
    b.imshow(rates, aspect="auto", cmap=LinearSegmentedColormap.from_list("flag_rate", ["#F4F7FA", "#A9CFDC"]),
             vmin=0, vmax=.33)
    for y in range(len(HELD)):
        for x in range(len(SAMPLES)):
            b.text(x, y, f"{rates[y][x]:.1%}   |   {protected[y][x]} protected", ha="center", va="center",
                   fontsize=10., color=ink if not protected[y][x] else "#842F18")
    b.set_title("One entire sample held out at a time", loc="left", fontsize=13.3, fontweight="bold", color=ink, pad=12)
    b.set_xticks(range(len(SAMPLES)), labels=SAMPLES)
    b.set_yticks(range(len(HELD)), labels=[label for _, label in HELD])
    b.set_xticks(np.arange(len(SAMPLES))+0.5, minor=True)
    b.set_yticks(np.arange(len(HELD))+0.5, minor=True)
    b.grid(which="minor", color="white", linewidth=1.3)
    b.tick_params(which="minor", length=0)
    fig.text(.05,.957,"DNA2Graph v2 classifier comparison",fontsize=24,fontweight="bold",color=ink,va="top")
    fig.text(.05,.913,"Percentages show false detections flagged. Protected flags count real and ambiguous candidates together.",
             fontsize=10.4,color=muted,va="top")
    fig.text(.05,.020,"All cutoffs were set to keep 100% of protected validation candidates, except the v2 shipped cutoff.",
             fontsize=9.5,color=muted)
    fig.savefig(directory / "v2_comparison.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deliver", type=Path, default=Path("output/dna2graph-v2-comparison"))
    plot(parser.parse_args().deliver)
