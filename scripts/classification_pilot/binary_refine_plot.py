"""Draw the historical comparison at the frozen 100% validation cutoffs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from .inputs import read_csv


GROUPS = ("Ensemble finalists", "Original models and controls", "Boosting finalists", "EfficientNet-B0 refinements")


def plot(directory):
    results = read_csv(directory / "model_comparison_100.csv")
    summary = json.loads((directory / "result_summary.json").read_text(encoding="utf-8"))
    best = summary["highest_historical_capacity_with_zero_flags_in_both"]["model"]
    validation_pick = summary["validation_selected"]["model"]
    baseline = summary["baseline"]["model"]
    ink, navy, amber, teal, muted, grid = "#17233A", "#587898", "#B56833", "#078178", "#536176", "#E1E7EF"
    fig = plt.figure(figsize=(12.2, 3.2 + len(results) * .284), facecolor="white")
    gs = fig.add_gridspec(1, 3, left=.034, right=.978, top=.893, bottom=.075,
                          width_ratios=(.43, .40, .17), wspace=.015)
    names, bars, protected = [fig.add_subplot(gs[0, i]) for i in range(3)]
    names.set_xlim(0, 1)
    protected.set_xlim(0, 1)
    maximum = max(int(r["not_real_flagged"]) for r in results)
    bars.set_xlim(0, max(770, maximum + 160))
    bars.xaxis.set_major_locator(MultipleLocator(150))
    bars.tick_params(axis="x", length=0, pad=8, labelsize=10, colors=muted)
    bars.tick_params(axis="y", left=False, labelleft=False)
    bars.grid(axis="x", color=grid, linewidth=.85)
    bars.set_axisbelow(True)
    for spine in bars.spines.values():
        spine.set_visible(False)
    names.set_axis_off()
    protected.set_axis_off()
    row = 0.
    for group in GROUPS:
        names.text(.01, row, group, va="center", color=ink, fontsize=11.6, fontweight="bold")
        row += 1.05
        members = [r for r in results if r["group"] == group]
        for item in sorted(members, key=lambda x: (-int(x["not_real_flagged"]), x["label"])):
            name, label = item["model"], item["label"]
            test_lost, val_lost = int(item["protected_flagged"]), int(item["grouped_val_protected_flagged"])
            total, denominator = int(item["not_real_flagged"]), int(item["not_real_total"])
            winner = name == best
            emphasized = winner or name == baseline or name == validation_pick
            color = teal if winner else amber if test_lost else navy
            if name == validation_pick:
                label += " · validation pick"
            if winner:
                for axis in (names, bars, protected):
                    axis.axhspan(row - .44, row + .44, color="#E5F4F1", linewidth=0, zorder=0)
            names.text(.018, row, label, va="center", color=teal if winner else ink,
                       fontsize=9.1, fontweight="bold" if emphasized else "regular")
            if total:
                bars.barh(row, total, height=.57, color=color, zorder=3)
            bars.text(total + 12, row, f"{total}  ·  {total / denominator:.1%}", va="center", color=ink,
                      fontsize=9.2, fontweight="bold" if emphasized else "regular")
            for value, pos in ((test_lost, .25), (val_lost, .75)):
                protected.text(pos, row, str(value), ha="center", va="center", fontsize=9.6,
                               color=amber if value else teal if winner else muted,
                               fontweight="bold" if value or winner else "regular")
            row += 1
        row += .48
    for axis in (names, bars, protected):
        axis.set_ylim(row - .6, -.70)
    fig.text(.04, .977, "False detections flagged after model tuning", color=ink, fontsize=24,
             fontweight="bold", va="top")
    fig.text(.04, .950, "Every threshold retained 100% of protected candidates used to set it.",
             color=muted, fontsize=12, va="top")
    fig.text(.04, .926, "Historical test  ·  30 TIFFs  ·  1,607 Not-real candidates  ·  263 protected candidates",
             color=muted, fontsize=10.6, va="top")
    bars.text(0, 1.016, "Not-real flagged on test", transform=bars.transAxes, ha="left",
              color=ink, fontsize=10.5, fontweight="bold")
    protected.text(.5, 1.031, "Protected flagged", transform=protected.transAxes, ha="center",
                   color=ink, fontsize=10.5, fontweight="bold")
    for pos, sub in ((.25, "Test"), (.75, "Grouped val.")):
        protected.text(pos, 1.016, sub, transform=protected.transAxes, ha="center", color=muted, fontsize=9)
    fig.legend(handles=[
        Line2D([0], [0], color=teal, lw=6, label="Best result with zero protected flags in both evaluations"),
        Line2D([0], [0], color=amber, lw=6, label="Flagged protected candidates on test"),
        Line2D([0], [0], color=navy, lw=6, label="Other results"),
    ], loc="lower left", bbox_to_anchor=(.034, .032), frameon=False, ncol=3, fontsize=9.1,
       columnspacing=1.65, handlelength=1.6, labelcolor=ink)
    fig.text(.04, .024, "Blend weights are shown in this order: boosting, multiscale image, mask.", color=muted, fontsize=9.5)
    fig.savefig(directory / "refinement_100_by_model.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deliver", type=Path, required=True)
    plot(parser.parse_args().deliver)
