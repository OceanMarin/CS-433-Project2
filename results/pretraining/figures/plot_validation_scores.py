"""Reproduce the allocation figure from the bundled runs.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
with (ROOT / "runs.csv").open(encoding="utf-8", newline="") as handle:
    runs = [r for r in csv.DictReader(handle) if r["sft_recipe"] in {"original-baseline", "fixed-allocation"}]
for run in runs:
    run["share"] = 100 * float(run["sft_flops"]) / float(run["training_flops"])
    run["score"] = float(run["overall_pct"])

style = {
    "baseline": ("D", "#424b5a", "Original baseline"),
    "coarse": ("o", "#006ba4", "Coarse sweep"),
    "refinement": ("s", "#9a4e00", "Refinement"),
    "full-budget": ("^", "#007b60", "Full-budget runs"),
}
fig, (small, full) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
fig.patch.set_facecolor("white")
for axis, groups, label, limits in (
    (small, ("baseline", "coarse", "refinement"), "Smaller budget", (0, 14)),
    (full, ("full-budget",), "Full budget", (4.8, 8.3)),
):
    subset = [run for run in runs if run["study"] in groups]
    cost = float(subset[0]["training_flops"]) / 1e18
    axis.set_title(f"{label}\n{cost:.4g} x 10¹⁸ training FLOPs", loc="left", fontsize=12, weight="bold")
    for group in groups:
        marker, color, name = style[group]
        data = [run for run in subset if run["study"] == group]
        axis.scatter([run["share"] for run in data], [run["score"] for run in data],
                     label=name, marker=marker, color=color, s=53, zorder=4)
    best = max(subset, key=lambda run: run["score"])
    axis.annotate(f'Best observed: {best["score"]:.2f}%',
                  (best["share"], best["score"]), xytext=(0, 11),
                  textcoords="offset points", ha="center", fontsize=9, weight="bold")
    axis.set(xlim=limits, ylim=(0, 11), xlabel="SFT share of training FLOPs")
    if groups == ("full-budget",):
        axis.set_xticks([run["share"] for run in subset])
        axis.xaxis.set_major_formatter(PercentFormatter(decimals=2))
    else:
        axis.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axis.grid(axis="y", color="#e1e5e9")
    axis.set_axisbelow(True)
    axis.spines[["right", "top"]].set_visible(False)
    axis.legend(loc="lower right", frameon=False, fontsize=9)
small.set_ylabel("Overall public validation score")
fig.suptitle("Validation scores by pretraining and SFT allocation", x=0.085,
             ha="left", fontsize=15, weight="bold")
fig.subplots_adjust(top=0.75, bottom=0.22, left=0.085, right=0.98, wspace=0.23)
fig.text(0.085, 0.045, "Each marker is one run scored on the same 638 problems. Panels share the score scale and use different x-axis ranges.",
         fontsize=9, color="#424b5a")
fig.savefig(ROOT / "figures" / "validation-scores-by-allocation.png", dpi=200,
            metadata={"Title": "Validation scores by pretraining and SFT allocation"})

