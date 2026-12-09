"""Plot the verified size-sweep tables in RESULTS.md."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEPTHS = ("d10", "d12", "d14", "d16")
STEPS = (75, 100)
SEEDS = (1, 2, 42)
SCORE_STYLES = (("#0072B2", "o", "--"), ("#D55E00", "s", "-"))
DOMAIN_STYLES = (("#0072B2", "o", "-"), ("#D55E00", "s", "--"), ("#007A59", "^", "-."))
DOMAINS = ("FineWeb", "FineMath", "CodeParrot")


def verified_tables(report):
    bpb = {}
    scores = {}
    means = {}
    for line in report.splitlines():
        if not line.startswith("| d"):
            continue
        parts = [cell.strip() for cell in line.split("|")[1:-1]]
        depth = parts[0]
        if depth not in DEPTHS:
            continue
        if len(parts) == 13:
            bpb[depth] = [float(value) if value != "Pending" else np.nan for value in parts[8:11]]
        if len(parts) == 11:
            step, seed = int(parts[1]), parts[2]
            percent = float(parts[4].removesuffix("%"))
            if seed == "Mean":
                means[depth, step] = percent
            else:
                scores[depth, step, int(seed)] = percent
    return (
        np.asarray([bpb[depth] for depth in DEPTHS]),
        np.asarray([[means.get((depth, step), np.nan) for step in STEPS] for depth in DEPTHS]),
        np.asarray([[[scores.get((depth, step, seed), np.nan) for seed in SEEDS] for step in STEPS]
                    for depth in DEPTHS]),
    )


def main(report, output):
    bpb, means, scores = verified_tables(report.read_text(encoding="utf-8"))
    budget = json.loads(report.with_name("budget-preflight.json").read_text())
    params = np.array([budget[depth]["total_params"] / 1e6 for depth in DEPTHS])
    ratios = np.array([budget[depth]["positions"] / budget[depth]["scaling_params"] for depth in DEPTHS])
    with plt.rc_context({"svg.fonttype": "none", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True}):
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharex="col", sharey="row", layout="constrained")
        fig.suptitle("Model size at 2.83 × 10¹⁸ pretraining FLOPs", fontsize=14, fontweight="semibold")
        for col, (x, label, precision) in enumerate((
            (params, "Total model parameters (millions)", 0),
            (ratios, "Training positions per scaling parameter", 1),
        )):
            upper, lower = axes[:, col]
            for index, (step, (color, marker, style)) in enumerate(zip(STEPS, SCORE_STYLES)):
                for seed_index in range(len(SEEDS)):
                    upper.scatter(x, scores[:, index, seed_index], color=color, marker=marker,
                                  s=16, alpha=0.55, linewidths=0)
                upper.plot(x, means[:, index], color=color, marker=marker, linestyle=style,
                           label=f"Tail {step} mean", linewidth=1.6)
            for index, (domain, (color, marker, style)) in enumerate(zip(DOMAINS, DOMAIN_STYLES)):
                lower.plot(x, bpb[:, index], color=color, marker=marker, linestyle=style,
                           label=domain, linewidth=1.6)
            lower.set_xlabel(label)
            lower.set_xticks(x, [f"{depth}\n{value:.{precision}f}" for depth, value in zip(DEPTHS, x)])
            for axis in (upper, lower):
                axis.grid(axis="y", linewidth=0.6, color="#dedede")
        axes[0, 0].set_ylabel("Official validation score (%)")
        axes[1, 0].set_ylabel("Held-out bits per byte")
        axes[0, 0].legend(frameon=False, loc="best")
        axes[1, 0].legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.62))
        if np.isnan(bpb).any() or np.isnan(scores).any():
            fig.suptitle("Model size at 2.83 × 10¹⁸ pretraining FLOPs · Results pending")
        fig.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.report, args.output)
