"""Report the fixed soup-size panel and item-paired budget contrasts."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

from design import SCOUTING, SINGLE_FLOPS, ckpt, metadata, read
from report import evaluation, item_intervals, LABELS, run_means


def scored(root, recipe, config, index):
    tag = recipe["tag"]
    if not (root / "results" / f"{tag}.done").is_file():
        return None
    record = read(metadata(ckpt(root, tag, 0)))["weight_average"]
    assert record["train_flops_exact"] == recipe["flops"] and record["status"] == recipe["status"]
    return evaluation(root / "results" / tag, f"sft:{tag}:0", recipe["flops"], config, index)


def percent_columns(values):
    return " | ".join(f"{val:.2%}" for val in values)


def curve_report(root, plan, controls, config, index):
    print(f"## Stage 1 soup-size curve for W34 and W42 · {SCOUTING}\n")
    print("Size 1 gives the budget-eligible historical baselines. Size 2 and larger share ingredients "
          "across groups, so their sample SD describes the fixed panel.\n")
    labels = " | ".join(LABELS)
    print(f"| Recipe | Size | Scored / fixed | Exact FLOPs | {labels} | Overall SD (pp) | Status |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for arm, runs in controls.items():
        scores = run_means(runs)
        print(f"| {arm} | 1 | {len(runs)}/{len(runs)} | {SINGLE_FLOPS:,} | "
              f"{percent_columns(scores.mean(axis=0))} | {100 * stdev(scores[:, 0]):.2f} | Within cap |")
    groups = defaultdict(list)
    for recipe in plan["recipes"]:
        groups[recipe["arm"], len(recipe["seeds"])].append(recipe)
    rows = []
    for (arm, size), recipes in groups.items():
        results = []
        for recipe in recipes:
            metrics = scored(root, recipe, config, index)
            if metrics is not None:
                results.append(metrics)
                rows.append((recipe, run_means([metrics])[0]))
        combined = "— | — | — | — | — | —"
        if len(results) == len(recipes):
            scores = run_means(results)
            sd = f"{100 * stdev(scores[:, 0]):.2f}" if len(results) > 1 else "—"
            combined = f"{percent_columns(scores.mean(axis=0))} | {sd}"
        print(f"| {arm} | {size} | {len(results)}/{len(recipes)} | {recipes[0]['flops']:,} | {combined} | {SCOUTING} |")
    if rows:
        print(f"\n| Scored soup | Seeds | {labels} | Status |")
        print("|---|---|---:|---:|---:|---:|---:|---|")
        for recipe, scores in rows:
            seeds = ", ".join(map(str, recipe["seeds"]))
            print(f"| {recipe['tag']} | {seeds} | {percent_columns(scores)} | {SCOUTING} |")


def budget_report(root, plan, controls, config, index):
    print("\n## Stage 2 budget-eligible tail-25 recipes\n")
    print("The test pairs official item IDs and compares the mean of three disjoint-seed soups against "
          "the W42 six-lineage mean. The 95% item interval uses 20,000 stratified resamples. "
          "Sample SD uses the three independently trained groups conditional on the frozen base.\n")
    print("| Arm | Metric | Mean soup | W42 single-lineage mean | Difference (pp) | Item 95% CI (pp) | Soup SD (pp) |")
    print("|---|---|---:|---:|---:|---|---:|")
    control_items = [np.mean(group, axis=0) for group in zip(*controls)]
    control_scores = run_means(controls).mean(axis=0)
    groups = defaultdict(list)
    for recipe in plan["recipes"]:
        groups[recipe["arm"]].append((recipe, scored(root, recipe, config, index)))
    for arm, entries in groups.items():
        results = [score for _, score in entries if score is not None]
        if len(results) != len(entries):
            print(f"| {arm} | Pending {len(results)}/{len(entries)} | — | — | — | — | — |")
            continue
        seed_scores = run_means(results)
        soup_means = seed_scores.mean(axis=0)
        differences = [np.mean(group, axis=0)[None, :] - control for group, control
                       in zip(zip(*results), control_items, strict=True)]
        intervals = item_intervals(differences)
        for i, label in enumerate(LABELS):
            lo, hi = [100 * value for value in intervals[i]]
            print(f"| {arm} | {label} | {soup_means[i]:.2%} | {control_scores[i]:.2%} | "
                  f"{100 * (soup_means[i] - control_scores[i]):+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                  f"{100 * stdev(seed_scores[:, i]):.2f} |")
    print(f"\n| Replicate | Seeds | Exact FLOPs | {' | '.join(LABELS)} |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for entries in groups.values():
        for recipe, scores in entries:
            rendered = percent_columns(run_means([scores])[0]) if scores is not None else "— | — | — | — | —"
            print(f"| {recipe['tag']} | {', '.join(map(str, recipe['seeds']))} | {recipe['flops']:,} | {rendered} |")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    curve = read(root / "curve.json")
    config = curve["design"]["eval_config"]
    index = []
    controls = {arm: [evaluation(*info["official"], SINGLE_FLOPS, config, index) for info in seeds.values()]
                for arm, seeds in curve["control"].items()}
    print("# W41b official validation\n")
    curve_report(root, curve, controls, config, index)
    if (root / "budget.json").is_file():
        budget_report(root, read(root / "budget.json"), controls["w42"], config, index)
