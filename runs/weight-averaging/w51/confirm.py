"""Extend the frozen W51 s123 split2 arm and compare the six-soup panel."""

from pathlib import Path
import sys

import numpy as np

from study import FLOPS, LABELS, evaluation, item_intervals, read, reference_scores, run_means, write

ARM = "w51-s123-split2"
SEED_PAIRS = ((5401, 5402), (5501, 5502), (5601, 5602))


def prepare(original, confirmation):
    plan = read(original / "plan.json")
    branches = [branch for branch in plan["branches"] if branch["arm"] == ARM]
    recipes = [recipe for recipe in plan["recipes"] if recipe["arm"] == ARM]
    template = {key: value for key, value in branches[0].items() if key != "seed"}
    assert len(branches) == 6 and len(recipes) == 3
    assert all({key: value for key, value in b.items() if key != "seed"} == template for b in branches)
    assert template["base"] == "s123" and template["horizon"] == 1149
    assert all(recipe["flops"] == FLOPS for recipe in recipes)
    new_seeds = {seed for pair in SEED_PAIRS for seed in pair}
    assert len(new_seeds) == 6 and new_seeds.isdisjoint(b["seed"] for b in plan["branches"])
    plan["branches"] = [{**template, "seed": seed} for pair in SEED_PAIRS for seed in pair]
    plan["recipes"] = [{**recipes[0], "tag": f"{ARM}-r{rep:02}", "seeds": pair}
                       for rep, pair in enumerate(SEED_PAIRS, 4)]
    write(confirmation / "plan.json", plan)


def collect(original, confirmation):
    plan = read(original / "plan.json")
    config = plan["design"]["eval_config"]
    index = []
    controls = reference_scores(config, index)
    scores, pending = [], []
    print("# W51b s123 split2 confirmation\n")
    print("| Soup | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |")
    print("|---|---:|---:|---:|---:|---:|")
    for root in (original, confirmation):
        for recipe in read(root / "plan.json")["recipes"]:
            if recipe["arm"] != ARM:
                continue
            tag = recipe["tag"]
            if not (root / "results" / f"{tag}.done").is_file():
                pending.append(tag)
                continue
            score = evaluation(root / "results" / tag, f"sft:{tag}:0", FLOPS, config, index)
            scores.append(score)
            print(f"| {tag} | " + " | ".join(f"{v:.2%}" for v in run_means([score])[0]) + " |")
    if pending:
        print("\nPending " + ", ".join(pending) + ".")
        return
    assert len(scores) == 6
    groups = (("Initial three", scores[:3]), ("Confirmation three", scores[3:]), ("All six", scores))
    baseline = run_means(controls).mean(axis=0)
    baseline_items = [np.mean(group, axis=0) for group in zip(*controls)]
    print("\n| Panel | Metric | Mean soup | W41b split2 | Δ (pp) | Paired item 95% CI (pp) | Soup SD (pp) |")
    print("|---|---|---:|---:|---:|---|---:|")
    for label, panel in groups:
        values = run_means(panel)
        means = values.mean(axis=0)
        differences = [np.mean(group, axis=0)[None, :] - ref for group, ref in zip(zip(*panel), baseline_items, strict=True)]
        intervals = 100 * item_intervals(differences)
        for i, metric in enumerate(LABELS):
            lo, hi = intervals[i]
            print(f"| {label} | {metric} | {means[i]:.2%} | {baseline[i]:.2%} | {100 * (means[i] - baseline[i]):+.2f} | "
                  f"[{lo:+.2f}, {hi:+.2f}] | {100 * values[:, i].std(ddof=1):.2f} |")


if __name__ == "__main__":
    action, source, target = sys.argv[1:]
    {"prepare": prepare, "collect": collect}[action](Path(source), Path(target))
