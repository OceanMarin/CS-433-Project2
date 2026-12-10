"""Render pre-registered validation contrasts from official per-item receipts."""

import json
from math import isclose, sqrt
from pathlib import Path
import sys

import numpy as np

from soup import EXPECTED, SCOUTING, SEEDS, ckpt, metadata, read, sha

SUBSETS = {
    "math/arithmetic": 200,
    "math/gsm8k_easy": 147,
    "code/python_math": 200,
    "code/mbpp_easy": 91,
}
LABELS = ("Overall", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")


def evaluation(stem, model, flops, config, index):
    stem = Path(stem)
    report = read(stem.with_suffix(".json"))
    assert (report["model"], report["suite"], report["config"]) == (model, "data/val", config)
    budget = report["budget"]
    assert budget["data_flops"] == budget["rl_flops"] == 0
    assert isclose(budget["total_flops"], flops, rel_tol=0, abs_tol=1024)
    rows = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text().splitlines()]
    assert report["summary"]["num_problems"] == len(rows) == sum(SUBSETS.values())
    keys = {(row["family"] + "/" + row["subset"], row["id"]) for row in rows}
    assert len(keys) == len(rows)
    for row in rows:
        assert isinstance(row["correct"], bool)
    item_scores = {(row["family"] + "/" + row["subset"], row["id"]): row["correct"] for row in rows}
    if not index:
        for subset, length in SUBSETS.items():
            index.append(sorted(key for key in keys if key[0] == subset))
            assert len(index[-1]) == length
    assert keys == {key for group in index for key in group}
    result = tuple(np.array([item_scores[key] for key in group], dtype=float) for group in index)
    means = [float(values.mean()) for values in result]
    for subset, accuracy in zip(SUBSETS, means, strict=True):
        assert isclose(report["summary"]["subsets"][subset]["accuracy"], accuracy)
    assert isclose(report["summary"]["final_score"], np.mean(means))
    return result


def get_scores(root, plan):
    index = []
    config = plan["design"]["eval_config"]
    scores = {}
    for seed in SEEDS:
        lineage = plan["seeds"][str(seed)]
        stem, model = lineage["snapshot_eval"]
        scores[f"snapshot-s{seed}"] = evaluation(stem, model, EXPECTED["parent25"], config, index)
    results = root / "results"
    for path in sorted(results.glob("*.json")):
        tag = path.stem
        recipe = tag.split("-s", 1)[0]
        step = 25 if recipe == "strict" else 0
        flops = EXPECTED["parent25"] if recipe == "strict" else EXPECTED[recipe]
        weight = ckpt(root, tag, step)
        if recipe != "strict":
            info = read(metadata(weight))["weight_average"]
            assert info["sha256"] == sha(weight) and info["train_flops_exact"] == flops
            if recipe == "cross":
                assert info["status"] == SCOUTING
        scores[tag] = evaluation(results / tag, f"sft:{tag}:{step}", flops, config, index)
    return scores


def item_intervals(delta):
    rng = np.random.default_rng(433)
    means = []
    for subset in delta:
        averaged = subset.mean(axis=0)
        ids = rng.integers(0, len(averaged), size=(20_000, len(averaged)))
        means.append(averaged[ids].mean(axis=1))
    return np.percentile(np.vstack([np.mean(means, axis=0), *means]), [2.5, 97.5], axis=1).T


def run_means(runs):
    subsets = np.array([[items.mean() for items in seed] for seed in runs])
    return np.column_stack([subsets.mean(axis=1), subsets])


def rendered_contrast(left, right, *, diagnostic=False):
    left_scores, right_scores = run_means(left), run_means(right)
    delta = left_scores - right_scores
    deltas_by_item = [np.array(a) - np.array(b) for a, b in zip(zip(*left), zip(*right), strict=True)]
    ci = item_intervals(deltas_by_item)
    n = len(delta)
    quantile = {3: 4.3026527297, 6: 2.5705818356}[n]
    for i, label in enumerate(LABELS):
        effect = delta[:, i].mean() * 100
        half = quantile * delta[:, i].std(ddof=1) / sqrt(n) * 100
        a = left_scores[:, i]
        b = right_scores[:, i]
        item = f"[{ci[i, 0] * 100:+.2f}, {ci[i, 1] * 100:+.2f}]"
        seed_ci = "—" if diagnostic else f"[{effect - half:+.2f}, {effect + half:+.2f}]"
        sd = "—" if diagnostic else f"{a.std(ddof=1) * 100:.2f}"
        print(f"| {label} | {a.mean():.2%} | {b.mean():.2%} | {effect:+.2f} | "
              f"{item} | {seed_ci} | {b.std(ddof=1) * 100:.2f} | {sd} |")


def table(left, right, *, diagnostic=False):
    print("| Metric | Soup | Tail 25 | Δ (pp) | Item 95% CI (pp) | Seed 95% CI (pp) | Tail 25 SD (pp) | Soup SD (pp) |")
    print("|---|---:|---:|---:|---|---|---:|---:|")
    rendered_contrast(left, right, diagnostic=diagnostic)
    print()


def main(root):
    plan = read(root / "plan.json")
    scores = get_scores(root, plan)
    print("# W41 official validation readout\n")
    print("Item intervals use 20,000 paired resamples within the four equally weighted subsets. "
          "Each draw uses the same item IDs across all lineages. Seed intervals use paired t intervals. "
          "SD denotes sample SD across parent lineages.\n")
    comparisons = {
        "parent25": "snapshot-s{}",
        "snapshots2": "snapshot-s{}",
        "snapshots4": "snapshot-s{}",
        "tails2": "strict-s{}-0",
        "tails3": "strict-s{}-0",
        "tails4": "strict-s{}-0",
    }
    for recipe, control in comparisons.items():
        print(f"## {recipe} · {EXPECTED[recipe]:,} FLOPs\n")
        for seeds in (SEEDS[:3], SEEDS):
            tags = [f"{recipe}-s{seed}" for seed in seeds]
            controls = [control.format(seed) for seed in seeds]
            missing = [tag for tag in [*tags, *controls] if tag not in scores]
            if missing:
                print("Pending " + ", ".join(missing) + ".\n")
                continue
            print(f"Seeds {', '.join(map(str, seeds))}\n")
            left = [scores[tag] for tag in tags]
            right = [scores[tag] for tag in controls]
            table(left, right)
            print("Per-seed overall deltas (pp) " +
                  ", ".join(f"{value * 100:+.2f}" for value in (run_means(left) - run_means(right))[:, 0]) + ".\n")
    print(f"## Cross-parent uniform soup · {SCOUTING} · {EXPECTED['cross']:,} FLOPs\n")
    if "cross" not in scores:
        print("Pending official evaluation.")
        return
    print("One soup compared item-wise with the mean of its six ingredients. "
          "A single soup has no across-seed SD or independent paired seed interval.\n")
    table([scores["cross"]] * len(SEEDS), [scores[f"snapshot-s{seed}"] for seed in SEEDS], diagnostic=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
