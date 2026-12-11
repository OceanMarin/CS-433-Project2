"""Confirm W41b W2 tail-25 with three disjoint split2 pairs."""

import os
from pathlib import Path
import sys

import numpy as np

from design import RATE, stage_total
from report import LABELS, item_intervals, run_means
from soup import BASE, BASE_SHA, CAP, fingerprint, metadata, read, stages, write
from study import BASE_FLOPS, REFERENCE, REFERENCE_FLOPS, panel_score, reference_scores, run, total

W52 = Path(os.environ["W52_REFERENCE"])
W52B = Path(os.environ["W52B_REFERENCE"])
W51 = Path(os.environ["W51_REFERENCE"])
SEEDS = ((64101, 64102), (64201, 64202), (64301, 64302))


def tail50_scores(config, index):
    recipes = (
        (W52, [r for r in read(W52 / "plan.json")["recipes"] if r["arm"] == "split2-t50"]),
        (W52B, [r for r in read(W52B / "plan.json")["recipes"] if r["arm"] == "w2-split2-t50"]),
    )
    answers = []
    for root, panel in recipes:
        assert len(panel) == 3
        for recipe in panel:
            assert recipe["flops"] == REFERENCE_FLOPS
            values = panel_score(root, recipe, config, index)
            assert values is not None, recipe["tag"]
            answers.append(values)
    return answers


def prepare(root):
    historic = read(REFERENCE / "budget.json")
    original = [b for b in historic["branches"] if b["arm"] == "split2"]
    assert len(original) == 6
    assert {(b["base"], b["updates"], b["horizon"], b["step"]) for b in original} == {("w2", 733, 1149, 4737)}
    design = historic["design"]
    assert design["flops_per_update"] == RATE
    assert total(1516) == REFERENCE_FLOPS <= CAP
    base = fingerprint(BASE, {})
    assert base["sha256"] == BASE_SHA
    assert (root / "nanochat/base_checkpoints/w2/model_004737.pt").resolve() == BASE.resolve()
    ledger = stages(read(metadata(BASE)))
    assert ledger == design["base_ledger"]["stages"] and stage_total(ledger) == BASE_FLOPS

    # The original recipe uses one seed per lineage for both parent and tail.
    taken = {branch["seed"] for branch in historic["branches"]}
    taken.update(branch["seed"] for branch in read(W51 / "plan.json")["branches"])
    for source in (W52, W52B):
        for recipe in read(source / "plan.json")["recipes"]:
            taken.update(recipe["parent_seeds"])
            taken.update(tail["seed"] for tail in recipe["tails"])
    recipes = []
    for replicate, seeds in enumerate(SEEDS, 4):
        assert not taken.intersection(seeds)
        taken.update(seeds)
        recipes.append(dict(arm="split2", tag=f"split2-r{replicate:02}", replicate=replicate,
                            steps=733, horizon=1149, parent_seeds=seeds, updates=1516,
                            flops=REFERENCE_FLOPS,
                            tails=[dict(parent=i, seed=seed, steps=25)
                                   for i, seed in enumerate(seeds, 1)]))
    index = []
    references = reference_scores(design["eval_config"], index)
    t50 = tail50_scores(design["eval_config"], index)
    print(f"Frozen references: original t25 {run_means(references)[:, 0].mean():.2%}, "
          f"six-soup t50 {run_means(t50)[:, 0].mean():.2%}")
    print(f"Three W2 split2 recipes: {SEEDS}, each at {REFERENCE_FLOPS:,} FLOPs.")
    write(root / "plan.json", dict(design=design, base=base, recipes=recipes))


def collect(root, plan):
    config = plan["design"]["eval_config"]
    index = []
    original = reference_scores(config, index)
    control = tail50_scores(config, index)
    fresh = []
    print("# W41b tail-25 confirmation\n")
    print("| Soup | " + " | ".join(LABELS) + " | Python Math check |")
    print("|---|---:|---:|---:|---:|---:|---|")
    rows = [(f"split2-r{i:02}", scores) for i, scores in enumerate(original, 1)]
    for recipe in plan["recipes"]:
        score = panel_score(root, recipe, config, index)
        rows.append((recipe["tag"], score))
        if score is not None:
            fresh.append(score)
    for tag, score in rows:
        if score is None:
            print(f"| {tag} | Pending | — | — | — | — | — |")
        else:
            values = run_means([score])[0]
            rendered = " | ".join(f"{v:.2%}" for v in values)
            print(f"| {tag} | {rendered} | {'FLAG' if values[3] < 0.55 else 'Pass'} |")
    print("\n| Panel | Soups | " + " | ".join(LABELS) + " | Overall SD (pp) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag, panel in (("Original tail-25", original), ("Fresh tail-25", fresh),
                       ("Combined tail-25", original + fresh), ("Six-soup tail-50", control)):
        if panel:
            scores = run_means(panel)
            means = " | ".join(f"{v:.2%}" for v in scores.mean(axis=0))
            sd = f"{100 * scores[:, 0].std(ddof=1):.2f}" if len(panel) >= 2 else "—"
            print(f"| {tag} | {len(panel)} | {means} | {sd} |")
    if len(fresh) == 3:
        print("\n| Panel | Reference | Metric | Δ (pp) | Paired item 95% CI (pp) |")
        print("|---|---|---|---:|---|")
        right = run_means(control).mean(axis=0)
        for tag, panel in (("Combined tail-25", original + fresh), ("Fresh tail-25", fresh)):
            deltas = run_means(panel).mean(axis=0) - right
            by_item = [np.mean(a, axis=0)[None, :] - np.mean(b, axis=0)
                       for a, b in zip(zip(*panel, strict=True), zip(*control, strict=True), strict=True)]
            intervals = item_intervals(by_item)
            for label, delta, (low, high) in zip(LABELS, 100 * deltas, 100 * intervals, strict=True):
                print(f"| {tag} | Six-soup tail-50 | {label} | {delta:+.2f} | [{low:+.2f}, {high:+.2f}] |")


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "prepare":
        prepare(root)
    else:
        plan = read(root / "plan.json")
        if action == "train":
            run(root, plan, plan["recipes"][int(args[0])])
        elif action == "collect":
            collect(root, plan)
        else:
            raise ValueError(action)
