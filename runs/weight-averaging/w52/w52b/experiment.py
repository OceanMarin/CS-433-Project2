"""Freeze W52b recipes and compare their official item receipts."""

from fractions import Fraction
import os
from pathlib import Path
import sys

import numpy as np

from design import FULL_HORIZON, FULL_PARENT, RATE, W38, stage_total
from report import LABELS, item_intervals, run_means
from soup import BASE_SHA, CAP, fingerprint, metadata, read, stages, write
from study import BASE_FLOPS, REFERENCE, REFERENCE_FLOPS, panel_score, reference_scores, run, seed_interval, total

S123_SHA = "42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d"
ARMS = (
    ("s123-split2-t50", "s123", 708, 50, (1, 2, 3)),
    ("w2-split2-t75", "w2", 683, 75, (1, 2, 3)),
    ("s123-split2-t75", "s123", 683, 75, (1, 2, 3)),
    ("w2-split2-t50", "w2", 708, 50, (4, 5, 6)),
)


def prepare(root, reference_root):
    w52 = read(reference_root / "plan.json")
    w51 = read(Path(os.environ["W51_REFERENCE"]) / "plan.json")
    design = w52["design"]
    assert design["flops_per_update"] == RATE
    assert total(1516) == REFERENCE_FLOPS <= CAP
    bases = {}
    for tag, digest in (("w2", BASE_SHA), ("s123", S123_SHA)):
        path = (W38 / "nanochat/base_checkpoints" / tag / "model_004737.pt").resolve()
        assert (root / "nanochat/base_checkpoints" / tag / path.name).resolve() == path
        info = fingerprint(path, {})
        meta = read(metadata(path))
        ledger = stages(meta)
        assert info["sha256"] == digest
        assert meta["model_config"] == design["model_config"] and meta["step"] == 4737
        assert len(ledger) == 1 and ledger[0]["stage"] == "base_train"
        assert stage_total(ledger) == BASE_FLOPS
        bases[tag] = dict(info, ledger=meta["compute_ledger"])
    assert stages(read(metadata(Path(bases["w2"]["path"])))) == design["base_ledger"]["stages"]
    assert bases["w2"]["ledger"]["stages"] != bases["s123"]["ledger"]["stages"]

    taken = {b["seed"] for b in read(REFERENCE / "budget.json")["branches"]}
    taken.update(b["seed"] for b in w51["branches"])
    for recipe in w52["recipes"]:
        taken.update(recipe["parent_seeds"])
        taken.update(tail["seed"] for tail in recipe["tails"])
    recipes = []
    for i, (arm, base, steps, tail_steps, replicates) in enumerate(ARMS):
        horizon = round(Fraction(FULL_HORIZON * steps, FULL_PARENT))
        updates = 2 * (steps + tail_steps)
        assert updates == 1516
        for replicate in replicates:
            block = 62000 + 100 * replicate + 10 * i
            seeds = [block + j for j in (1, 2, 3, 4)]
            assert not set(seeds) & taken
            taken.update(seeds)
            tag = f"{arm}-r{replicate:02}"
            recipes.append(dict(arm=arm, tag=tag, replicate=replicate, base=base, steps=steps, horizon=horizon,
                                parent_seeds=seeds[:2], updates=updates, flops=total(updates),
                                tails=[dict(parent=j, seed=seed, steps=tail_steps)
                                       for j, seed in enumerate(seeds[2:], 1)]))
            print(f"{len(recipes) - 1} {tag} · {base} · parent {steps}/{horizon} · tail {tail_steps} "
                  f"· seeds {seeds} · {total(updates):,} FLOPs")
    assert len(recipes) == 12
    write(root / "plan.json", dict(design=design, bases=bases, recipes=recipes))


def launch(root, plan, reference_root, slot):
    recipe = plan["recipes"][slot]
    if recipe["replicate"] >= 4:
        assert read(reference_root / "gate.json")["split2-t50"]["passed"]
        assert (reference_root / "third.job-id").read_text().strip().isdigit()
    tag = recipe["base"]
    base = plan["bases"][tag]
    design = dict(plan["design"], base_ledger=base["ledger"])
    run(root, dict(plan, base=base, base_tag=tag, design=design), recipe)


def report_contrast(arm, comparison, candidate, control):
    left, right = run_means(candidate), run_means(control)
    deltas = left.mean(axis=0) - right.mean(axis=0)
    by_item = [np.mean(a, axis=0)[None, :] - np.mean(b, axis=0)
               for a, b in zip(zip(*candidate, strict=True), zip(*control, strict=True), strict=True)]
    intervals = item_intervals(by_item)
    low, high = 100 * seed_interval(left[:, 0], right[:, 0])
    for i, label in enumerate(LABELS):
        item_low, item_high = 100 * intervals[i]
        seed_ci = f"[{low:+.2f}, {high:+.2f}]" if i == 0 else "—"
        print(f"| {arm} | {comparison} | {label} | {100 * deltas[i]:+.2f} | "
              f"[{item_low:+.2f}, {item_high:+.2f}] | {seed_ci} |")


def collect(root, plan, reference_root):
    config = plan["design"]["eval_config"]
    index = []
    archived = reference_scores(config, index)
    original = read(reference_root / "plan.json")
    cohorts = {arm: [] for arm, *_ in ARMS}
    w52_scores = []
    rows = []
    for location, recipe in [
        *((reference_root, r) for r in original["recipes"] if r["arm"] == "split2-t50"),
        *((root, r) for r in plan["recipes"]),
    ]:
        values = panel_score(location, recipe, config, index)
        if values is None:
            rows.append([recipe["tag"], *(["Pending"] * 5), "—"])
            continue
        if location == reference_root:
            w52_scores.append(values)
            arm = "w2-split2-t50"
        else:
            arm = recipe["arm"]
        cohorts[arm].append(values)
        means = run_means([values])[0]
        rows.append([recipe["tag"], *(f"{value:.2%}" for value in means),
                     "FLAG" if means[3] < 0.55 else "Pass"])

    print("# W52b official split2 evaluation\n")
    print("Intervals use 20,000 paired item bootstrap draws within the four equally weighted subsets. "
          "Independent seed intervals enumerate all bootstrap resamples within each panel. "
          "The six-soup W2 tail-50 panel includes the gated W52 screen.\n")
    print("| Checkpoint | " + " | ".join(LABELS) + " | Python Math check |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print("\n| Arm | Receipts | " + " | ".join(LABELS) + " | Overall SD (pp) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm, values in [("W41b split2", archived), ("W52 W2 tail-50 original", w52_scores), *cohorts.items()]:
        expected = 6 if arm == "w2-split2-t50" else 3
        n = len(values)
        if n == 0:
            print(f"| {arm} | 0/{expected} | Pending | Pending | Pending | Pending | Pending | — |")
            continue
        scores = run_means(values)
        means = " | ".join(f"{x:.2%}" for x in scores.mean(axis=0))
        sd = f"{100 * scores[:, 0].std(ddof=1):.2f}" if n >= 2 else "—"
        print(f"| {arm} | {n}/{expected} | {means} | {sd} |")

    print("\n| Arm | Reference | Metric | Δ (pp) | Paired item 95% CI (pp) | Seed 95% CI (pp) |")
    print("|---|---|---|---:|---|---|")
    w2_six = cohorts["w2-split2-t50"]
    for arm, values in cohorts.items():
        if len(values) == (6 if arm == "w2-split2-t50" else 3):
            report_contrast(arm, "W41b split2", values, archived)
        if arm != "w2-split2-t50" and len(values) == 3 and len(w2_six) == 6:
            report_contrast(arm, "W2 split2-t50 (six)", values, w2_six)
    if len(w2_six) == 6:
        assert len(w52_scores) == 3
        report_contrast("W52b W2 tail-50 extension", "W52 W2 tail-50 original", w2_six[3:], w52_scores)


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    reference_root = Path(os.environ["W52_REFERENCE"])
    if action == "prepare":
        prepare(root, reference_root)
    else:
        plan = read(root / "plan.json")
        if action == "run":
            launch(root, plan, reference_root, int(args[0]))
        elif action == "collect":
            collect(root, plan, reference_root)
        else:
            raise ValueError(action)
