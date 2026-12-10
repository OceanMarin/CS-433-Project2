"""Verify same-parent ingredients, publish W50b soups, and collect paired panels."""

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from combo_reference import SUBSETS
from w38_reference import verify_checkpoint
from w41_soup import BASE_SHA as W2_SHA
from w41_soup import average, ckpt, fingerprint, metadata, read, sha, stages, union_stage_records, write
from w42_reference import lineage as w42_lineage
from w44_reference import paired, runtime
from w50_reference import (ARCHIVE, BASE_SHA, EARLY, LATE, SEEDS, STEPS, check_lineage, exact, lineage_dir,
                           lineage_score, publish, score, soup_dir, soup_score)


W50 = Path(os.environ["W50B_W50"])
W42 = Path(os.environ["W50B_W42"])
W41 = Path(os.environ["W50B_W41"])
PM = "code/python_math"
FLOPS = {
    1: 2_991_539_444_731_084_800,
    2: 2_994_339_987_180_748_800,
    3: 2_997_140_529_630_412_800,
    4: 2_999_941_072_080_076_800,
}


def out_dir(root, base, seed):
    return root / "runs" / f"{base}-s{seed}"


def read_plans():
    return {"s123": read(W50 / "preflight.json"), "w2": read(W42 / "preflight.json")}


def settings(plans, base):
    current = plans[base]
    arm = "control" if base == "s123" else "stack512"
    return current["arms"][f"{base}/{arm}"]


def source(plans, base, seed):
    if base == "s123":
        directory = lineage_dir(W50, "control", seed)
        assert (directory / "done").is_file()
        parent, tails = check_lineage(W50, plans[base], "control", seed)
    else:
        directory, tails = w42_lineage(W42, plans[base], "w2", "stack512", seed)
        assert (W42 / "runs" / f"stack512-s{seed}" / "done").is_file()
        parent = read(metadata(ckpt(directory, "parent", 1416)))
    exact(tails[25], FLOPS[1])
    return directory, parent, tails[25]


def verify_archived(source, receipt_dir):
    paths = (source, metadata(source))
    rows = (receipt_dir / "SHA256SUMS").read_text().splitlines()
    assert len(rows) == 2
    for row, path in zip(rows, paths, strict=True):
        digest, name = row.split()
        assert name == path.name
        assert (receipt_dir / name).samefile(path) and sha(path) == digest


def preflight():
    plans = read_plans()
    assert PM in SUBSETS
    assert plans["s123"]["item_ids"] == plans["w2"]["item_ids"]
    assert plans["s123"]["eval_config"] == plans["w2"]["eval_config"]
    assert plans["s123"]["runtime"] == plans["w2"]["runtime"]
    result = {"sources": {}, "w41_matching_extra_tails": 0, "ledgers": FLOPS, "base": {}}
    for base, source_root, expected_sha in (("s123", W50, BASE_SHA), ("w2", W42, W2_SHA)):
        cp = source_root / "nanochat/base_checkpoints" / base / "model_004737.pt"
        base_info = fingerprint(cp, {})
        assert base_info["sha256"] == expected_sha
        result["base"][base] = base_info
        result["sources"][base] = {}
        for seed in SEEDS:
            directory, parent, original_tail = source(plans, base, seed)
            assert stages(parent)[0] == stages(read(metadata(cp)))[0]
            parent_info = fingerprint(ckpt(directory, "parent", 1416), {})
            tail_info = fingerprint(ckpt(directory, "tail", 25), {})
            if base == "w2":
                control_dir = W42 / "runs" / f"stack512-s{seed}"
                score(plans[base], control_dir / "tail-25", "sft:tail:25", FLOPS[1])
                verify_archived(ckpt(directory, "tail", 25),
                                ARCHIVE.parent / "stack512-confirm" / f"stack512-s{seed}-t25")
                # W41's same-parent ingredients reuse W34 parents. Compare checkpoint ancestry.
                for offset in (1, 2, 3):
                    prior = ckpt(W41, f"strict-s{seed}-{offset}", 25)
                    assert prior.is_file()
                    result["w41_matching_extra_tails"] += stages(read(metadata(prior)))[:-1] == stages(parent)
            if base == "s123" and seed in EARLY:
                check_w50_extras(plans[base], seed, parent)
            assert stages(original_tail)[:-1] == stages(parent)
            result["sources"][base][str(seed)] = {"directory": str(directory),
                                                  "parent": parent_info, "original_tail": tail_info}
    assert result["w41_matching_extra_tails"] == 0, "Reconcile new matching W41 tails before retraining"
    return result


def check_w50_extras(plan, seed, parent):
    directory = soup_dir(W50, seed)
    assert (directory / "done").is_file(), directory
    spec = {**settings({"s123": plan}, "s123"), "tail": 25}
    checkpoints = [check_extra(plan, spec, directory, parent, seed, offset) for offset in (1, 2)]
    combined = read(metadata(ckpt(directory, "tails3", 0)))["weight_average"]
    for checkpoint, receipt in zip(checkpoints, combined["ingredients"][1:], strict=True):
        path, _ = checkpoint
        assert receipt["path"] == str(path)
        assert receipt["sha256"] == sha(path) and receipt["meta_sha256"] == sha(metadata(path))
    return checkpoints


def check_extra(plan, spec, directory, parent, seed, offset):
    tag = f"extra{offset}"
    assert runtime(directory, tag) == plan["runtime"]
    assert f"SFT seed: {1000 * offset + seed};" in (directory / f"{tag}.log").read_text()
    meta = verify_checkpoint(directory, tag, 25, parent["compute_ledger"],
                             "sft:parent:1416", True, plan, spec)
    exact(meta, FLOPS[1])
    return ckpt(directory, tag, 25), meta


def source_verified(plan, plans, base, seed):
    directory, parent, tail = source(plans, base, seed)
    saved = plan["sources"][base][str(seed)]
    for key in ("parent", "original_tail"):
        info = saved[key]
        path = Path(info["path"])
        assert sha(path) == info["sha256"] and sha(metadata(path)) == info["meta_sha256"]
    if base == "s123":
        assert (soup_dir(W50, seed) / "done").is_file()
    return directory, parent, tail


def build(root, plan, plans, base, seed):
    import torch

    spec = {**settings(plans, base), "tail": 25}
    current = plans[base]
    directory, parent, tail = source(plans, base, seed)
    out = out_dir(root, base, seed)
    original = (ckpt(directory, "tail", 25), tail)
    extras = (check_w50_extras(current, seed, parent) if base == "s123" else
              [check_extra(current, spec, out, parent, seed, offset) for offset in (1, 2)])
    ingredients = [original, *extras, check_extra(current, spec, out, parent, seed, 3)]
    order = [seed + offset * 1000 for offset in range(4)]
    ingredient_infos = [fingerprint(path, {}) for path, _ in ingredients]
    for count in ((4,) if base == "s123" else (2, 3, 4)):
        tag = f"tails{count}"
        recipe = ingredients[:count]
        ledger = union_stage_records([meta for _, meta in recipe], False)
        assert len(ledger) == 2 + count and ledger[:2] == stages(parent)
        total = FLOPS[count]
        meta = {"step": 0, "model_config": current["model"],
                "compute_ledger": {"stages": ledger, "train_flops": total}}
        exact(meta, total)
        target = ckpt(out, tag, 0)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".pt.tmp")
        torch.save(average([path for path, _ in recipe]), temp)
        temp.replace(target)
        meta["weight_average"] = {
            "recipe": tag, "sha256": sha(target), "train_flops_exact": total,
            "ancestry": [plan["base"][base], plan["sources"][base][str(seed)]["parent"]],
            "ingredients": [
                {**info, "order_seed": order_seed, "weight_numerator": 1, "weight_denominator": count}
                for info, order_seed in zip(ingredient_infos[:count], order[:count], strict=True)
            ],
        }
        write(metadata(target), meta)
        print(f"{base} s{seed} {tag}: {total:,} FLOPs")


def result(root, plans, base, seed, count):
    current = plans[base]
    if base == "s123" and count == 1:
        return lineage_score(W50, current, "control", seed, 25)
    if base == "s123" and count in (2, 3):
        return soup_score(W50, current, f"tails{count}", seed)
    if base == "w2" and count == 1:
        return score(current, W42 / "runs" / f"stack512-s{seed}" / "tail-25", "sft:tail:25", FLOPS[1])
    out = out_dir(root, base, seed)
    tag = f"tails{count}"
    meta = read(metadata(ckpt(out, tag, 0)))
    exact(meta, FLOPS[count])
    return score(current, out / tag, f"sft:{tag}:0", FLOPS[count])


def complete(root, base, seed, count):
    if base == "s123" and (count in (2, 3) or (count == 1 and seed in EARLY)):
        return (soup_dir(W50, seed) / "done").is_file()
    return count == 1 or (out_dir(root, base, seed) / "done").is_file()


def fmt(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def subset(runs, names=SUBSETS):
    return np.asarray([[100 * np.mean(list(groups[key].values())) for key in names] for _, groups in runs])


def mean_ci(values):
    mean = values.mean()
    margin = {3: 4.3026527297, 6: 2.5705818356}[len(values)] * values.std(ddof=1) / np.sqrt(len(values))
    return mean, fmt((mean - margin, mean + margin))


def collapse(treatment, control):
    diffs = (subset(treatment, (PM,)) - subset(control, (PM,))).ravel()
    delta, item, seed = paired(treatment, control, (PM,))
    values = ", ".join(f"{value:+.2f}" for value in diffs)
    return f"{delta:+.2f} | {fmt(item)} | {fmt(seed)} | {sum(diffs <= -5 + 1e-9)}/{len(diffs)} | {values}"


def collect(root, plans):
    print("# W50b same-parent soups on s123 and W2\n")
    print("All soup ingredients are 25-update tails. W2 uses W42 stack512 with a 2,220-update parent LR "
          "horizon, while s123 uses W50 stack512-short with a 1,416-update horizon. "
          "The cross-base contrast describes both frozen base-and-parent recipes.\n")
    panel = {}
    pending = []
    for base in ("s123", "w2"):
        for count in range(1, 5):
            for seed in SEEDS:
                if complete(root, base, seed, count):
                    panel[base, count, seed] = result(root, plans, base, seed, count)
                else:
                    pending.append(f"{base}/k{count}/s{seed}")
    print("Pending — " + (", ".join(pending) if pending else "none") + ".")
    for seeds in (SEEDS, EARLY, LATE):
        print(f"\n## Seeds {', '.join(map(str, seeds))}\n")
        print("| Base | Tails | FLOPs | Mean | Seed 95% CI | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ vs single (pp) | Item 95% CI | Paired seed 95% CI |")
        print("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|")
        results = {}
        for base in ("s123", "w2"):
            for count in range(1, 5):
                if not all((base, count, seed) in panel for seed in seeds):
                    continue
                runs = [panel[base, count, seed] for seed in seeds]
                results[base, count] = runs
                values = subset(runs)
                mean, ci = mean_ci(values.mean(axis=1))
                averages = " | ".join(f"{value:.2f}%" for value in values.mean(axis=0))
                delta_text = "— | — | —"
                if count > 1 and (base, 1) in results:
                    delta, item, seed_ci = paired(runs, results[base, 1], SUBSETS)
                    delta_text = f"{delta:+.2f} | {fmt(item)} | {fmt(seed_ci)}"
                print(f"| {base} | {count} | {FLOPS[count]:,} | {mean:.2f}% | {ci} | {averages} | {delta_text} |")
        print("\n| Base | Contrast | Overall Δ (pp) | Paired item 95% CI | Paired seed 95% CI |")
        print("|---|---|---:|---|---|")
        for base in ("s123", "w2"):
            for count in (3, 4):
                if (base, count) in results and (base, count - 1) in results:
                    delta, item, seed_ci = paired(results[base, count], results[base, count-1], SUBSETS)
                    print(f"| {base} | {count} vs {count-1} tails | {delta:+.2f} | {fmt(item)} | {fmt(seed_ci)} |")
        print("\n| Base | Python Math contrast at tail 25 | Δ (pp) | Paired item 95% CI | Paired seed 95% CI | Seeds down ≥5 pp | Paired seed deltas (pp) |")
        print("|---|---|---:|---|---|---:|---|")
        for base in ("s123", "w2"):
            for count in (2, 3, 4):
                if (base, count) in results and (base, 1) in results:
                    print(f"| {base} | {count} tails vs single | {collapse(results[base, count], results[base, 1])} |")
        if all((base, 1) in results and (base, 4) in results for base in ("s123", "w2")):
            # Difference in the single-to-soup effect by seed and item, conditional on both fitted recipes.
            transformed = []
            for count in (4, 1):
                transformed.append([(None, {key: {
                    item: a[1][key][item] - b[1][key][item] for item in a[1][key]
                } for key in SUBSETS}) for a, b in zip(results["s123", count], results["w2", count], strict=True)])
            delta, item, seed_ci = paired(*transformed, SUBSETS)
            print(f"\nW50b tails4 gain, s123 recipe minus W2 recipe: {delta:+.2f} pp "
                  f"(item 95% CI {fmt(item)}, seed 95% CI {fmt(seed_ci)}).")
    print("\n## W50 Python Math by SFT recipe and endpoint\n")
    print("| Arm | Contrast vs tail 25 | Δ (pp) | Paired item 95% CI | Paired seed 95% CI | Seeds down ≥5 pp | Paired seed deltas (pp) |")
    print("|---|---|---:|---|---|---:|---|")
    for arm in ("control", "low", "stacked"):
        if not all((lineage_dir(W50, arm, seed) / "done").is_file()
                   and (arm == "low" or seed in LATE or (soup_dir(W50, seed) / "done").is_file())
                   for seed in SEEDS):
            continue
        start = [lineage_score(W50, plans["s123"], arm, seed, 25) for seed in SEEDS]
        for step in STEPS[1:]:
            end = [lineage_score(W50, plans["s123"], arm, seed, step) for seed in SEEDS]
            print(f"| {arm} | {step} vs 25 | {collapse(end, start)} |")
    print("\n## Published W50b checkpoint receipts\n")
    for receipt in sorted(ARCHIVE.glob("*/SHA256SUMS")):
        for line in receipt.read_text().splitlines():
            digest, name = line.split()
            print(f"- `{digest}` `{receipt.parent / name}`")


def watch(ids):
    fresh, late, early4, late4, w2 = ids
    groups = {
        "W50 Magicoder": [f"{fresh}_{slot}" for slot in range(3, 6)],
        "W50 stacked": [f"{fresh}_{slot}" for slot in range(6, 9)],
        "W50 late soups": [f"{late}_{slot}" for slot in range(3)],
        "W50b s123 early": [f"{early4}_{slot}" for slot in range(3, 6)],
        "W50b s123 late": [f"{late4}_{slot}" for slot in range(3)],
        "W50b W2": [f"{w2}_{slot}" for slot in range(6)],
    }
    watched = {task for tasks in groups.values() for task in tasks}
    old = {}
    announced = set()
    while True:
        try:
            output = subprocess.check_output(
                ["sacct", "--array", "-X", "-n", "-P", "-j", ",".join(ids),
                 "-o", "JobID,State,ExitCode,Elapsed"], text=True, timeout=30,
            )
            states = {fields[0]: fields[1:] for line in output.splitlines()
                      if (fields := line.split("|"))[0] in watched}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            print(time.strftime("%FT%T%z"), "accounting query failed; retrying")
            time.sleep(30)
            continue
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        for task, (state, code, elapsed) in sorted(states.items()):
            if old.get(task) != state:
                print(stamp, task, state, code, elapsed)
                old[task] = state
            if state not in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "REQUEUED", "RESIZING") and (
                state != "COMPLETED" or code != "0:0"
            ):
                raise SystemExit(f"FAILURE {task}: {state} {code}")
        for group, tasks in groups.items():
            if group not in announced and all(old.get(task) == "COMPLETED" for task in tasks):
                print(stamp, "FINISHED", group, flush=True)
                announced.add(group)
        if len(announced) == len(groups):
            return
        time.sleep(45)


def main():
    action, root, *args = sys.argv[1:]
    root = Path(root)
    if action == "watch":
        watch(args)
        return
    if action == "preflight":
        import json
        print(json.dumps(preflight(), indent=2))
        return
    plans = read_plans()
    if action == "collect":
        collect(root, plans)
        return
    plan = read(root / "plan.json")
    base, seed = args[0], int(args[1])
    if action == "source":
        print(source_verified(plan, plans, base, seed)[0])
    elif action == "build":
        build(root, plan, plans, base, seed)
    elif action == "publish":
        for count in ((4,) if base == "s123" else (2, 3, 4)):
            result(root, plans, base, seed, count)
            publish(ckpt(out_dir(root, base, seed), f"tails{count}", 0), f"{base}-tails{count}-s{seed}-t25")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
