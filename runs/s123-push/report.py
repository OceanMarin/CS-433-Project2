"""Verify, publish, and compare W50 on the frozen seed-123 base."""

import json
import os
from pathlib import Path
import sys

import numpy as np

from combo_reference import SUBSETS, evaluation
from scripts.evaluate import OFFICIAL_CONFIG
from w38_reference import BASE_MIX, CAP, POSITIONS, verify_base, verify_checkpoint
from w41_soup import average, ckpt, fingerprint, metadata, read, sha, stages, union_stage_records, write
from w44_reference import paired, runtime


W38 = Path(os.environ["W50_W38"])
W44 = Path(os.environ["W50_W44"])
ARCHIVE = Path(os.environ["W50_ARCHIVE"])
BASE_SHA = "42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d"
EARLY = (1, 2, 42)
LATE = (3, 4, 5)
SEEDS = EARLY + LATE
STEPS = (25, 50, 75, 100)
ARMS = {"control": "stack512-short", "low": "stack512-short+magicoder:5", "stacked": "stacked"}
SOUPS = {"tails2": 2, "tails3": 3}


def lineage_dir(root, arm, seed):
    if seed in LATE:
        return root / "runs" / f"{arm}-s123-s{seed}"
    if arm == "low":
        return W44 / "runs" / f"low-s123-s{seed}"
    return W38 / "runs" / f"s123-{ARMS[arm]}-s{seed}"


def soup_dir(root, seed):
    return root / "runs" / f"soups-s123-s{seed}"


def exact(meta, expected):
    records = stages(meta)
    total = sum(int(record["flops"]) for record in records)
    assert total == int(meta["compute_ledger"]["train_flops"]) == expected <= CAP
    assert len({record["uid"] for record in records}) == len(records)
    return total


def check_lineage(root, plan, arm, seed):
    directory = lineage_dir(root, arm, seed)
    spec = plan["arms"][f"s123/{arm}"]
    recipe = plan if arm != "low" else {
        **plan, "sft": {**plan["sft"], "magicoder": plan["magicoder"]["fingerprint"]},
    }
    for stage in ("parent", "tail"):
        assert runtime(directory, stage) == plan["runtime"], (directory, stage)
        assert f"SFT seed: {seed};" in (directory / f"{stage}.log").read_text()
    parent = verify_checkpoint(directory, "parent", 1416, plan["base_ledger"], "base:s123:4737",
                               False, recipe, spec)
    exact(parent, spec["ledger"]["0"])
    assert bool(parent["consumed_assistant_targets"].get("magicoder")) == (arm == "low")
    tails = {}
    for step in STEPS:
        meta = verify_checkpoint(directory, "tail", step, parent["compute_ledger"],
                                 "sft:parent:1416", True, recipe, spec)
        exact(meta, spec["ledger"][str(step)])
        assert ckpt(directory, "tail", step).stat().st_size > 0
        tails[step] = meta
    return parent, tails


def score(plan, stem, model, flops):
    report, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                plan["eval_config"], flops)
    assert (report["suite"], report["model"]) == ("data/val", model)
    assert report["budget"]["rl_flops"] == report["budget"]["data_flops"] == 0
    assert {key: sorted(rows) for key, rows in groups.items()} == plan["item_ids"]
    return report, groups


def preflight(root):
    import torch
    from nanochat.gpt import GPT, GPTConfig

    plan = read(W44 / "preflight.json")
    previous = read(W38 / "preflight.json")
    assert plan["eval_config"] == OFFICIAL_CONFIG
    assert {key: len(ids) for key, ids in plan["item_ids"].items()} == SUBSETS
    assert sum(SUBSETS.values()) == 638
    assert plan["arms"]["s123/low"]["mix"] == BASE_MIX + ",magicoder:5"
    assert plan["arms"]["s123/control"]["mix"] == plan["arms"]["s123/stacked"]["mix"] == BASE_MIX
    selection = read(root / "selection/512.json")
    assert len(selection.pop("magicoder")) == plan["magicoder"]["whole_rows"]
    assert selection == read(W38 / "selection/512.json")
    with torch.device("meta"):
        model = GPT(GPTConfig(**plan["model"]))
    assert model.estimate_flops() == plan["flops_per_position"]
    plan["base_ledger"] = verify_base(root, plan, "s123")
    assert plan["base_ledger"] == verify_base(W38, previous, "s123")
    base = root / "nanochat/base_checkpoints/s123/model_004737.pt"
    plan["base_input"] = fingerprint(base, {})
    assert plan["base_input"]["sha256"] == BASE_SHA
    base_total = exact({"compute_ledger": plan["base_ledger"]}, 4737 * 524288 * model.estimate_flops())
    cost = POSITIONS * model.estimate_flops()
    for arm in ARMS:
        spec = plan["arms"][f"s123/{arm}"]
        if arm != "low":
            w38_arm = ARMS[arm]
            assert all(spec[key] == previous["arms"][f"s123/{w38_arm}"][key]
                       for key in ("sequence", "micro", "batch", "parent", "horizon", "tail", "mix"))
        for step in (0, *STEPS):
            total = base_total + (1416 + step) * cost
            assert spec["ledger"].get(str(step), total) == total <= CAP
            spec["ledger"][str(step)] = total
    plan["soups"] = {tag: base_total + (1416 + 25 * count) * cost for tag, count in SOUPS.items()}
    assert all(total <= CAP for total in plan["soups"].values())
    plan["original_ingredients"] = {}
    for seed in EARLY:
        for arm in ARMS:
            directory = lineage_dir(root, arm, seed)
            assert (directory / "done").is_file()
            _, tails = check_lineage(root, plan, arm, seed)
            for step in (STEPS if arm == "low" else STEPS[1:]):
                score(plan, directory / f"tail-{step}", f"sft:tail:{step}",
                      int(tails[step]["compute_ledger"]["train_flops"]))
        directory = lineage_dir(root, "control", seed)
        plan["original_ingredients"][str(seed)] = [fingerprint(ckpt(directory, "parent", 1416), {}),
                                                   fingerprint(ckpt(directory, "tail", 25), {})]
    return plan


def publish(source, label):
    destination = ARCHIVE / label
    destination.mkdir(parents=True, exist_ok=True)
    hashes = []
    for original in (source, metadata(source)):
        target = destination / original.name
        if not target.exists():
            target.hardlink_to(original)
        assert not target.is_symlink() and target.samefile(original)
        hashes.append(f"{sha(target)}  {target.name}\n")
    receipt = destination / "SHA256SUMS"
    temp = receipt.with_suffix(".tmp")
    temp.write_text("".join(hashes), encoding="utf-8")
    temp.replace(receipt)


def original_source(root, plan, seed):
    directory = lineage_dir(root, "control", seed)
    assert (directory / "done").is_file()
    check_lineage(root, plan, "control", seed)
    if seed in EARLY:
        for entry in plan["original_ingredients"][str(seed)]:
            path = Path(entry["path"])
            assert sha(path) == entry["sha256"] and sha(metadata(path)) == entry["meta_sha256"]
    return directory


def build_soups(root, plan, seed):
    import torch

    source = lineage_dir(root, "control", seed)
    out = soup_dir(root, seed)
    parent, tails = check_lineage(root, plan, "control", seed)
    settings = {**plan["arms"]["s123/control"], "tail": 25}
    ingredients = [ckpt(source, "tail", 25)]
    metas = [tails[25]]
    order_seeds = [seed]
    for index in (1, 2):
        tag = f"extra{index}"
        order_seed = seed + 1000 * index
        assert runtime(out, tag) == plan["runtime"]
        assert f"SFT seed: {order_seed};" in (out / f"{tag}.log").read_text()
        meta = verify_checkpoint(out, tag, 25, parent["compute_ledger"], "sft:parent:1416",
                                 True, plan, settings)
        exact(meta, settings["ledger"]["25"])
        ingredients.append(ckpt(out, tag, 25))
        metas.append(meta)
        order_seeds.append(order_seed)

    for tag, count in SOUPS.items():
        ledger = union_stage_records(metas[:count], False)
        total = plan["soups"][tag]
        assert len(ledger) == 2 + count
        target = ckpt(out, tag, 0)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = {"step": 0, "model_config": plan["model"],
                "compute_ledger": {"stages": ledger, "train_flops": total}}
        exact(meta, total)
        temp = target.with_suffix(".pt.tmp")
        torch.save(average(ingredients[:count]), temp)
        temp.replace(target)
        meta["weight_average"] = {
            "recipe": tag, "sha256": sha(target), "train_flops_exact": total,
            "ancestry": [plan["base_input"], fingerprint(ckpt(source, "parent", 1416), {})],
            "ingredients": [
                {**fingerprint(path, {}), "order_seed": order_seed,
                 "weight_numerator": 1, "weight_denominator": count}
                for path, order_seed in zip(ingredients[:count], order_seeds[:count], strict=True)
            ],
        }
        write(metadata(target), meta)
        print(f"{tag} s{seed}: {total:,} FLOPs", flush=True)


def lineage_score(root, plan, arm, seed, step):
    directory = lineage_dir(root, arm, seed)
    spec = plan["arms"][f"s123/{arm}"]
    stem = directory / f"tail-{step}"
    model = f"sft:tail:{step}"
    if seed in EARLY and step == 25 and arm != "low":
        tag = "stacked-tail" if arm == "stacked" else "tail"
        stem = soup_dir(root, seed) / f"{tag}-25"
        model = f"sft:{tag}:25"
    return score(plan, stem, model, spec["ledger"][str(step)])


def soup_score(root, plan, tag, seed):
    out = soup_dir(root, seed)
    return score(plan, out / tag, f"sft:{tag}:0", plan["soups"][tag])


def collect(root, plan):
    panel = {}
    print("# W50 seed-123 SFT validation\n")
    print("Seeds 1, 2, 42 are historical for the SFT recipes. Seeds 3, 4, 5 are prospective. "
          "The primary endpoints are tail 75 for stack512-short and Magicoder:5 and tail 25 for soups.\n")
    pending = []
    for seed in SEEDS:
        for arm in ARMS:
            if not (lineage_dir(root, arm, seed) / "done").is_file():
                pending.append(f"{arm}/s{seed}")
                continue
            for step in STEPS:
                if seed in EARLY and step == 25 and arm != "low" and not (soup_dir(root, seed) / "done").is_file():
                    pending.append(f"{arm}/s{seed}/t25")
                    continue
                panel[arm, seed, step] = lineage_score(root, plan, arm, seed, step)
        if (soup_dir(root, seed) / "done").is_file():
            for tag in SOUPS:
                panel[tag, seed, 25] = soup_score(root, plan, tag, seed)
        else:
            pending.append(f"soups/s{seed}")
    print("Pending — " + (", ".join(pending) if pending else "none") + ".\n")

    def fmt(interval):
        return f"[{interval[0]:+.2f}, {interval[1]:+.2f}]"

    names = {**ARMS, **{tag: tag for tag in SOUPS}}
    for seeds in (SEEDS, EARLY, LATE):
        print(f"## Seeds {', '.join(map(str, seeds))}\n")
        print("| Arm | Tail | Overall | Seed 95% CI | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Per-seed overall | Δ vs stacked (pp) | Paired item CI | Paired seed CI |")
        print("|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|---|")
        means = {}
        for arm, name in names.items():
            for step in ((25,) if arm in SOUPS else STEPS):
                if not all((arm, seed, step) in panel for seed in seeds):
                    continue
                runs = [panel[arm, seed, step] for seed in seeds]
                values = np.asarray([[100 * np.mean(list(groups[key].values())) for key in SUBSETS]
                                     for _, groups in runs])
                per_seed = values.mean(axis=1)
                mean = per_seed.mean()
                means[arm, step] = mean
                radius = {3: 4.3026527297, 6: 2.5705818356}[len(seeds)] * per_seed.std(ddof=1) / np.sqrt(len(seeds))
                subsets = " | ".join(f"{value:.2f}%" for value in values.mean(axis=0))
                seed_values = ", ".join(f"{value:.2f}" for value in per_seed)
                comparison = "— | — | —"
                if arm != "stacked" and all(("stacked", seed, step) in panel for seed in seeds):
                    delta, item_ci, seed_ci = paired(runs, [panel["stacked", seed, step] for seed in seeds], SUBSETS)
                    comparison = f"{delta:+.2f} | {fmt(item_ci)} | {fmt(seed_ci)}"
                print(f"| {name} | {step} | {mean:.2f}% | {fmt((mean-radius, mean+radius))} | {subsets} | {seed_values} | {comparison} |")
        for arm in ARMS:
            if all((arm, step) in means for step in STEPS):
                peak = max(STEPS, key=lambda step: means[arm, step])
                print(f"\nValidation-selected {names[arm]} checkpoint mean: {means[arm, peak]:.2f}% at tail {peak}.")
        for arm, control, step in (("low", "control", 75), ("tails2", "control", 25), ("tails3", "control", 25)):
            if (arm, step) in means and (control, step) in means:
                delta, item_ci, seed_ci = paired([panel[arm, seed, step] for seed in seeds],
                                                 [panel[control, seed, step] for seed in seeds], SUBSETS)
                print(f"\n{names[arm]} vs {names[control]} at tail {step}: {delta:+.2f} pp "
                      f"(item 95% CI {fmt(item_ci)}, seed 95% CI {fmt(seed_ci)}).")
        print()
    print("## Exact checkpoint ledgers\n")
    for step, flops in plan["arms"]["s123/control"]["ledger"].items():
        print(f"- All fresh SFT recipes, tail {step}: {flops:,} FLOPs.")
    for tag, flops in plan["soups"].items():
        print(f"- {tag}: {flops:,} FLOPs.")
    print("\n## Published SHA-256 receipts\n")
    for receipt in sorted(ARCHIVE.glob("*/SHA256SUMS")):
        for line in receipt.read_text().splitlines():
            digest, name = line.split()
            print(f"- `{digest}` `{receipt.parent / name}`")
    print("\n## Kuma accounting\n\n```text")
    print((root / "jobs.psv").read_text().rstrip())
    print("```")


def main():
    action, root, *args = sys.argv[1:]
    root = Path(root)
    if action == "preflight":
        print(json.dumps(preflight(root), indent=2))
        return
    plan = read(root / "preflight.json")
    if action == "collect":
        collect(root, plan)
    elif action in ("verify", "publish"):
        arm, seed = args[0], int(args[1])
        check_lineage(root, plan, arm, seed)
        if action == "publish":
            for step in STEPS:
                lineage_score(root, plan, arm, seed, step)
                publish(ckpt(lineage_dir(root, arm, seed), "tail", step), f"{arm}-s123-s{seed}-t{step}")
    else:
        seed = int(args[0])
        if action == "soup-source":
            print(original_source(root, plan, seed))
        elif action == "build-soups":
            build_soups(root, plan, seed)
        elif action == "publish-soups":
            for tag in SOUPS:
                soup_score(root, plan, tag, seed)
                publish(ckpt(soup_dir(root, seed), tag, 0), f"{tag}-s123-s{seed}-t25")
            if seed in EARLY:
                for arm in ("control", "stacked"):
                    for step in STEPS:
                        lineage_score(root, plan, arm, seed, step)
                        publish(ckpt(lineage_dir(root, arm, seed), "tail", step), f"{arm}-s123-s{seed}-t{step}")
        else:
            raise ValueError(action)


if __name__ == "__main__":
    main()
