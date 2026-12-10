"""W51 split2 recipe registration and paired official validation."""

from pathlib import Path
from statistics import stdev
import sys

import numpy as np

from design import RATE, W41, W38, branch_dir, blend, publish, stage_total, status
from report import LABELS, evaluation, item_intervals, run_means
from soup import BASE_SHA, CAP, POSITIONS, ckpt, fingerprint, metadata, read, sha, stages, write

REFERENCE = W41.with_name(W41.name + "b")
UPDATES = 733
TAIL = 25
FLOPS = 2_999_941_072_080_076_800
INGREDIENT_FLOPS = 2_915_028_625_006_264_320
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"


def reference_scores(config, index):
    return [evaluation(REFERENCE / "results" / f"split2-r{rep:02}", f"sft:split2-r{rep:02}:0",
                       FLOPS, config, index) for rep in range(1, 4)]


def prepare(root):
    design = read(W41 / "plan.json")["design"]
    original = read(REFERENCE / "budget.json")
    original_branches = [b for b in original["branches"] if b["arm"] == "split2"]
    assert {(b["updates"], b["horizon"], b["base"]) for b in original_branches} == {(733, 1149, "w2")}
    reference = reference_scores(design["eval_config"], [])
    print(f"Reproduced W41b split2 mean: {run_means(reference)[:, 0].mean():.2%}")
    assert design["flops_per_update"] == RATE
    data_root = root / "nanochat/data/sft"
    for sources in design["data"].values():
        for name, digest in sources.items():
            assert read(data_root / name / "manifest.json")["fingerprint"] == digest
    magicoder = read(data_root / "magicoder/manifest.json")["fingerprint"]
    bases = {}
    for base in ("w2", "s123"):
        path = (W38 / "nanochat/base_checkpoints" / base / "model_004737.pt").resolve()
        info = fingerprint(path, {})
        meta = read(metadata(path))
        assert meta["model_config"] == design["model_config"] and meta["step"] == 4737
        records = stages(meta)
        assert len(records) == 1 and records[0]["stage"] == "base_train"
        assert stage_total(records) + (UPDATES + TAIL) * RATE == INGREDIENT_FLOPS
        assert stage_total(records) + 2 * (UPDATES + TAIL) * RATE == FLOPS <= CAP
        if base == "w2":
            assert info["sha256"] == BASE_SHA and records == design["base_ledger"]["stages"]
        bases[base] = info
    assert stages(read(metadata(Path(bases["w2"]["path"])))) != stages(read(metadata(Path(bases["s123"]["path"]))))

    specs = [
        ("w51-s123-split2", "s123", 1149, (512, 12, 192), PARENT_MIX),
        ("w51-s123-short", "s123", 733, (512, 12, 192), PARENT_MIX),
        ("w51-w2-short", "w2", 733, (512, 12, 192), PARENT_MIX),
        ("w51-s123-magicoder", "s123", 733, (512, 12, 192), PARENT_MIX + ",magicoder:5"),
    ]
    branches, recipes = [], []
    for arm, base, horizon, shape, mix in specs:
        for replicate, seeds in enumerate(((5101, 5102), (5201, 5202), (5301, 5302)), 1):
            assert not {branch["seed"] for branch in original_branches}.intersection(seeds)
            recipes.append(dict(tag=f"{arm}-r{replicate:02}", arm=arm, base=base,
                                seeds=seeds, flops=FLOPS, status=status(FLOPS)))
            for seed in seeds:
                branches.append(dict(arm=arm, seed=seed, base=base, horizon=horizon, shape=shape, mix=mix))
        print(f"{arm} · parent horizon {horizon} · {FLOPS:,} FLOPs per soup")
    write(root / "plan.json", dict(design=design, bases=bases, branches=branches, recipes=recipes, magicoder=magicoder))


def finish(root, plan, branch):
    arm, seed, base = (branch[key] for key in ("arm", "seed", "base"))
    directory = branch_dir(root, arm, seed)
    base_info = plan["bases"][base]
    inherited = stages(read(metadata(Path(base_info["path"]))))
    paths = (ckpt(directory, "parent", UPDATES), ckpt(directory, "tail", TAIL))
    parent_data = dict(plan["design"]["data"]["parent"])
    if "magicoder" in branch["mix"]:
        parent_data["magicoder"] = plan["magicoder"]
    settings = (
        ("parent", UPDATES, branch["horizon"], branch["shape"], 0.8, f"base:{base}:4737", branch["mix"], parent_data),
        ("tail", TAIL, 150, [192, 32, 512], 0.4, f"sft:parent:{UPDATES}", TAIL_MIX, plan["design"]["data"]["tail"]),
    )
    receipts = {}
    for path, (label, step, horizon, shape, lr, source, mix, fingerprints) in zip(paths, settings, strict=True):
        meta = read(metadata(path))
        ledger = stages(meta)
        current = ledger[-1]
        assert ledger[:-1] == inherited and meta["model_config"] == plan["design"]["model_config"]
        assert (current["stage"], current["model_tag"], current["parent"], current["mixture"]) == ("sft", label, source, mix)
        assert current["step"] == meta["step"] == step and current["data"]["sft"] == fingerprints
        assert current["tokens"] == step * POSITIONS and current["flops"] == step * RATE
        assert [meta[k] for k in ("max_seq_len", "device_batch_size", "batch_size")] == shape
        args = meta["user_config"]
        assert (args["stop_after"], args["num_iterations"], args["init_lr_frac"], args["load_optimizer"],
                args["warmup_ratio"], args["warmdown_ratio"]) == (step, horizon, lr, 0, 0.0, 0.5)
        if label == "tail":
            assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
        receipt = directory / label / "rank-0.json"
        env = read(receipt)
        assert env["gpu"] == "NVIDIA L40S" and env["world_size"] == 1
        assert env["deterministic"] and env["math_sdp"] and not env["deterministic_warn_only"]
        assert not any(env[key] for key in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
        assert f"SFT seed: {seed};" in (directory / f"{label}.log").read_text()
        receipts[label] = {**fingerprint(path, {}), "strict_receipt": str(receipt),
                           "strict_receipt_sha256": sha(receipt)}
        inherited = ledger
    assert stage_total(inherited) == INGREDIENT_FLOPS
    evaluation(directory / "tail-25", "sft:tail:25", INGREDIENT_FLOPS, plan["design"]["eval_config"], [])
    write(directory / "ingredients.json", {"seed": seed, **receipts})
    print(f"{arm} seed {seed}: {INGREDIENT_FLOPS:,} FLOPs")


def collect(root, plan):
    index = []
    config = plan["design"]["eval_config"]
    controls = reference_scores(config, index)
    control_means = run_means(controls).mean(axis=0)
    control_items = [np.mean(group, axis=0) for group in zip(*controls)]
    soups, ingredients, results = {}, {}, []
    for recipe in plan["recipes"]:
        arm, tag = recipe["arm"], recipe["tag"]
        soups.setdefault(arm, [])
        ingredients.setdefault(arm, [])
        row = [tag, "/".join(map(str, recipe["seeds"]))]
        for seed in recipe["seeds"]:
            directory = branch_dir(root, arm, seed)
            if (directory / "ingredients.json").exists():
                values = evaluation(directory / "tail-25", "sft:tail:25", INGREDIENT_FLOPS, config, index)
                ingredients[arm].append(values)
                row.append(f"{run_means([values])[0, 0]:.2%}")
            else:
                row.append("Pending")
        if (root / "results" / f"{tag}.done").exists():
            vals = evaluation(root / "results" / tag, f"sft:{tag}:0", FLOPS, config, index)
            soups[arm].append(vals)
            row.extend(f"{value:.2%}" for value in run_means([vals])[0])
        else:
            row.extend(["Pending"] * len(LABELS))
        results.append(row)
    print("# W51 official tail-25 validation\n")
    print(f"W41b split2 reference mean {control_means[0]:.2%}. "
          f"Reference soup SD {100 * stdev(run_means(controls)[:, 0]):.2f} pp.\n")
    print("| Arm | Metric | Mean soup | W41b mean | Difference (pp) | Paired item 95% CI (pp) | Soup SD (pp) | Ingredient mean |")
    print("|---|---|---:|---:|---:|---|---:|---:|")
    for arm, panel in soups.items():
        if len(panel) != 3:
            print(f"| {arm} | Pending {len(panel)}/3 | — | — | — | — | — | — |")
            continue
        scores = run_means(panel)
        means = scores.mean(axis=0)
        ingredient_means = run_means(ingredients[arm]).mean(axis=0)
        deltas = [np.mean(group, axis=0)[None, :] - control for group, control in zip(zip(*panel), control_items, strict=True)]
        intervals = item_intervals(deltas)
        for i, label in enumerate(LABELS):
            lo, hi = 100 * intervals[i]
            print(f"| {arm} | {label} | {means[i]:.2%} | {control_means[i]:.2%} | "
                  f"{100 * (means[i] - control_means[i]):+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                  f"{100 * stdev(scores[:, i]):.2f} | {ingredient_means[i]:.2%} |")
    print("\n| Soup | Seeds | Ingredient 1 overall | Ingredient 2 overall | " + " | ".join(LABELS) + " |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in results:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "prepare":
        prepare(root)
    else:
        plan = read(root / "plan.json")
        if action == "collect":
            collect(root, plan)
        elif action in ("branch", "finish"):
            branch = plan["branches"][int(args[0])]
            if action == "branch":
                print(branch["arm"], branch["seed"], branch["base"], branch["horizon"], *branch["shape"], branch["mix"])
            else:
                finish(root, plan, branch)
        else:
            recipe = plan["recipes"][int(args[0])]
            if action == "blend":
                blend(root, plan, "budget", recipe)
            elif action == "publish":
                publish(root, plan, recipe, Path(args[1]))
            else:
                raise ValueError(action)
