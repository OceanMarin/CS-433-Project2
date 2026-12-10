"""Freeze W41b recipes, verify ledgers, and publish scored uniform soups."""

from itertools import combinations
from pathlib import Path
from random import Random
import sys

from report import evaluation
from soup import (BASE, BASE_SHA, CAP, EXPECTED, POSITIONS, SCOUTING, SEEDS,
                  average, checked_meta, ckpt, fingerprint, metadata, read, sha,
                  stages, union_stage_records, write)

SCRATCH = Path("/scratch/bche")
W41 = SCRATCH / "cs433-weight-averaging-6a85a28-w41"
W42 = SCRATCH / "cs433-stack512-confirm-w42-bfcd01"
W38 = SCRATCH / "cs433-sft-redesign-e4c296a-w38"
RATE = 112_021_697_986_560
TAIL = 25
FULL_PARENT = 1416
FULL_HORIZON = 2220
BASE_FLOPS = {"w2": 2_830_116_177_932_451_840, "cut10": 2_546_925_325_422_428_160,
              "cut20": 2_263_734_472_912_404_480}
CURVE_SEED = 43341
CURVE_COUNTS = {2: 15, 3: 10, 4: 6, 5: 6}
SINGLE_FLOPS = EXPECTED["parent25"]


def from_manifest(path, manifest):
    hashes = {Path(name).name: digest for digest, name in [
        line.split(maxsplit=1) for line in manifest.read_text().splitlines()
    ]}
    return {"path": str(path), "sha256": hashes[path.name], "meta_sha256": hashes[metadata(path).name]}


def stage_total(records):
    return sum(int(stage["flops"]) for stage in records)


def status(total):
    return SCOUTING if total > CAP else "within strict cap"


def historical_plan(root):
    reference = read(W41 / "plan.json")
    design = reference["design"]
    assert design["flops_per_update"] == RATE
    archive = SCRATCH / "results/checkpoints/sft/stack512-confirm"
    sources = {"w34": {}, "w42": {}}
    index = []
    for seed in SEEDS:
        lineage = reference["seeds"][str(seed)]
        w42_dir = archive / f"stack512-s{seed}-t25"
        weight = w42_dir / "model_000025.pt"
        w42 = from_manifest(weight, w42_dir / "SHA256SUMS")
        for arm, info, (stem, model) in (
            ("w34", lineage["snapshots"]["25"], lineage["snapshot_eval"]),
            ("w42", w42, (str(W42 / "runs" / f"stack512-s{seed}" / "tail-25"), "sft:tail:25")),
        ):
            path = Path(info["path"])
            assert path.stat().st_size > 0 and sha(metadata(path)) == info["meta_sha256"]
            meta = read(metadata(path))
            base, parent, tail = stages(meta)
            assert base == design["base_ledger"]["stages"][0]
            assert parent["step"] == FULL_PARENT and tail["step"] == TAIL
            assert stage_total(stages(meta)) == SINGLE_FLOPS
            assert meta["model_config"] == design["model_config"]
            if arm == "w42":
                assert w42_dir.joinpath("model_000025.pt").stat().st_nlink >= 2
            evaluation(stem, model, SINGLE_FLOPS, design["eval_config"], index)
            sources[arm][str(seed)] = {**info, "official": [stem, model]}

    rng = Random(CURVE_SEED)
    groups = {}
    for size, count in CURVE_COUNTS.items():
        choices = list(combinations(SEEDS, size))
        selected = choices if len(choices) == count else sorted(rng.sample(choices, count))
        groups[size] = selected
    recipes = []
    for by_arm in sources.values():
        metas = [read(metadata(Path(info["path"]))) for info in by_arm.values()]
        assert len(union_stage_records(metas, False)) == 1 + 2 * len(SEEDS)
    for arm, by_arm in sources.items():
        for size, selections in {**groups, **({6: [SEEDS]} if arm == "w42" else {})}.items():
            for replicate, selection in enumerate(selections, 1):
                ingredients = [by_arm[str(seed)] for seed in selection]
                total = BASE_FLOPS["w2"] + size * (FULL_PARENT + TAIL) * RATE
                assert total > CAP
                recipes.append({"tag": f"scouting-{arm}-k{size}-r{replicate:02}", "arm": arm,
                                "seeds": selection, "ingredients": ingredients, "flops": total,
                                "status": status(total)})
    assert len(recipes) == 75
    write(root / "curve.json", {"design": design, "control": sources, "recipes": recipes, "base": reference["base"]})
    print(f"Verified both official six-seed archives and fixed {len(recipes)} curve points ({SCOUTING}).")


def budget_plan(root):
    design = read(root / "curve.json")["design"]
    bases = {}
    for base, step in (("w2", 4737), ("cut10", 4263), ("cut20", 3789)):
        run = W38 / "pretrain" / base
        path = (BASE if base == "w2" else
                run / "nanochat/base_checkpoints" / base / f"model_{step:06}.pt")
        info = fingerprint(path, {}) if base == "w2" else from_manifest(path, run / "output.sha256")
        meta = read(metadata(path)) if base == "w2" else checked_meta(info)
        assert stage_total(stages(meta)) == BASE_FLOPS[base]
        assert meta["model_config"] == design["model_config"] and meta["step"] == step
        assert stages(meta)[-1]["tokens"] == step * 524_288
        assert len(stages(meta)) == 1 and stages(meta)[0]["stage"] == "base_train"
        if base == "w2":
            assert info["sha256"] == BASE_SHA
        link = root / "nanochat/base_checkpoints" / base
        link.symlink_to(path.parent, target_is_directory=True)
        bases[base] = {**info, "step": step, "flops": BASE_FLOPS[base]}
    specs = (("split2", "w2", 2), ("split3", "w2", 3),
             ("cut10", "cut10", None), ("cut20", "cut20", None))
    branches, recipes = [], []
    for arm, base, split in specs:
        available = (CAP - bases[base]["flops"]) // RATE
        if split is None:
            count = available // (FULL_PARENT + TAIL)
            steps, horizon = FULL_PARENT, FULL_HORIZON
        else:
            count = split
            steps = (available - count * TAIL) // count
            horizon = round(FULL_HORIZON * steps / FULL_PARENT)
        total = bases[base]["flops"] + count * (steps + TAIL) * RATE
        assert count >= 2 and total <= CAP
        for replicate in range(1, 4):
            seeds = list(range(100 * replicate + 1, 100 * replicate + 1 + count))
            recipes.append({"tag": f"{arm}-r{replicate:02}", "arm": arm, "base": base,
                            "seeds": seeds, "flops": total, "status": status(total)})
            branches.extend({"arm": arm, "seed": seed, "base": base, "step": bases[base]["step"],
                             "updates": steps, "horizon": horizon} for seed in seeds)
        print(f"{arm}: {count} parents x {steps} updates (horizon {horizon}) and {count} tails, {total:,} FLOPs")
    assert len(branches) == 33 and len(recipes) == 12
    write(root / "budget.json", {"design": design, "bases": bases, "branches": branches, "recipes": recipes})


def branch_dir(root, arm, seed):
    return root / "branches" / f"{arm}-s{seed}"


def finish_branch(root, plan, branch):
    arm, seed, base, base_step, updates, horizon = branch.values()
    directory = branch_dir(root, arm, seed)
    base_meta = read(metadata(Path(plan["bases"][base]["path"])))
    inherited = stages(base_meta)
    paths = [ckpt(directory, "parent", updates), ckpt(directory, "tail", TAIL)]
    settings = (("parent", updates, horizon, (512, 12, 192), 0.8, f"base:{base}:{base_step}"),
                ("tail", TAIL, 150, (192, 32, 512), 0.4, f"sft:parent:{updates}"))
    receipts = []
    for path, (label, step, schedule, shape, lr, parent) in zip(paths, settings, strict=True):
        meta = read(metadata(path))
        assert meta["model_config"] == plan["design"]["model_config"]
        ledger = stages(meta)
        assert ledger[:-1] == inherited
        current = ledger[-1]
        assert current["stage"] == "sft" and current["model_tag"] == label and current["parent"] == parent
        assert current["data"]["sft"] == plan["design"]["data"][label]
        assert current["mixture"] == ("gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1" if label == "parent"
                                      else "gsm8k:16,mbpp:8,tinygsm:0.125")
        assert current["step"] == meta["step"] == step and current["tokens"] == step * POSITIONS
        assert current["flops"] == step * RATE
        assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == shape
        args = meta["user_config"]
        assert (args["num_iterations"], args["stop_after"], args["init_lr_frac"], args["load_optimizer"],
                args["warmdown_ratio"], args["warmup_ratio"]) == (schedule, step, lr, 0, 0.5, 0.0)
        if label == "tail":
            assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
        receipt = directory / label / "rank-0.json"
        env = read(receipt)
        assert env["gpu"] == "NVIDIA L40S" and env["world_size"] == 1
        assert env["deterministic"] and env["math_sdp"] and not env["deterministic_warn_only"]
        assert not any(env[key] for key in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
        assert any(f"SFT seed: {seed};" in line for line in (directory / f"{label}.log").read_text().splitlines())
        receipts.append({"strict_receipt": str(receipt), "strict_receipt_sha256": sha(receipt)})
        inherited = ledger
    parent, tail = [fingerprint(path, {}) for path in paths]
    write(directory / "ingredients.json", {"seed": seed, "parent": {**parent, **receipts[0]},
                                            "tail": {**tail, **receipts[1]}})
    print(f"{arm} seed {seed}: {stage_total(inherited):,} lineage FLOPs")


def blend(root, plan, mode, recipe):
    import torch

    if mode == "curve":
        infos = recipe["ingredients"]
        ancestry = plan["base"]
    else:
        inputs = [read(branch_dir(root, recipe["arm"], seed) / "ingredients.json") for seed in recipe["seeds"]]
        infos = [{**value["tail"], "parent": value["parent"]} for value in inputs]
        ancestry = plan["bases"][recipe["base"]]
    metas = [checked_meta(info) for info in infos]
    merged = union_stage_records(metas, False)
    assert len(merged) == 1 + 2 * len(infos) and merged[0]["stage"] == "base_train"
    assert all(stage["stage"] == "sft" for stage in merged[1:])
    total = stage_total(merged)
    assert total == recipe["flops"] and status(total) == recipe["status"]
    assert mode == "curve" or total <= CAP
    assert all(m["model_config"] == plan["design"]["model_config"] for m in metas)
    tag = recipe["tag"]
    target = ckpt(root, tag, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_weights = target.with_suffix(".pt.tmp")
    torch.save(average([info["path"] for info in infos]), temp_weights)
    temp_weights.replace(target)
    record = {"arm": recipe["arm"], "seeds": recipe["seeds"], "status": status(total),
              "sha256": sha(target), "train_flops_exact": total, "base": ancestry,
              "ingredients": [{**info, "seed": seed, "weight_numerator": 1, "weight_denominator": len(infos),
                               "compute_ledger": meta["compute_ledger"]}
                              for info, seed, meta in zip(infos, recipe["seeds"], metas, strict=True)]}
    write(metadata(target), {"step": 0, "model_config": plan["design"]["model_config"],
                             "compute_ledger": {"stages": merged, "train_flops": total}, "weight_average": record})
    print(f"{tag}: {total:,} FLOPs ({status(total)})", file=sys.stderr, flush=True)
    print(tag)


def publish(root, plan, recipe, archive):
    tag = recipe["tag"]
    evaluation(root / "results" / tag, f"sft:{tag}:0", recipe["flops"], plan["design"]["eval_config"], [])
    weight = ckpt(root, tag, 0)
    record = read(metadata(weight))["weight_average"]
    assert record["status"] == recipe["status"] and record["train_flops_exact"] == recipe["flops"]
    destination = archive / tag
    destination.mkdir(exist_ok=True)
    links = ((weight, record["sha256"]), (metadata(weight), sha(metadata(weight))))
    for source, _ in links:
        target = destination / source.name
        if not target.exists():
            target.hardlink_to(source)
        assert not target.is_symlink() and target.samefile(source)
    lineages = destination / "ingredients.json"
    write(lineages, record)
    sums = [f"{digest}  {path.name}" for path, digest in (*links, (lineages, sha(lineages)))]
    (destination / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (root / "results" / f"{tag}.done").touch()


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "curve":
        historical_plan(root)
    elif action == "budget":
        budget_plan(root)
    elif action in ("branch", "finish"):
        plan = read(root / "budget.json")
        branch = plan["branches"][int(args[0])]
        if action == "branch":
            print(*branch.values())
        else:
            finish_branch(root, plan, branch)
    else:
        mode, index, *extra = args
        plan = read(root / f"{mode}.json")
        recipe = plan["recipes"][int(index)]
        if action == "blend":
            blend(root, plan, mode, recipe)
        elif action == "publish":
            publish(root, plan, recipe, Path(extra[0]))
        else:
            raise ValueError(action)
