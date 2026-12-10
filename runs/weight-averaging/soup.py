"""Freeze W34 inputs, validate training ledgers, and build uniform soups."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from math import isclose

SCRATCH = Path("/scratch/bche")
EARLY = SCRATCH / "cs433-sft-parent-d14b-w28b"
LATE = SCRATCH / "cs433-reliability-gate-stacked-157b9025"
EXTENSION = SCRATCH / "cs433-reliability-gate-tail-6c51aebd"
START = SCRATCH / "cs433-rl-in-budget-w25b-stacked-b3686a9d"
BASE = (SCRATCH / "cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat"
        / "base_checkpoints/d14/model_004737.pt")
BASE_SHA = "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e"
SEEDS = (1, 2, 42, 3, 4, 5)
STEPS = (25, 50, 75, 100)
CAP = 3 * 10**18
SCOUTING = "SCOUTING ONLY, not submittable"
POSITIONS = 192 * 512
EARLY_SEEDS = SEEDS[:3]
EXPECTED = {
    "parent25": 2_991_539_444_731_084_800,
    "snapshots2": 2_994_339_987_180_748_800,
    "snapshots4": 2_999_941_072_080_076_800,
    "tails2": 2_994_339_987_180_748_800,
    "tails3": 2_997_140_529_630_412_800,
    "tails4": 2_999_941_072_080_076_800,
    "cross": 3_798_655_778_724_249_600,
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ckpt(root, tag, step):
    return root / "nanochat/chatsft_checkpoints" / tag / f"model_{step:06}.pt"


def metadata(path):
    return path.with_name(path.name.replace("model_", "meta_")).with_suffix(".json")


def fingerprint(path, catalog):
    info = dict(path=str(path), sha256=sha(path), meta_sha256=sha(metadata(path)))
    row = catalog.get(path.resolve())
    if row:
        assert info["sha256"] == row["weights_sha256"] == sha(row["kuma_sft_weights"])
        info["catalog"] = row["kuma_sft_weights"]
    return info


def stages(meta):
    return meta["compute_ledger"]["stages"]


def check_checkpoint(path, step, inherited, design, *, tag, source, stop):
    meta = read(metadata(path))
    args = meta["user_config"]
    parent = step == 1416
    kind = "parent" if parent else "tail"
    stage = stages(meta)[-1]
    shape = (256, 24, 384) if parent else (192, 32, 512)
    assert meta["model_config"] == design["model_config"] and meta["step"] == step
    assert stages(meta)[:-1] == inherited and stage["stage"] == "sft" and stage["step"] == step
    assert (stage["model_tag"], stage["parent"]) == (tag, source)
    assert stage["data"]["sft"] == design["data"][kind]
    assert stage["mixture"] == ("gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1" if parent
                                else "gsm8k:16,mbpp:8,tinygsm:0.125")
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == shape
    assert stage["tokens"] == POSITIONS * step
    assert stage["flops"] == design["flops_per_update"] * step
    assert (args["num_iterations"], args["load_optimizer"], args["stop_after"],
            args["init_lr_frac"], args["warmdown_ratio"], args["warmup_ratio"]) == (
                1416 if parent else 150, 0, stop, 0.8 if parent else 0.4, 0.5, 0.0)
    if not parent:
        assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    assert isclose(meta["compute_ledger"]["train_flops"], sum(int(s["flops"]) for s in stages(meta)),
                   rel_tol=0, abs_tol=1024)
    return meta


def preflight(root, csv_path):
    import torch
    from nanochat.gpt import GPT, GPTConfig
    from scripts.evaluate import OFFICIAL_CONFIG

    design = read(LATE / "preflight.json")
    assert design["eval_config"] == OFFICIAL_CONFIG
    with torch.device("meta"):
        model = GPT(GPTConfig(**design["model_config"]))
    assert model.estimate_flops() * POSITIONS == design["flops_per_update"]
    with open(csv_path, newline="", encoding="utf-8-sig") as stream:
        catalog = {Path(row["run_directory_weights"]): row for row in csv.DictReader(stream)}
    base_info = fingerprint(BASE, catalog)
    assert base_info["sha256"] == BASE_SHA
    base_stages = stages(read(metadata(BASE)))
    assert base_stages == design["base_ledger"]["stages"]
    assert base_stages[0]["flops"] == model.estimate_flops() * base_stages[0]["tokens"]
    parents, tails = set(), set()
    plan = {"base": base_info, "design": design, "seeds": {}}
    for seed in SEEDS:
        tag = f"stacked-s{seed}"
        parent_tag = f"stacked-parent-s{seed}"
        early = seed in EARLY_SEEDS
        original = EARLY if early else LATE
        parent = ckpt(original, parent_tag, 1416)
        pmeta = check_checkpoint(parent, 1416, base_stages, design, tag=parent_tag,
                                 source="base:d14:4737", stop=1416)
        source = f"sft:{parent_tag}:1416"
        path = ckpt(original, tag, 25)
        tmeta = check_checkpoint(path, 25, stages(pmeta), design, tag=tag, source=source,
                                 stop=100 if early else 25)
        lineage = {"parent": fingerprint(parent, catalog), "original25": fingerprint(path, catalog)}
        if early:
            alias = ckpt(START, f"stacked-tail-s{seed}", 25)
            assert alias.resolve() == path
            lineage["original_eval"] = [str(START / "results" / f"{tag}-start"), f"sft:stacked-tail-s{seed}:25"]
        else:
            lineage["original_eval"] = [str(LATE / "sft-only/results" / f"{tag}-tail25"), f"sft:{tag}:25"]
            assert ckpt(EXTENSION, parent_tag, 1416).resolve() == parent
        snapshot_root = EARLY if early else EXTENSION
        lineage["snapshot_eval"] = (lineage["original_eval"] if early else
                                    [str(EXTENSION / "results" / f"{tag}-25"), f"sft:{tag}:25"])
        lineage["snapshots"] = {}
        for step in STEPS:
            snapshot = ckpt(snapshot_root, tag, step)
            check_checkpoint(snapshot, step, stages(pmeta), design, tag=tag, source=source, stop=100)
            lineage["snapshots"][str(step)] = (lineage["original25"] if path == snapshot else
                                               fingerprint(snapshot, catalog))
        parents.add(stages(pmeta)[-1]["uid"])
        tails.add(stages(tmeta)[-1]["uid"])
        plan["seeds"][str(seed)] = lineage
        print(f"Verified seed {seed} parent, original tail 25, and all four same-run snapshots.")
    assert len(parents) == len(tails) == len(SEEDS)
    write(root / "plan.json", plan)


def checked_meta(info):
    path = Path(info["path"])
    assert sha(path) == info["sha256"] and sha(metadata(path)) == info["meta_sha256"]
    return read(metadata(path))


def strict_inputs(root, design, seed, count, parent):
    selected = []
    for offset in range(count):
        tag = f"strict-s{seed}-{offset}"
        path = ckpt(root, tag, 25)
        check_checkpoint(path, 25, stages(parent), design, tag=tag, source=f"sft:parent-s{seed}:1416", stop=25)
        receipt = root / "results" / f"{tag}.environment/rank-0.json"
        env = read(receipt)
        assert env["deterministic"] and env["math_sdp"] and not env["deterministic_warn_only"]
        assert not any(env[key] for key in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
        info = fingerprint(path, {})
        info["environment_receipt"] = str(receipt)
        info["environment_sha256"] = sha(receipt)
        info["order_seed"] = int(seed) + offset * 1000
        selected.append(info)
    return selected


def union_stage_records(metas, snapshots):
    # The trainer generates a fresh stage UID at every save, including prefixes of one run.
    if snapshots:
        last = metas[-1]
        for earlier in metas[:-1]:
            a, b = stages(earlier)[-1], stages(last)[-1]
            assert stages(earlier)[:-1] == stages(last)[:-1]
            assert earlier["user_config"] == last["user_config"] and a["step"] < b["step"]
        return stages(last)
    unique = {}
    for meta in metas:
        for stage in stages(meta):
            assert unique.setdefault(stage["uid"], stage) == stage
    return list(unique.values())


def average(paths):
    import torch

    states = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in paths]
    result = {}
    for state in states[1:]:
        assert state.keys() == states[0].keys()
    for key, first in states[0].items():
        tensors = [state[key] for state in states[1:]]
        assert all(t.shape == first.shape and t.dtype == first.dtype for t in tensors), key
        if first.is_floating_point():
            accumulator = first.to(torch.float64, copy=True)
            for tensor in tensors:
                accumulator.add_(tensor)
            result[key] = accumulator.div_(len(states)).to(first.dtype)
        else:
            assert all(torch.equal(first, tensor) for tensor in tensors), key
            result[key] = first.clone()
    return result


def verify_plan(plan):
    cross = []
    for seed in SEEDS:
        lineage = plan["seeds"][str(seed)]
        parent = read(metadata(Path(lineage["parent"]["path"])))
        snapshots = [read(metadata(Path(lineage["snapshots"][str(step)]["path"]))) for step in STEPS]
        designs = (("parent25", [parent, snapshots[0]], False),
                   ("snapshots2", snapshots[:2], True), ("snapshots4", snapshots, True))
        for recipe, ingredients, same_run in designs:
            assert sum(int(s["flops"]) for s in union_stage_records(ingredients, same_run)) == EXPECTED[recipe]
        tail25_flops = plan["design"]["flops_per_update"] * 25
        parent_flops = sum(int(s["flops"]) for s in stages(parent))
        for count in (2, 3, 4):
            assert parent_flops + count * tail25_flops == EXPECTED[f"tails{count}"]
        cross.append(snapshots[0])
    assert sum(int(s["flops"]) for s in union_stage_records(cross, False)) == EXPECTED["cross"]
    print(f"Verified each planned ledger, including the six-parent recipe ({SCOUTING}).")


def build(root, plan, tag):
    import torch

    recipe, _, seed = tag.partition("-s")
    target = ckpt(root, tag, 0)
    target_meta = metadata(target)
    if recipe == "cross":
        selected = [plan["seeds"][str(s)]["snapshots"]["25"] for s in SEEDS]
        parents = [plan["seeds"][str(s)]["parent"] for s in SEEDS]
    else:
        lineage = plan["seeds"][seed]
        parents = [lineage["parent"]]
        if recipe == "parent25":
            selected = [lineage["parent"], lineage["snapshots"]["25"]]
        elif recipe.startswith("snapshots"):
            count = int(recipe[-1])
            selected = [lineage["snapshots"][str(step)] for step in STEPS[:count]]
        elif recipe.startswith("tails"):
            count = int(recipe[-1])
            selected = strict_inputs(root, plan["design"], seed, count, checked_meta(parents[0]))
        else:
            raise ValueError(f"Unknown recipe: {recipe}")

    if target_meta.exists():
        previous = read(target_meta)["weight_average"]
        assert previous["sha256"] == sha(target) and previous["recipe"] == recipe
        for entry, source in zip(previous["ingredients"], selected, strict=True):
            assert (entry["path"], entry["sha256"]) == (source["path"], source["sha256"])
        print(f"Reusing hash-verified preflight artifact: {tag} ({previous['status']})")
        return

    metas = [checked_meta(info) for info in selected]
    ledger_stages = union_stage_records(metas, recipe.startswith("snapshots"))
    total = sum(int(stage["flops"]) for stage in ledger_stages)
    assert total == EXPECTED[recipe], (recipe, total, EXPECTED[recipe])
    status = SCOUTING if total > CAP else "within strict cap"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_weights = target.with_suffix(".pt.tmp")
    torch.save(average([info["path"] for info in selected]), temp_weights)
    temp_weights.replace(target)
    write(target_meta, {
        "step": 0,
        "model_config": plan["design"]["model_config"],
        "compute_ledger": {"stages": ledger_stages, "train_flops": total},
        "weight_average": {
            "recipe": recipe, "status": status, "sha256": sha(target), "train_flops_exact": total,
            "ingredients": [
                {**info, "weight_numerator": 1, "weight_denominator": len(selected),
                 "compute_ledger": meta["compute_ledger"]}
                for info, meta in zip(selected, metas, strict=True)
            ],
            "ancestry": [plan["base"], *parents],
        },
    })
    print(f"{tag}: {total:,} FLOPs ({status})", flush=True)


if __name__ == "__main__":
    root, action, *arguments = sys.argv[1:]
    root = Path(root)
    if action == "plan":
        preflight(root, arguments[0])
    else:
        plan = read(root / "plan.json")
        if action == "parent":
            info = plan["seeds"][arguments[0]]["parent"]
            checked_meta(info)
            print(Path(info["path"]).parent)
        elif action == "build":
            build(root, plan, arguments[0])
        elif action == "verify":
            verify_plan(plan)
        else:
            raise ValueError(action)
