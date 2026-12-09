"""Validate W32 ancestry, geometry and actual FLOP ledgers."""

import json
import sys
from pathlib import Path

CAP = 3_000_000_000_000_000_000
DOSE = 5_000_000
SEEDS = (1, 2, 42)
GEOMETRY = {
    "original": (2220, 192, 32, 512),
    "sl256": (2220, 256, 24, 384),
    "stacked": (1416, 256, 24, 384),
}
SCOUT = "SCOUTING ONLY, not submittable"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def base_tags(root):
    if (root / "runner/base-weights.sha256").is_file():
        return {"control": "control", "math60": "math60"}
    return {"w2": "d14", "a": "a"}


def lineage(root, base, recipe, seed, plan, tail_step=25):
    nano = root / base / "nanochat"
    tag = base_tags(root)[base]
    base_meta = read(nano / "base_checkpoints" / tag / "meta_004737.json")
    parent, tail = (f"double-s{seed}", f"t-s{seed}") if recipe == "original" else (
        f"{recipe}-parent-s{seed}", f"{recipe}-tail-s{seed}"
    )
    path = nano / "chatsft_checkpoints" / tail / f"meta_{tail_step:06d}.json"
    meta = read(path)
    assert path.with_name(f"model_{tail_step:06d}.pt").stat().st_size > 0
    pre, parent_stage, tail_stage = meta["compute_ledger"]["stages"]
    assert [pre] == base_meta["compute_ledger"]["stages"]
    assert meta["model_config"] == base_meta["model_config"] == plan["model_config"]
    assert (pre["stage"], pre["step"], pre["model_tag"]) == ("base_train", 4737, tag)
    for stage, stage_tag, ancestor, step, mix, data, config in (
        (parent_stage, parent, f"base:{tag}:4737", 1416, plan["parent_mixture"],
         plan["parent_data"], GEOMETRY[recipe]),
        (tail_stage, tail, f"sft:{parent}:1416", tail_step, plan["tail_mixture"],
         plan["tail_data"], (150, 192, 32, 512)),
    ):
        assert (stage["stage"], stage["model_tag"], stage["parent"]) == ("sft", stage_tag, ancestor)
        assert stage["step"] == step and stage["mixture"] == mix and stage["data"] == {"sft": data}
        assert stage["tokens"] == step * config[1] * config[3]
        if recipe == "original" and stage_tag == parent and base in ("w2", "a"):
            continue  # The archived W25 parent is represented by the inherited stage.
        checkpoint = meta if stage_tag == tail else read(
            nano / "chatsft_checkpoints" / parent / "meta_001416.json"
        )
        args = checkpoint["user_config"]
        if stage_tag == parent:
            assert checkpoint["compute_ledger"]["stages"] == [pre, parent_stage]
        assert (args["num_iterations"], checkpoint["max_seq_len"],
                checkpoint["device_batch_size"], checkpoint["batch_size"]) == config
        assert args["load_optimizer"] == 0
        assert args["init_lr_frac"] == (0.4 if stage_tag == tail else 0.8)
    for stage in (pre, parent_stage, tail_stage):
        assert stage["flops"] == float(plan["per_position"] * stage["tokens"])
    exact = plan["per_position"] * sum(stage["tokens"] for stage in (pre, parent_stage, tail_stage))
    assert meta["step"] == tail_step and meta["compute_ledger"]["train_flops"] == float(exact)
    assert exact <= CAP
    return tail, meta


def preflight(root):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.rl import SOURCES
    from tasks import registry

    first, tag = next(iter(base_tags(root).items()))
    meta = read(root / first / "nanochat/base_checkpoints" / tag / "meta_004737.json")
    config = meta["model_config"]
    with torch.device("meta"):
        per_position = int(GPT(GPTConfig(**config)).estimate_flops())
    parent_mix = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
    tail_mix = "gsm8k:16,mbpp:8,tinygsm:0.125"
    plan = dict(
        model_config=config, per_position=per_position, parent_mixture=parent_mix, tail_mixture=tail_mix,
        parent_data=fingerprints(registry.mixture_sources(parent_mix), "sft"),
        tail_data=fingerprints(registry.mixture_sources(tail_mix), "sft"),
        rl_data=fingerprints(SOURCES["code"], "rl"),
    )
    before = per_position * (4737 * 524288 + (1416 + 25) * 98304)
    nominal = before + 135 * DOSE * per_position // 100
    assert nominal <= CAP
    assert per_position * (4737 * 524288 + (1416 + 75) * 98304) <= CAP
    for base in base_tags(root):
        for seed in SEEDS:
            _, start = lineage(root, base, "original", seed, plan)
            assert start["compute_ledger"]["train_flops"] == float(before)
    print(json.dumps(dict(plan, start_flops=before, nominal_final_flops=nominal), indent=2))


def finish(root, base, recipe, seed, plan):
    tail, start = lineage(root, base, recipe, seed, plan)
    before = start["compute_ledger"]
    directory = root / base / "nanochat/chatrl_checkpoints" / tail
    checkpoints = {}
    for path in sorted(directory.glob("meta_*.json")):
        step = int(path.stem.split("_")[1])
        meta = read(path)
        assert meta["model_config"] == start["model_config"]
        ledger = meta["compute_ledger"]
        assert ledger["stages"][:-1] == before["stages"]
        stage = ledger["stages"][-1]
        assert (stage["stage"], stage["step"], stage["parent"]) == ("rl", step, f"sft:{tail}:25")
        assert stage["model_tag"] == tail and stage["data"] == {"rl": plan["rl_data"]}
        assert stage["math_tokens"] == 0 and stage["flops"] >= stage["rollout_flops"] > 0
        assert path.with_name(f"model_{step:06d}.pt").stat().st_size > 0
        assert ledger["train_flops"] == before["train_flops"] + stage["flops"]
        status = "within cap" if ledger["train_flops"] <= CAP else SCOUT
        checkpoints[step] = dict(flops=ledger["train_flops"], tokens=stage["code_tokens"], status=status)
    terminal = max(checkpoints)
    assert checkpoints[terminal]["tokens"] >= DOSE
    print(json.dumps({"terminal_step": terminal, "checkpoints": checkpoints}, indent=2))


def main():
    command, *args = sys.argv[1:]
    if command == "geometry":
        print(*GEOMETRY[args[0]])
        return
    if command == "endpoints":
        result = read(Path(args[0]))
        terminal = result["terminal_step"]
        for label, step in (("rl25", 25), ("rl50", 50), ("rlfinal", terminal)):
            if result["checkpoints"].get(str(step), {}).get("status") == "within cap":
                print(label, step)
        return
    root = Path(args[0])
    if command == "preflight":
        preflight(root)
        return
    base, recipe, seed = args[1:]
    plan = read(root / "preflight.json")
    if command == "start":
        lineage(root, base, recipe, int(seed), plan)
        if recipe != "original" and base not in ("control", "math60"):
            lineage(root, base, recipe, int(seed), plan, tail_step=75)
    elif command == "finish":
        finish(root, base, recipe, int(seed), plan)
    else:
        raise SystemExit(f"Unknown action {command}")


if __name__ == "__main__":
    main()
