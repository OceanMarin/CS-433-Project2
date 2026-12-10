"""Plan matched compute and check the pretraining and SFT checkpoint ledgers."""

import json
import os
from pathlib import Path
import sys

from check_verify import BUDGET, PARENT, PARENT_CAP, POSITIONS, SFT_POSITIONS, STEPS, TAIL
from check_verify import plan as reference_plan
from check_verify import verify_sft


MIXTURE = {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}


def read(path):
    return json.loads(path.read_text())


def plan(root):
    from scripts.plan_budget import build_model, scaling_params

    reference = reference_plan(root)
    target = reference["pretrain_flops"]
    configurations = {
        "a": (14, 64, 128, 256, 0.02),
        "b": (14, 64, 128, 512, 0.03),
        "c": (14, 64, 128, 512, 0.014),
        # 13 * 70 rounds up to 6 * 152 = 912 with the existing shape flags.
        "d": (13, 70, 152, 512, 0.02),
    }
    arms = {}
    for arm, (depth, aspect, head, batch, lr) in configurations.items():
        spec = dict(depth=depth, aspect_ratio=aspect, head_dim=head, max_seq_len=1024, window_pattern="L")
        model = build_model(spec)
        per_position = int(model.estimate_flops())
        per_update = per_position * batch * 1024
        sft_update = per_position * SFT_POSITIONS
        steps = (target + per_update // 2) // per_update
        pretraining = steps * per_update
        parent_cap = min(PARENT_CAP, (BUDGET - pretraining) // sft_update - 100)
        total = pretraining + (parent_cap + 100) * sft_update
        assert abs(pretraining - target) < per_update and total <= BUDGET and parent_cap > 0
        if arm != "d":
            assert pretraining == target and per_position == reference["flops_per_position"]
            assert steps == (STEPS * 2 if arm == "a" else STEPS) and parent_cap == PARENT_CAP
        arms[arm] = {
            **spec, "batch_size": batch, "matrix_lr": lr,
            "batch_scaled_matrix_lr": lr * (batch * 1024 / POSITIONS) ** 0.5,
            "steps": steps, "model_config": vars(model.config),
            "total_params": model.num_scaling_params()["total"], "scaling_params": scaling_params(model),
            "pretrain_flops": pretraining, "sft_flops_per_update": sft_update,
            "parent_stop_cap": parent_cap, "training_flops_at_cap": total,
        }
    return {**reference, "arms": arms}


def arm_plan(root, tag):
    return read(root / "preflight.json")["arms"][tag.split("-")[0]]


def base(root, tag):
    reference = read(root / "preflight.json")
    spec = arm_plan(root, tag)
    step = spec["steps"]
    checkpoint = root / tag / "nanochat/base_checkpoints" / tag
    assert (checkpoint / f"model_{step:06}.pt").stat().st_size > 0
    meta = read(checkpoint / f"meta_{step:06}.json")
    assert meta["model_config"] == spec["model_config"]
    args = meta["user_config"]
    for key in ("depth", "aspect_ratio", "head_dim", "batch_size", "matrix_lr", "max_seq_len", "window_pattern"):
        assert args[key] == spec[key], key
    assert args["warmdown_ratio"] == 0.25
    assert args.get("init_seed", 42) == int(tag.split("-s")[1])
    ledger = meta["compute_ledger"]
    stage, = ledger["stages"]
    assert stage["stage"] == "base_train" and stage["init_from"] is None
    assert stage["step"] == meta["step"] == step
    assert stage["tokens"] == spec["batch_size"] * 1024 * step
    assert stage["data"]["pretrain"] == reference["pretrain"] and stage["mixture"] == MIXTURE
    assert stage["flops"] == ledger["train_flops"] == float(spec["pretrain_flops"])
    if tag.endswith("-s123"):
        for rank in range(4):
            audit = read(root / tag / "initialization" / f"first-update-rank{rank}.json")
            assert (audit["rank"], audit["init_seed"], audit["reference_init_seed"]) == (rank, 123, 42)
            assert audit["initial_parameters"] == audit["first_forward_parameters"]
            assert len({audit["initial_parameters"], audit["seed42_parameters"], audit["first_update_parameters"]}) == 3
            assert audit["reference_post_init_rng"] == audit["restored_post_init_rng"]
    return meta


def parent(root, tag, seed):
    reference = read(root / "preflight.json")
    spec = arm_plan(root, tag)
    out = root / tag
    previous = read(out / "base.json")["compute_ledger"]
    cap = spec["parent_stop_cap"]
    checkpoint = out / "nanochat/chatsft_checkpoints" / f"double-s{seed}"
    assert (checkpoint / f"model_{cap:06}.pt").stat().st_size > 0
    meta = read(checkpoint / f"meta_{cap:06}.json")
    assert meta["step"] == cap and meta["user_config"]["output_tag"] == f"double-s{seed}"
    ledger = verify_sft(meta, previous, spec, PARENT, reference["sft"],
                        f"base:{tag}:{spec['steps']}", 2220, cap, 0.8)
    assert ledger["train_flops"] + 100 * spec["sft_flops_per_update"] <= BUDGET
    return cap, ledger


def tail(root, tag, seed, step, previous):
    reference = read(root / "preflight.json")
    spec = arm_plan(root, tag)
    cap = spec["parent_stop_cap"]
    meta = read(root / tag / "nanochat/chatsft_checkpoints" / f"t-s{seed}/meta_{step:06}.json")
    args = meta["user_config"]
    assert meta["step"] == step and args["output_tag"] == f"t-s{seed}"
    assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    return verify_sft(meta, previous, spec, TAIL, reference["tail_data"],
                      f"sft:double-s{seed}:{cap}", 150, 100, 0.4)


if __name__ == "__main__":
    action, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "plan":
        print(json.dumps(plan(root), indent=2))
    elif action == "base":
        print(json.dumps(base(root, *args), indent=2))
    elif action == "parent-step":
        print(parent(root, *args)[0])
    else:
        spec = arm_plan(root, args[0] if args else os.environ["W19_ARM"])
        if action == "parent-cap":
            print(spec["parent_stop_cap"])
        elif action == "step":
            print(spec["steps"])
        elif action == "flags":
            keys = ("depth", "aspect_ratio", "head_dim", "batch_size", "matrix_lr")
            flags = [f"--{key.replace('_', '-')}={spec[key]}" for key in keys]
            print(*flags, f"--num-iterations={spec['steps']}")
        else:
            raise ValueError(action)
