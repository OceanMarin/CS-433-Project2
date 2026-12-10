"""Plan matched W47 runs, enforce the pre-registered BPB gate, and verify ledgers."""

import json
from pathlib import Path
import re
from statistics import median
import sys

from check_verify import (
    BUDGET, FINAL, PARENT, PARENT_CAP, POSITIONS, SFT_POSITIONS, STEPS, TAIL, W2_BASE,
    plan as reference_plan,
)
from combo_reference import SEEDS, compare, evaluation
from model_variant import ARMS, install

MIXTURE = {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
PILOT_STEPS = 1184  # 25% of W2's 4,737 updates (4737 * 0.25 = 1184.25)
STACKED_SHAPE = (256, 24, 384)
TAIL_STOP = 75
TAIL_CAP = 100
GATE_MIN_COMBINED_GAIN = 0.005
GATE_MAX_FINEWEB_LOSS = 0.005
SFT_EXTEND_SEEDS = (3, 4, 5)
SFT_EXTEND_MIN_DELTA_PP = 1.0


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plan(root):
    import torch

    install("w2")
    from nanochat.gpt import GPT, GPTConfig

    reference = reference_plan(root)
    target = reference["pretrain_flops"]
    assert target == 2_830_116_177_932_451_840 and STEPS == 4737
    pilot_target = reference["flops_per_position"] * POSITIONS * PILOT_STEPS
    arms = {}
    for arm in ARMS:
        with torch.device("meta"):
            model = GPT(GPTConfig(**reference["model_config"], architecture=arm))
        rate = model.estimate_flops()
        per_update = rate * POSITIONS
        sft_update = rate * SFT_POSITIONS
        max_pretrain = min(target, BUDGET - (PARENT_CAP + TAIL_CAP) * sft_update)
        full_steps = max_pretrain // per_update
        pilot_steps = (pilot_target + per_update // 2) // per_update
        assert full_steps * per_update + (PARENT_CAP + TAIL_CAP) * sft_update <= BUDGET
        assert abs(pilot_steps * per_update - pilot_target) <= per_update // 2
        scaling = model.num_scaling_params()
        arms[arm] = {
            "model_config": vars(model.config),
            "total_params": scaling["total"],
            "bigram_params": scaling["bigram_embeds"],
            "conv_params": model.num_conv_params(),
            "matmul_params": model.num_matmul_params(),
            "flops_per_position": rate,
            "prefill_flops_1024": model.estimate_prefill_flops(1024),
            "decode_flops_1024": model.estimate_decode_flops(1024),
            "tokens_at_w2_flops": target // rate,
            "pilot_steps": pilot_steps,
            "pilot_flops": pilot_steps * per_update,
            "pilot_tokens": pilot_steps * POSITIONS,
            "full_steps": full_steps,
            "full_flops": full_steps * per_update,
            "full_tokens": full_steps * POSITIONS,
            "sft_flops_per_update": sft_update,
            "tail25_total": full_steps * per_update + (PARENT_CAP + 25) * sft_update,
            "tail75_total": full_steps * per_update + (PARENT_CAP + 75) * sft_update,
            "tail100_total": full_steps * per_update + (PARENT_CAP + 100) * sft_update,
        }
    return {
        **reference,
        "pilot_w2_steps": PILOT_STEPS,
        "gate": {
            "min_combined_finemath_codeparrot_gain": GATE_MIN_COMBINED_GAIN,
            "max_fineweb_loss": GATE_MAX_FINEWEB_LOSS,
        },
        "arms": arms,
    }


def verify_base(root, phase, arm):
    data = read(root / "preflight.json")
    spec = data["arms"][arm]
    step = spec[f"{phase}_steps"]
    out = root / phase / arm
    prefix = out / "nanochat/base_checkpoints" / arm
    for filename in (f"model_{step:06}.pt", *(f"optim_{step:06}_rank{i}.pt" for i in range(4))):
        assert (prefix / filename).stat().st_size > 0, filename
    meta = read(prefix / f"meta_{step:06}.json")
    assert meta["model_config"] == spec["model_config"]
    original = read(W2_BASE / f"meta_{STEPS:06}.json")["user_config"]
    args = meta["user_config"]
    diagnostic_keys = {"eval_every", "sample_every", "save_every"}
    allowed_keys = {"num_iterations", "mixture", "model_tag"} | diagnostic_keys
    assert {k: v for k, v in args.items() if k not in allowed_keys} == {
        k: v for k, v in original.items() if k not in allowed_keys
    }
    stage, = meta["compute_ledger"]["stages"]
    assert stage["stage"] == "base_train" and stage["init_from"] is None
    assert stage["tokens"] == step * POSITIONS and meta["step"] == stage["step"] == step
    assert stage["data"]["pretrain"] == data["pretrain"] and stage["mixture"] == MIXTURE
    assert stage["flops"] == meta["compute_ledger"]["train_flops"] == float(spec[f"{phase}_flops"])
    return meta


def pilot_table(root):
    plan_data = read(root / "preflight.json")
    config = read(FINAL / "results/t-s1-100.json")["config"]
    results = {}
    identities = {}
    for arm in ARMS:
        out = root / "pilot" / arm
        if not (out / "base.done").is_file():
            continue
        spec = plan_data["arms"][arm]
        verify_base(root, "pilot", arm)
        receipt, _ = evaluation(out / "official.json", out / "official.predictions.jsonl",
                                config, spec["pilot_flops"])
        assert receipt["model"] == f"base:{arm}:{spec['pilot_steps']}"
        exact = read(out / "exactness.json")
        assert exact["arm"] == arm and exact["all_exact"] is True
        bpb = read(out / "bpb.json")
        assert bpb["step"] == spec["pilot_steps"]
        assert bpb["positions_per_source"] == 10_485_760 and bpb["world_size"] == 4
        rates = [int(rate.replace(",", "")) for step, rate in re.findall(
            r"step (\d+)/\d+.*?tok/sec: ([\d,]+)", (out / "base.log").read_text(encoding="utf-8")
        ) if 100 <= int(step) < spec["pilot_steps"]]
        assert len(rates) == spec["pilot_steps"] - 100
        for name, source in bpb["sources"].items():
            identity = (source["fingerprint"], source["bytes_by_global_batch"], source["ordered_token_digests_by_rank"])
            assert source["fingerprint"] == plan_data["pretrain"][name]
            assert identities.setdefault(name, identity) == identity
        sources = {name: bpb["sources"][name]["bpb"] for name in MIXTURE}
        results[arm] = {
            "sources": sources,
            "weighted_bpb": sum(weight * sources[name] for name, weight in MIXTURE.items()),
            "tokens_per_second": median(rates),
        }
    return results


def gate_decision(root):
    pilots = pilot_table(root)
    assert set(pilots) == set(ARMS), f"All four verified pilot receipts required, got {sorted(pilots)}"
    w2 = pilots["w2"]["sources"]
    decisions = {}
    passing = []
    for arm in ARMS[1:]:
        s = pilots[arm]["sources"]
        d_fm = w2["finemath_fullbudget"] - s["finemath_fullbudget"]
        d_cp = w2["codeparrot_fullbudget"] - s["codeparrot_fullbudget"]
        combined_gain = d_fm + d_cp
        fw_loss = s["fineweb"] - w2["fineweb"]
        passed = (combined_gain >= GATE_MIN_COMBINED_GAIN) and (fw_loss <= GATE_MAX_FINEWEB_LOSS)
        decisions[arm] = {
            "fineweb_loss": fw_loss,
            "finemath_gain": d_fm,
            "codeparrot_gain": d_cp,
            "combined_math_code_gain": combined_gain,
            "passed": passed,
        }
        if passed:
            passing.append(arm)
    return {
        "criterion": {
            "min_combined_finemath_codeparrot_gain": GATE_MIN_COMBINED_GAIN,
            "max_fineweb_loss": GATE_MAX_FINEWEB_LOSS,
        },
        "pilots": pilots,
        "decisions": decisions,
        "passing_arms": passing,
        "stage_b_arms": (["w2", *passing] if passing else []),
    }


def strict_receipt(out, stage, seed):
    receipt = read(out / "results" / f"strict-{stage}-s{seed}" / "rank-0.json")
    assert receipt["mode"] == "deterministic"
    assert receipt["fa3"] is False
    assert receipt["deterministic"] is True
    assert receipt["deterministic_warn_only"] is False
    assert receipt["math_sdp"] is True
    assert receipt["flash_sdp"] is False
    assert receipt["efficient_sdp"] is False
    assert receipt["cudnn_sdp"] is False
    assert receipt["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    return (receipt["gpu"], receipt["torch"], receipt["cuda"], tuple(sorted(receipt["packages"].items())))


def verify_sft_stage(meta, previous, spec, expected, mixture, data, source, horizon, cap, initial_lr, shape):
    args = meta["user_config"]
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    step = meta["step"]
    assert ledger["stages"][:-1] == previous["stages"]
    assert meta["model_config"] == spec["model_config"]
    assert stage["stage"] == "sft" and stage["step"] == step and stage["tokens"] == step * SFT_POSITIONS
    assert stage["flops"] == float(step * spec["sft_flops_per_update"])
    assert stage["parent"] == source and stage["mixture"] == mixture and stage["data"]["sft"] == data
    assert ledger["train_flops"] == previous["train_flops"] + stage["flops"] <= BUDGET
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == shape
    assert meta["total_batch_size"] == SFT_POSITIONS
    assert (args["num_iterations"], args["stop_after"], args["load_optimizer"]) == (horizon, cap, 0)
    assert (args["init_lr_frac"], args["warmdown_ratio"], args["final_lr_frac"]) == (initial_lr, 0.5, 0.0)
    return ledger


def sft_meta(root, arm, seed, step=None):
    out = root / "full" / arm
    config = read(root / "preflight.json")
    spec = config["arms"][arm]
    parent_tag = f"stacked-parent-s{seed}"
    parent_dir = out / "nanochat/chatsft_checkpoints" / parent_tag
    meta = read(parent_dir / f"meta_{PARENT_CAP:06}.json")
    previous = read(out / "base.json")["compute_ledger"]
    assert meta["step"] == PARENT_CAP
    strict_receipt(out, "parent", seed)
    ledger = verify_sft_stage(
        meta, previous, spec, PARENT, config["sft"],
        f"base:{arm}:{spec['full_steps']}", PARENT_CAP, PARENT_CAP, 0.8, STACKED_SHAPE,
    )
    if step is None:
        return ledger
    strict_receipt(out, "tail", seed)
    tail_dir = out / "nanochat/chatsft_checkpoints" / f"stacked-tail-s{seed}"
    meta = read(tail_dir / f"meta_{step:06}.json")
    args = meta["user_config"]
    assert meta["step"] == step
    assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    return verify_sft_stage(
        meta, ledger, spec, TAIL, config["tail_data"],
        f"sft:{parent_tag}:{PARENT_CAP}", 150, TAIL_STOP, 0.4, (192, 32, 512),
    )


def sft_gate_decision(root):
    gate = read(root / "gate.json")
    stage_b_arms = gate["stage_b_arms"]
    passing_pretrain = gate["passing_arms"]
    assert "w2" in stage_b_arms and passing_pretrain, "Stage B arms required for SFT gate"
    eval_config = read(FINAL / "results/t-s1-100.json")["config"]
    by_arm = {}
    for arm in stage_b_arms:
        out = root / "full" / arm
        verify_base(root, "full", arm)
        by_arm[arm] = {}
        for step in (25, 75):
            trio = []
            for seed in SEEDS:
                assert (out / "results" / f"completed-{seed}").is_file(), f"Missing {arm} seed {seed}"
                ledger = sft_meta(root, arm, seed, step)
                stem = out / "results" / f"stacked-tail-s{seed}-{step}"
                trio.append(evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                       eval_config, ledger["train_flops"]))
            by_arm[arm][step] = trio
    decisions = {}
    extend_passing = []
    for arm in passing_pretrain:
        d25 = compare(by_arm[arm][25], by_arm["w2"][25])
        d75 = compare(by_arm[arm][75], by_arm["w2"][75])
        passed = d25["mean_pp"] >= SFT_EXTEND_MIN_DELTA_PP
        decisions[arm] = {
            "tail25_delta_pp": d25["mean_pp"],
            "tail25_item_ci_pp": list(d25["item_ci_pp"]),
            "tail25_seed_ci_pp": list(d25["seed_ci_pp"]),
            "tail75_delta_pp": d75["mean_pp"],
            "tail75_item_ci_pp": list(d75["item_ci_pp"]),
            "tail75_seed_ci_pp": list(d75["seed_ci_pp"]),
            "passed": passed,
        }
        if passed:
            extend_passing.append(arm)
    return {
        "criterion": {"primary_tail": 25, "min_tail25_delta_pp": SFT_EXTEND_MIN_DELTA_PP, "initial_seeds": list(SEEDS), "extend_seeds": list(SFT_EXTEND_SEEDS)},
        "decisions": decisions,
        "passing_arms": extend_passing,
        "extend_arms": (["w2", *extend_passing] if extend_passing else []),
    }


if __name__ == "__main__":
    action, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "plan":
        result = plan(root)
    elif action == "base":
        result = verify_base(root, *args)
    elif action == "gate":
        result = gate_decision(root)
    elif action == "passing":
        print(" ".join(read(root / "gate.json")["stage_b_arms"]))
        sys.exit(0)
    elif action == "sft-gate":
        result = sft_gate_decision(root)
    elif action == "sft-extend-arms":
        print(" ".join(read(root / "sft-gate.json")["extend_arms"]))
        sys.exit(0)
    elif action == "step":
        phase, arm = args
        result = read(root / "preflight.json")["arms"][arm][f"{phase}_steps"]
    elif action == "sft":
        arm, seed, step = args
        result = sft_meta(root, arm, int(seed), None if step == "parent" else int(step))
    else:
        raise ValueError(action)
    print(json.dumps(result, indent=2))
