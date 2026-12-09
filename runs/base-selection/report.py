"""Verify budget and immutable inputs, then assemble seed-matched comparisons."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from combo_reference import compare, evaluation, read, run_stats, SEEDS, STEPS
from nanochat.datapipe import fingerprints
from nanochat.gpt import GPT, GPTConfig
from tasks.registry import mixture_sources
from trainer import adapted_source


PRETRAIN = Path("/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a")
COMBO = Path("/scratch/bche/cs433-sft-combo-9796ab9")
FINEWEB = Path("/scratch/bche/results/checkpoints/full-budget/pre6977_sft417/base")
DEPTHS = {"d12": 6977, "d14": 4737}
BUDGET = 3_000_000_000_000_000_000
POS = 98_304
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"


def compute_plan(depth, meta):
    with torch.device("meta"):
        model = GPT(GPTConfig(**meta["model_config"]))
    per_position = int(model.estimate_flops())
    planned = read(PRETRAIN / "budget-preflight.json")[depth]
    assert per_position == planned["flops_per_token"]
    base_step = DEPTHS[depth]
    pretrain_flops = per_position * 524_288 * base_step
    sft_per_update = per_position * POS
    affordable = (BUDGET - pretrain_flops) // sft_per_update
    parent_stop = min(2220, affordable - 100)
    assert parent_stop > 0
    total_at_cap = pretrain_flops + sft_per_update * (parent_stop + 100)
    return {"base_step": base_step, "flops_per_position": per_position, "sft_flops_per_update": sft_per_update,
            "pretrain_flops_exact": pretrain_flops, "parent_stop_cap": parent_stop, "parent_schedule_horizon": 2220,
            "tail_updates": 100, "total_flops_at_cap": total_at_cap, "model_config": meta["model_config"]}


def source_dir(depth):
    return PRETRAIN / f"{depth}/nanochat/base_checkpoints/{depth}"


def preview(_root):
    adapted_source(Path("scripts/chat_sft.py"))
    return {
        depth: compute_plan(depth, read(max(source_dir(depth).glob("meta_*.json"))))
        for depth in DEPTHS
    }


def preflight(root, depth):
    assert (PRETRAIN / depth / "base.done").is_file()
    suffix = f"{DEPTHS[depth]:06}"
    assert (root / f"{depth}/nanochat/base_checkpoints/{depth}/model_{suffix}.pt").stat().st_size > 0
    meta = read(source_dir(depth) / f"meta_{suffix}.json")
    plan = compute_plan(depth, meta)
    stage, = meta["compute_ledger"]["stages"]
    assert meta["step"] == DEPTHS[depth] and meta["user_config"]["warmdown_ratio"] == 0.25
    assert stage["stage"] == "base_train" and stage["step"] == meta["step"]
    assert stage["tokens"] == 524_288 * DEPTHS[depth] and stage["flops"] == float(plan["pretrain_flops_exact"])
    assert stage["mixture"] == {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
    expected = read(PRETRAIN / "inputs.json")
    assert stage["data"]["pretrain"] == expected["pretrain"]
    fw_parent = read(COMBO / "preflight.json")["parents"]["42"]["ledger"]["stages"][-1]
    parent_data = fingerprints(mixture_sources(PARENT_MIX), "sft")
    tail_data = fingerprints(mixture_sources(TAIL_MIX), "sft")
    assert parent_data == fw_parent["data"]["sft"] == expected["sft"]
    assert tail_data == read(COMBO / "preflight.json")["tail_data"]["B"]
    fw_meta = read(FINEWEB / "meta_006977.json")
    inherited = ("embedding_lr", "unembedding_lr", "matrix_lr")
    assert all(meta["user_config"][k] == fw_meta["user_config"][k] for k in inherited)
    return {**plan, "base_ledger": meta["compute_ledger"], "parent_data": parent_data, "tail_data": tail_data,
            "inherited_learning_rates": {k: meta["user_config"][k] for k in inherited}}


def verify_stage(meta, parent, plan, mixture, manifest, source, horizon, cap):
    args = meta["user_config"]
    step = meta["step"]
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    assert ledger["stages"][:-1] == parent["stages"]
    assert meta["model_config"] == plan["model_config"]
    assert stage["stage"] == "sft" and stage["step"] == step and stage["tokens"] == POS * step
    assert stage["flops"] == float(plan["sft_flops_per_update"] * step)
    assert math.isclose(ledger["train_flops"], parent["train_flops"] + stage["flops"], rel_tol=1e-14)
    assert ledger["train_flops"] <= BUDGET
    assert stage["parent"] == source and stage["data"]["sft"] == manifest and stage["mixture"] == mixture
    assert args["num_iterations"] == horizon and args["stop_after"] == cap and args["load_optimizer"] == 0
    assert (meta["max_seq_len"], meta["batch_size"], meta["device_batch_size"]) == (192, 512, 32)
    assert (args["init_lr_frac"], args["warmdown_ratio"], args["final_lr_frac"]) == (0.8, 0.5, 0.0)
    return ledger


def verified_parent(root, depth, seed):
    out = root / depth
    plan = read(out / "preflight.json")
    tag = f"double-s{seed}"
    directory = out / f"nanochat/chatsft_checkpoints/{tag}"
    path, = list(directory.glob("meta_*.json"))
    meta = read(path)
    step = meta["step"]
    assert (directory / f"model_{step:06}.pt").stat().st_size > 0
    assert 0 < step <= plan["parent_stop_cap"]
    ledger = verify_stage(meta, plan["base_ledger"], plan, PARENT_MIX, plan["parent_data"],
                          f"base:{depth}:{plan['base_step']}", 2220, plan["parent_stop_cap"])
    assert ledger["train_flops"] + 100 * plan["sft_flops_per_update"] <= BUDGET
    return step, ledger


def check_parent(root, depth, seed):
    step, _ = verified_parent(root, depth, seed)
    print(step)


def collect(root, depth):
    out = root / depth
    plan = read(out / "preflight.json")
    combo_report = read(COMBO / "results/verified.json")
    official_config = read(COMBO / "results/B-s1-100.json")["config"]
    rows = {}
    groups = {"parent": [], **{str(step): [] for step in STEPS}}
    refs = {key: [] for key in groups}
    combo_parent_total = read(COMBO / "preflight.json")["parents"]["42"]["ledger"]["train_flops"]
    for seed in SEEDS:
        tag = f"double-s{seed}"
        parent_step, parent_ledger = verified_parent(root, depth, seed)
        for step in (None, *STEPS):
            key = "parent" if step is None else str(step)
            label = tag if step is None else f"B-s{seed}-{step}"
            model = f"sft:{tag}:{parent_step}" if step is None else f"sft:B-s{seed}:{step}"
            if step is None:
                ledger = parent_ledger
                counts = None
                original = Path("/scratch/bche/cs433-sft-schedule-9796ab9/results") / f"{tag}-1742"
                original_flops = combo_parent_total
            else:
                meta = read(out / f"nanochat/chatsft_checkpoints/B-s{seed}/meta_{step:06}.json")
                assert meta["step"] == step
                ledger = verify_stage(meta, parent_ledger, plan, TAIL_MIX, plan["tail_data"],
                                      f"sft:{tag}:{parent_step}", 150, 100)
                assert [meta["user_config"][k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
                counts = meta["consumed_assistant_targets"]
                assert set(counts) == set(plan["tail_data"]) and sum(counts.values()) <= POS * step
                original = COMBO / f"results/{label}"
                original_flops = combo_report["runs"][label]["ledger"]["train_flops"]
            stem = out / f"results/{label}"
            result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                official_config, ledger["train_flops"])
            assert result[0]["model"] == model
            calls = read(stem.with_suffix(".calls.json"))
            assert calls.keys() == result[1]["math/arithmetic"].keys() | result[1]["math/gsm8k_easy"].keys()
            groups[key].append(result)
            rows[label] = {"seed": seed, "parent_step": parent_step, "tail_step": step, "ledger": ledger,
                           "correct": {k: sum(g.values()) for k, g in result[1].items()},
                           "score": result[0]["summary"]["final_score"],
                           "arithmetic_calls": sum(calls[k]["calls"] > 0 for k in result[1]["math/arithmetic"]),
                           "assistant_targets": counts}
            refs[key].append(evaluation(original.with_suffix(".json"), original.with_suffix(".predictions.jsonl"),
                                        official_config, original_flops))
    summary = {key: {**run_stats(runs), "vs_fineweb": compare(runs, refs[key])} for key, runs in groups.items()}
    trajectory = np.asarray([summary[str(step)]["seed_scores_pct"] for step in STEPS])
    for step in STEPS:
        summary[str(step)]["vs_parent"] = compare(groups[str(step)], groups["parent"])
    return {"plan": plan, "summary": summary, "rows": rows,
            "late_checkpoint_spread_pp": np.ptp(trajectory, axis=0).tolist()}


if __name__ == "__main__":
    action, root, *args = sys.argv[1:]
    if action == "parent-step":
        check_parent(Path(root), *args)
    else:
        result = {"preview": preview, "preflight": preflight, "collect": collect}[action](Path(root), *args)
        print(json.dumps(result, indent=2))
