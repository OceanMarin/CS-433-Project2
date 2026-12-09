"""Check matched inputs and compute, then report paired checkpoint comparisons."""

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


W6 = Path("/scratch/bche/cs433-sft-code-followup-9796ab9")
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
SINGLES = ("p", "m", "t")
CAP = 3_000_000_000_000_000_000
POS = 98_304


def parent_label(arm, seed):
    changes = "" if arm == "control" else arm.replace("t", "")
    return f"{changes}-parent-s{seed}" if changes else f"double-s{seed}"


def parent_mix(plan, arm):
    return plan["broad_mix"] if "m" in arm else PARENT_MIX


def preflight(root, control, base_tag, base_step):
    base_step = int(base_step)
    control = Path(control)
    reference = read(control / "preflight.json")
    base_dir = root / f"nanochat/base_checkpoints/{base_tag}"
    assert (base_dir / f"model_{base_step:06}.pt").stat().st_size > 0
    meta = read(base_dir / f"meta_{base_step:06}.json")
    ledger = meta["compute_ledger"]
    base_stages = ledger["stages"]
    assert base_stages == reference["base_ledger"]["stages"] and meta["step"] == base_step
    base_stage, = base_stages
    with torch.device("meta"):
        flops_per_position = int(GPT(GPTConfig(**meta["model_config"])).estimate_flops())
    flops_per_update = flops_per_position * POS
    base_flops_exact = flops_per_position * base_stage["tokens"]
    assert math.isclose(ledger["train_flops"], base_flops_exact, rel_tol=1e-14)
    parent_cap = min(2220, (CAP - base_flops_exact) // flops_per_update - 100)
    assert parent_cap > 0 and parent_cap == reference["parent_stop_cap"]
    dose = read(W6 / "dose.json")
    assert dose["broad"]["rows"] == 613 and dose["broad_epochs"] == 72.75122349102773
    manifest = read(W6 / "nanochat/data/sft/magicoder_broad/manifest.json")
    assert manifest["counts"]["train"] == 613
    assert manifest["spec"] == read(W6 / "runner/data.json")["sft"]["magicoder_broad"]
    broad_mix = f"{PARENT_MIX},magicoder_broad:{dose['broad_epochs']}"
    data = {key: fingerprints(mixture_sources(mix), "sft") for key, mix in
            (("parent", PARENT_MIX), ("broad", broad_mix), ("tail", TAIL_MIX))}
    assert data["parent"] == reference["parent_data"] and data["tail"] == reference["tail_data"]
    assert data["broad"] == {**data["parent"], "magicoder_broad": manifest["fingerprint"]}
    adapted_source(Path("scripts/chat_sft.py"))
    return {"control": str(control), "base_tag": base_tag, "base_step": base_step,
            "model_config": meta["model_config"], "base_ledger": ledger, "broad_mix": broad_mix,
            "data": data, "parent_cap": parent_cap, "flops_per_update": flops_per_update,
            "max_lineage_flops_exact": base_flops_exact + (parent_cap + 100) * flops_per_update}


def verified_stage(meta, parent, plan, mix, source, data, lr, schedule, stop):
    step = meta["step"]
    output = meta["compute_ledger"]
    last = output["stages"][-1]
    args = meta["user_config"]
    assert meta["model_config"] == plan["model_config"]
    assert output["stages"][:-1] == parent["stages"]
    assert last["stage"] == "sft" and last["step"] == step and last["tokens"] == POS * step
    assert last["parent"] == source and last["mixture"] == mix and last["data"]["sft"] == data
    assert last["flops"] == float(step * plan["flops_per_update"])
    assert math.isclose(output["train_flops"], parent["train_flops"] + last["flops"], rel_tol=1e-14)
    assert output["train_flops"] <= CAP
    assert (meta["batch_size"], meta["device_batch_size"], meta["max_seq_len"]) == (512, 32, 192)
    assert (args["init_lr_frac"], args["warmdown_ratio"], args["final_lr_frac"], args["load_optimizer"]) == (lr, 0.5, 0.0, 0)
    assert args["num_iterations"] == schedule and args["stop_after"] == stop
    counts = meta["consumed_assistant_targets"]
    assert set(counts) == set(data) and sum(counts.values()) <= POS * step
    return output


def verified_parent(root, plan, arm, seed):
    label = parent_label(arm, seed)
    directory = root / f"nanochat/chatsft_checkpoints/{label}"
    path, = directory.glob("meta_*.json")
    meta = read(path)
    step = meta["step"]
    assert 0 < step <= plan["parent_cap"] and (directory / f"model_{step:06}.pt").stat().st_size > 0
    source = f"base:{plan['base_tag']}:{plan['base_step']}"
    ledger = verified_stage(meta, plan["base_ledger"], plan, parent_mix(plan, arm), source,
                            plan["data"]["broad" if "m" in arm else "parent"],
                            0.4 if "p" in arm else 0.8, 2220, plan["parent_cap"])
    assert ledger["train_flops"] + 100 * plan["flops_per_update"] <= CAP
    return step, ledger, meta["consumed_assistant_targets"]


def parameters(root, arm):
    plan = read(root / "preflight.json")
    print(plan["base_tag"], plan["base_step"], plan["parent_cap"], parent_mix(plan, arm), TAIL_MIX)


def parent_step(root, arm, seed):
    print(verified_parent(root, read(root / "preflight.json"), arm, seed)[0])


def collect(root, mode="all"):
    plan = read(root / "preflight.json")
    reference = Path(plan["control"])
    expected = read(reference / "results/B-s1-100.json")["config"]
    known_combination = root / "combined-arm"
    arms = ["control", *SINGLES]
    if mode == "all" and known_combination.exists():
        arms.append(known_combination.read_text().strip())
    groups = {arm: {k: [] for k in ("parent", *(str(s) for s in STEPS))} for arm in arms}
    rows = {}
    for arm in arms:
        for seed in SEEDS:
            parent, parent_ledger, parent_counts = verified_parent(root, plan, arm, seed)
            for step in (None, *STEPS):
                key = "parent" if step is None else str(step)
                if step is None:
                    label = parent_label(arm, seed)
                    expected_model = f"sft:{label}:{parent}"
                    ledger, counts = parent_ledger, parent_counts
                    directory = reference if arm in ("control", "t") else root
                else:
                    tag = f"B-s{seed}" if arm == "control" else f"{arm}-s{seed}"
                    label = f"{tag}-{step}"
                    directory = reference if arm == "control" else root
                    meta = read(directory / f"nanochat/chatsft_checkpoints/{tag}/meta_{step:06}.json")
                    assert meta["step"] == step
                    assert [meta["user_config"][k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
                    ledger = verified_stage(meta, parent_ledger, plan, TAIL_MIX,
                                            f"sft:{parent_label(arm, seed)}:{parent}", plan["data"]["tail"],
                                            0.4 if "t" in arm and arm != "control" else 0.8, 150, 100)
                    expected_model = f"sft:{tag}:{step}"
                    counts = meta["consumed_assistant_targets"]
                stem = directory / f"results/{label}"
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    expected, ledger["train_flops"])
                assert result[0]["model"] == expected_model
                calls = read(stem.with_suffix(".calls.json"))
                assert calls.keys() == result[1]["math/arithmetic"].keys() | result[1]["math/gsm8k_easy"].keys()
                groups[arm][key].append(result)
                rows[f"{arm}/{seed}/{key}"] = {
                    "model": expected_model, "parent_updates": parent, "tail_updates": step or 0,
                    "correct": {name: sum(items.values()) for name, items in result[1].items()},
                    "score": result[0]["summary"]["final_score"], "ledger": ledger, "target_counts": counts,
                    "arithmetic_calls": sum(calls[k]["calls"] > 0 for k in result[1]["math/arithmetic"]),
                }
    summary = {}
    for arm, sets in groups.items():
        summary[arm] = {key: {**run_stats(runs), "vs_control": compare(runs, groups["control"][key])}
                        for key, runs in sets.items()}
        scores = np.asarray([summary[arm][str(s)]["seed_scores_pct"] for s in STEPS])
        summary[arm]["late_spread_pp"] = {"by_seed": np.ptp(scores, axis=0).tolist(),
                                          "seed_mean_trajectory": float(np.ptp(scores.mean(axis=1)))}
    return {"plan": plan, "summary": summary, "rows": rows}


def select(root):
    summary = collect(root, "singles")["summary"]
    print("".join(arm for arm in SINGLES if summary[arm]["100"]["vs_control"]["mean_pp"] > 0))


if __name__ == "__main__":
    action, root, *args = sys.argv[1:]
    root = Path(root)
    if action in ("parameters", "parent-step", "select"):
        {"parameters": parameters, "parent-step": parent_step, "select": select}[action](root, *args)
    else:
        print(json.dumps({"preflight": preflight, "collect": collect}[action](root, *args), indent=2))
