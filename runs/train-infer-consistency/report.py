"""Verify W36 frozen inputs and render paired official evaluation results."""

import json
import math
from pathlib import Path
import runpy
import sys

import torch

from combo_reference import compare, evaluation, read, run_stats, SEEDS, STEPS, SUBSETS
from nanochat.datapipe import fingerprints
from nanochat.gpt import GPT, GPTConfig
from parity_trainer import selection
from tasks.registry import build_task
from trainer import adapted_source

ARMS = ("c", "parity", "boundary")
MIXTURE = "gsm8k:16,mbpp:8,tinygsm:0.125"
POSITIONS = 98_304
CAP = 3 * 10**18


def meta(root, tag, step):
    return read(root / f"nanochat/chatsft_checkpoints/{tag}/meta_{step:06}.json")


def preflight(root, final):
    adapted_source(Path("scripts/chat_sft.py"))
    reference = read(final / "preflight.json")
    model_config = reference["model_config"]
    with torch.device("meta"):
        flops = int(GPT(GPTConfig(**model_config)).estimate_flops()) * POSITIONS
    assert flops == reference["flops_per_update"]
    for seed in SEEDS:
        parent = meta(root, f"double-s{seed}", 1416)
        ledger = parent["compute_ledger"]
        archived = meta(final, f"t-s{seed}", 75)["compute_ledger"]
        assert parent["model_config"] == model_config
        assert ledger["stages"] == archived["stages"][:-1]
        assert ledger["stages"][:-1] == reference["base_ledger"]["stages"]
        assert ledger["train_flops"] + 100 * flops <= CAP
    train, _ = build_task("gsm8k")
    indices = selection(train)
    expected = read(root / "audit.json")["calculator"]["files"]["gsm8k/train"]["counts"]
    assert len(train) == expected["rows"]
    assert len(indices) == expected["rows"] - expected["tool_rows"] + expected["parity_tool_rows"]
    digest = runpy.run_path(str(root / "runner/w20-trainer.py"))["digest"](indices)
    return {"flops_per_update": flops, "model_config": model_config,
            "data": fingerprints(["gsm8k", "mbpp", "tinygsm"], "sft"),
            "parity_selection": {"rows": len(indices), "original": len(train), "sha256": digest},
            "eval_config": read(final / "results/t-s1-75.json")["config"]}


def verified_run(root, plan, arm, seed, step):
    tag = f"{arm}-s{seed}"
    stem = root / f"results/{tag}-{step}"
    if not all(stem.with_suffix(suffix).exists() for suffix in (".json", ".predictions.jsonl", ".calls.json")):
        return None
    parent = meta(root, f"double-s{seed}", 1416)["compute_ledger"]
    checkpoint = meta(root, tag, step)
    ledger = checkpoint["compute_ledger"]
    last = ledger["stages"][-1]
    args = checkpoint["user_config"]
    assert checkpoint["step"] == step and checkpoint["model_config"] == plan["model_config"]
    assert ledger["stages"][:-1] == parent["stages"]
    assert last["parent"] == f"sft:double-s{seed}:1416" and last["mixture"] == MIXTURE
    assert last["data"]["sft"] == plan["data"] and last["tokens"] == POSITIONS * step
    assert last["flops"] == float(step * plan["flops_per_update"])
    assert math.isclose(ledger["train_flops"], parent["train_flops"] + last["flops"], rel_tol=1e-14)
    assert ledger["train_flops"] <= CAP
    assert (checkpoint["batch_size"], checkpoint["device_batch_size"], checkpoint["max_seq_len"]) == (512, 32, 192)
    assert (args["init_lr_frac"], args["num_iterations"], args["stop_after"], args["load_optimizer"]) == (0.4, 150, 100, 0)
    assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    if arm == "parity":
        assert read(root / f"selection/{tag}-parity.json") == plan["parity_selection"]
    result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                        plan["eval_config"], ledger["train_flops"])
    assert result[0]["model"] == f"sft:{tag}:{step}"
    counts = checkpoint["consumed_assistant_targets"]
    calls = read(stem.with_suffix(".calls.json"))
    return result, ledger["train_flops"], counts, sum(calls[k]["calls"] > 0 for k in result[1]["math/arithmetic"])


def markdown(root, final):
    plan = read(root / "preflight.json")
    groups = {}
    print("## GPU probes\n")
    for filename in ("decode.json", "decode-fp32.json", "speed.json"):
        path = root / filename
        if path.exists():
            receipt = read(path)
            receipt.pop("single", None)
            print(f"`{filename}`\n\n```json\n{json.dumps(receipt, indent=2)}\n```\n")
        else:
            print(f"Pending `{filename}`.\n")
    print("## Per-seed validation\n")
    print("| Arm | Seed | Tail | Score | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | FLOPs | GSM8K target share | Arithmetic items using calculator |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    pending = []
    for arm in ARMS:
        for step in STEPS:
            runs = []
            for seed in SEEDS:
                verified = verified_run(root, plan, arm, seed, step)
                if verified is None:
                    pending.append(f"{arm}/{seed}/{step}")
                    continue
                result, flops, counts, calls = verified
                summary = result[0]["summary"]
                scores = [summary["final_score"], *(summary["subsets"][k]["accuracy"] for k in SUBSETS)]
                cells = " | ".join(f"{value:.2%}" for value in scores)
                share = counts["gsm8k"] / sum(counts.values())
                print(f"| {arm} | {seed} | {step} | {cells} | {flops:,.0f} | {share:.2%} | {calls} |")
                runs.append(result)
            if len(runs) == len(SEEDS):
                groups[arm, step] = runs
    if pending:
        print("\nPending " + ", ".join(pending) + ".")
    print("\n## Three-seed means and matched differences\n")
    print("| Arm | Tail | Official | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ control (pp) | Item 95% CI | Seed 95% CI |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for (arm, step), runs in groups.items():
        stats = run_stats(runs)
        means = " | ".join(f"{stats['means'][k]:.2f}%" for k in SUBSETS)
        diff = compare(runs, groups["c", step]) if arm != "c" and ("c", step) in groups else None
        change = "— | — | —"
        if diff:
            intervals = " | ".join(f"[{diff[k][0]:+.2f}, {diff[k][1]:+.2f}]" for k in ("item_ci_pp", "seed_ci_pp"))
            change = f"{diff['mean_pp']:+.2f} | {intervals}"
        print(f"| {arm} | {step} | {stats['mean_pct']:.2f}% | {stats['seed_sd_pp']:.2f} | {means} | {change} |")
    print("\nTail 75 is the primary endpoint. Validation-selected three-seed peaks are descriptive.")
    for arm in ARMS:
        if all((arm, step) in groups for step in STEPS):
            score, step = max((run_stats(groups[arm, step])["mean_pct"], step) for step in STEPS)
            print(f"- {arm}: tail {step}, {score:.2f}%.")


if __name__ == "__main__":
    action, root, final = sys.argv[1:]
    if action == "preflight":
        print(json.dumps(preflight(Path(root), Path(final)), indent=2))
    elif action == "markdown":
        markdown(Path(root), Path(final))
    else:
        raise ValueError(action)
