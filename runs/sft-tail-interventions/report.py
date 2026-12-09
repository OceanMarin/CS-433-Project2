"""W20 SFT tail interventions: preflight, run parameters and the paired report."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from combo_reference import compare, evaluation, read, run_stats, SEEDS, STEPS, SUBSETS
from nanochat.datapipe import fingerprints
from nanochat.gpt import GPT, GPTConfig
from tasks.registry import mixture_sources
from trainer import adapted_source

FINAL = Path("/scratch/bche/cs433-sft-final-d14-9796ab9")
CAP = 3_000_000_000_000_000_000
POS = 98_304
PARENT_STEP = 1416
BASE_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
ARMS = {
    "c": (BASE_MIX, ""),
    "m": ("gsm8k:16,mbpp:28,tinygsm:0.125", "--mbpp-complete"),
    "g": (BASE_MIX, "--gsm8k-short-extra 8"),
    "s": (BASE_MIX, ""),
}
GEOMETRY = {"s": (384, 24, 256)}
NAMES = {"c": "Control rerun", "m": "Complete MBPP ×28", "g": "Short GSM8K calls +8", "s": "256 positions",
         "t": "Historical final recipe"}


def parent_meta(root, seed):
    return read(root / f"nanochat/chatsft_checkpoints/double-s{seed}/meta_{PARENT_STEP:06}.json")


def preflight(root):
    adapted_source(Path("scripts/chat_sft.py"))
    reference = read(FINAL / "preflight.json")
    flops_per_update = reference["flops_per_update"]
    with torch.device("meta"):
        assert int(GPT(GPTConfig(**reference["model_config"])).estimate_flops()) * POS == flops_per_update
    parents = {}
    for seed in SEEDS:
        meta = parent_meta(root, seed)
        ledger = meta["compute_ledger"]
        assert meta["step"] == PARENT_STEP and meta["model_config"] == reference["model_config"]
        assert ledger["stages"][:-1] == reference["base_ledger"]["stages"]
        historical = read(FINAL / f"nanochat/chatsft_checkpoints/t-s{seed}/meta_000075.json")["compute_ledger"]
        assert historical["stages"][:-1] == ledger["stages"]
        at = {step: ledger["train_flops"] + step * flops_per_update for step in STEPS}
        assert at[100] <= CAP
        parents[str(seed)] = {"train_flops": ledger["train_flops"], "lineage_at": at}
    data = {arm: fingerprints(mixture_sources(mix), "sft") for arm, (mix, _) in ARMS.items()}
    return {"flops_per_update": flops_per_update, "model_config": reference["model_config"],
            "parents": parents, "data": data, "arms": ARMS, "geometry": GEOMETRY,
            "eval_config": read(FINAL / "results/t-s1-75.json")["config"]}


def parameters(root, arm):
    mix, extra = ARMS[arm]
    print(mix, extra)


def verified_tail(root, plan, arm, seed, step, directory):
    tag = f"{arm}-s{seed}"
    meta = read(directory / f"nanochat/chatsft_checkpoints/{tag}/meta_{step:06}.json")
    parent = parent_meta(root, seed)["compute_ledger"]
    ledger = meta["compute_ledger"]
    last = ledger["stages"][-1]
    args = meta["user_config"]
    mix = ARMS["c" if arm == "t" else arm][0]
    assert meta["step"] == step and meta["model_config"] == plan["model_config"]
    assert ledger["stages"][:-1] == parent["stages"]
    assert last["parent"] == f"sft:double-s{seed}:{PARENT_STEP}" and last["mixture"] == mix
    assert last["data"]["sft"] == plan["data"]["c" if arm == "t" else arm] and last["tokens"] == POS * step
    assert last["flops"] == float(step * plan["flops_per_update"])
    assert math.isclose(ledger["train_flops"], parent["train_flops"] + last["flops"], rel_tol=1e-14)
    assert ledger["train_flops"] <= CAP
    assert (meta["batch_size"], meta["device_batch_size"], meta["max_seq_len"]) == GEOMETRY.get(arm, (512, 32, 192))
    assert (args["init_lr_frac"], args["num_iterations"], args["stop_after"], args["load_optimizer"]) == (0.4, 150, 100, 0)
    assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    return ledger, meta["consumed_assistant_targets"]


def collect(root):
    plan = read(root / "preflight.json")
    groups, rows, missing = {}, {}, {}
    for arm in ("t", *ARMS):
        directory = FINAL if arm == "t" else root
        for step in STEPS:
            runs = []
            for seed in SEEDS:
                stem = directory / f"results/{arm}-s{seed}-{step}"
                if not stem.with_suffix(".predictions.jsonl").exists():
                    continue
                ledger, counts = verified_tail(root, plan, arm, seed, step, directory)
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    plan["eval_config"], ledger["train_flops"])
                assert result[0]["model"] == f"sft:{arm}-s{seed}:{step}"
                calls = read(stem.with_suffix(".calls.json"))
                total = sum(counts.values())
                rows[f"{arm}/{seed}/{step}"] = {
                    "score": 100 * result[0]["summary"]["final_score"],
                    "subsets": {k: 100 * result[0]["summary"]["subsets"][k]["accuracy"] for k in SUBSETS},
                    "flops": ledger["train_flops"],
                    "target_share": {k: v / total for k, v in sorted(counts.items())},
                    "arith_items_with_calls": sum(calls[k]["calls"] > 0 for k in result[1]["math/arithmetic"]),
                }
                runs.append(result)
            if len(runs) == 3:
                groups[(arm, step)] = runs
            else:
                missing[f"{arm}/{step}"] = len(runs)
    summary = {}
    for (arm, step), runs in groups.items():
        entry = run_stats(runs)
        for control in ("c", "t"):
            if arm != control and (control, step) in groups:
                entry[f"vs_{control}"] = compare(runs, groups[(control, step)])
        summary[f"{arm}/{step}"] = entry
    selections = {p.stem: read(p) for p in sorted((root / "selection").glob("*.json"))}
    return {"summary": summary, "rows": rows, "missing": missing, "selections": selections}


def pct(x):
    return f"{x:.2f}%"


def ci(pair):
    return f"[{pair[0]:+.2f}, {pair[1]:+.2f}]"


def markdown(root):
    data = collect(root)
    plan = read(root / "preflight.json")
    lines = ["## Checkpoint scores", "",
             "| Arm | SFT seed | Tail update | Score | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
             "Arithmetic items with calls | Total FLOPs | MBPP target share | Short-GSM8K target share |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, row in data["rows"].items():
        arm, seed, step = key.split("/")
        s = row["subsets"]
        share = row["target_share"]
        lines.append(f"| {NAMES[arm]} | {seed} | {step} | {pct(row['score'])} | "
                     + " | ".join(pct(s[k]) for k in SUBSETS)
                     + f" | {row['arith_items_with_calls']} | {row['flops']:.6e} | {100 * share.get('mbpp', 0):.2f}% | "
                     f"{100 * share.get('gsm8k_short', 0):.2f}% |")
    lines += ["", "## Three-seed means and paired differences", "",
              "Differences are in percentage points. Item intervals use 20,000 stratified resamples with equal "
              "subset weight. Seed intervals are paired t intervals with two degrees of freedom.", "",
              "| Arm | Tail update | Mean score | Seed SD | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
              "Δ vs control rerun | Item 95% CI | Seed 95% CI | Δ vs historical | Item 95% CI |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|"]
    for key, entry in data["summary"].items():
        arm, step = key.split("/")
        c, t = entry.get("vs_c"), entry.get("vs_t")
        lines.append(f"| {NAMES[arm]} | {step} | {pct(entry['mean_pct'])} | {entry['seed_sd_pp']:.2f} | "
                     + " | ".join(pct(entry["means"][k]) for k in SUBSETS) + " | "
                     + (f"{c['mean_pp']:+.2f} | {ci(c['item_ci_pp'])} | {ci(c['seed_ci_pp'])}" if c else "— | — | —")
                     + " | " + (f"{t['mean_pp']:+.2f} | {ci(t['item_ci_pp'])}" if t else "— | —") + " |")
    if data["missing"]:
        lines += ["", "Incomplete groups (completed seeds): "
                  + ", ".join(f"{k} ({v}/3)" for k, v in data["missing"].items()) + "."]
    lines += ["", "## Selection receipts", "", "```json", json.dumps(data["selections"], indent=1), "```", "",
              "Lineage FLOPs by parent: " + "; ".join(
                  f"seed {s}: " + ", ".join(f"{k} → {v:.6e}" for k, v in p["lineage_at"].items())
                  for s, p in plan["parents"].items())]
    print("\n".join(lines))


if __name__ == "__main__":
    action, root, *args = sys.argv[1:]
    root = Path(root)
    if action == "parameters":
        parameters(root, *args)
    elif action == "markdown":
        markdown(root)
    else:
        print(json.dumps({"preflight": preflight, "collect": collect}[action](root, *args), indent=2))
