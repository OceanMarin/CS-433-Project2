"""Verify W37 receipts and render two matched comparisons."""
from collections import Counter
import json
from pathlib import Path
import sys

from combo_reference import SEEDS, STEPS, SUBSETS, compare, evaluation, read, run_stats

CAP = 3_000_000_000_000_000_000
PARENT = 1416
POSITIONS = 98_304
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
PAIRS = (("tail-control", "tail-sl384"), ("base-control", "base-code50"))
BASE_MIXES = {
    "base-control": "fineweb:0.2,finemath_fullbudget:0.4,codeparrot_fullbudget:0.4",
    "base-code50": "fineweb:0.1,finemath_fullbudget:0.4,codeparrot_fullbudget:0.5",
}


def base_checkpoint(path, plan, mix):
    meta = read(path / "meta_004737.json")
    assert (path / "model_004737.pt").stat().st_size > 0
    ledger = meta["compute_ledger"]
    stage, = ledger["stages"]
    assert meta["step"] == stage["step"] == 4737 and meta["model_config"] == plan["model_config"]
    assert (meta["batch_size"], meta["device_batch_size"], meta["max_seq_len"]) == (512, 32, 1024)
    assert stage["stage"] == "base_train" and stage["model_tag"] == "d14"
    assert stage["init_from"] is None and meta["user_config"]["warmdown_ratio"] == 0.25
    weights = {key: float(value) for key, value in (entry.split(":") for entry in mix.split(","))}
    assert stage["mixture"] == weights and stage["data"]["pretrain"] == plan["pretrain_data"]
    assert stage["tokens"] == 4737 * 512 * 1024
    assert stage["flops"] == ledger["train_flops"] == float(plan["base_flops"])
    return ledger


def check_sft(path, plan, inherited, tag, step, parent, kind, seq):
    meta = read(path / f"meta_{step:06}.json")
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    args = meta["user_config"]
    mix, horizon, lr, stop = (PARENT_MIX, plan.get("parent_horizon", 2220), 0.8, PARENT) if kind == "parent" else (TAIL_MIX, 150, 0.4, 100)
    assert meta["step"] == stage["step"] == step and meta["model_config"] == plan["model_config"]
    assert ledger["stages"][:-1] == inherited["stages"] and stage["stage"] == "sft"
    assert (stage["model_tag"], stage["parent"], stage["mixture"]) == (tag, parent, mix)
    assert stage["data"]["sft"] == plan[kind + "_data"]
    assert stage["tokens"] == POSITIONS * step and stage["flops"] == float(step * plan["flops_per_update"])
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (seq, 6144 // seq, POSITIONS // seq)
    assert meta["total_batch_size"] == POSITIONS
    assert (args["num_iterations"], args["load_optimizer"], args["warmdown_ratio"]) == (horizon, 0, 0.5)
    assert (args["init_lr_frac"], args["stop_after"]) == (lr, stop)
    if kind == "tail":
        assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    updates = step if kind == "parent" else PARENT + step
    exact = plan["base_flops"] + updates * plan["flops_per_update"]
    assert ledger["train_flops"] == float(exact) and exact <= CAP
    counts = meta["consumed_assistant_targets"]
    assert set(counts) == set(plan[kind + "_data"]) and sum(counts.values()) <= stage["tokens"]
    return ledger, counts


def preflight(root, base, final, parent_root, parent_prefix, parent_seq, parent_horizon):
    import torch
    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from scripts.evaluate import OFFICIAL_CONFIG
    from tasks.registry import mixture_sources
    from trainer import adapted_source

    parent_seq, parent_horizon = int(parent_seq), int(parent_horizon)
    assert (parent_prefix, parent_seq, parent_horizon) in (
        ("double", 192, 2220), ("stacked-parent", 256, 1416),
    )
    meta = read(base / "meta_004737.json")
    with torch.device("meta"):
        per_position = int(GPT(GPTConfig(**meta["model_config"])).estimate_flops())
    w2 = read(base.parents[3] / "inputs.json")
    plan = {
        "model_config": meta["model_config"], "pretrain_data": w2["pretrain"],
        "base_flops": per_position * 4737 * 512 * 1024, "flops_per_update": per_position * POSITIONS,
        "parent_data": fingerprints(mixture_sources(PARENT_MIX), "sft"),
        "tail_data": fingerprints(mixture_sources(TAIL_MIX), "sft"),
        "eval_config": OFFICIAL_CONFIG,
        "parent_prefix": parent_prefix, "parent_seq": parent_seq, "parent_horizon": parent_horizon,
    }
    assert plan["parent_data"] == w2["sft"]
    assert plan["tail_data"] == {key: w2["sft"][key] for key in ("gsm8k", "mbpp", "tinygsm")}
    assert plan["eval_config"] == read(final / "results/t-s1-75.json")["config"]
    assert plan["base_flops"] + (PARENT + 100) * plan["flops_per_update"] <= CAP
    adapted_source(Path("scripts/chat_sft.py"))
    inherited = base_checkpoint(base, plan, BASE_MIXES["base-control"])
    for seed in SEEDS:
        parent_tag = f"{parent_prefix}-s{seed}"
        parent, _ = check_sft(parent_root / "nanochat/chatsft_checkpoints" / parent_tag, plan, inherited,
                              parent_tag, PARENT, "base:d14:4737", "parent", parent_seq)
        tag = f"stacked-s{seed}" if parent_prefix == "stacked-parent" else f"t-s{seed}"
        tail, _ = check_sft(parent_root / "nanochat/chatsft_checkpoints" / tag, plan, parent,
                            tag, 75, f"sft:{parent_tag}:{PARENT}", "tail", 192)
        stem = parent_root / "results" / f"{tag}-75"
        evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                   OFFICIAL_CONFIG, tail["train_flops"])
    plan["frozen_base_ledger"] = inherited
    return plan


def strict_receipt(path):
    env = read(path / "rank-0.json")
    assert env["mode"] == "deterministic" and env["deterministic"] and not env["deterministic_warn_only"]
    assert env["math_sdp"] and not any(env[key] for key in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    assert env["world_size"] == 1 and "L40S" in env["gpu"]
    assert env["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    return tuple(env[key] for key in ("gpu", "torch", "torch_git", "cuda", "packages"))


def diagnostics(root):
    failures = Counter()
    categories = ("pass", "format", "function_name", "signature", "syntax", "probable_truncation",
                  "runtime", "wrong_answer", "at_cap")
    with (root / "replay.jsonl").open() as handle:
        for row in map(json.loads, handle):
            failures[row["cohort"], row["tail"], row["category"]] += 1
            failures[row["cohort"], row["tail"], "at_cap"] += row["at_cap"]
    for (cohort, step) in sorted({(cohort, step) for cohort, step, _ in failures}):
        print(cohort, step, *(failures[cohort, step, category] for category in categories))
    print((root / "census.jsonl").read_text())


def markdown(root):
    plan = read(root / "preflight.json")
    groups, details, pending, runtimes = {}, [], [], []
    pairs = PAIRS[:1] if plan.get("parent_prefix") == "stacked-parent" else PAIRS
    for pair in pairs:
        for arm in pair:
            for seed in SEEDS:
                directory = root / arm / f"s{seed}"
                if not (directory / "done").is_file():
                    pending.append(f"{arm}/s{seed}")
                    continue
                pretrain = plan["frozen_base_ledger"]
                if arm in BASE_MIXES:
                    pretrain = base_checkpoint(root / arm / "nanochat/base_checkpoints/d14",
                                               plan, BASE_MIXES[arm])
                    runtimes.append(strict_receipt(directory / "parent-environment"))
                runtimes.append(strict_receipt(directory / "tail-environment"))
                checkpoints = directory / "nanochat/chatsft_checkpoints"
                parent_tag = f"{plan.get('parent_prefix', 'double')}-s{seed}"
                tail_tag = f"t-s{seed}"
                parent, _ = check_sft(checkpoints / parent_tag, plan, pretrain, parent_tag,
                                      PARENT, "base:d14:4737", "parent", plan.get("parent_seq", 192))
                seq = 384 if arm == "tail-sl384" else 192
                for step in (25, *STEPS):
                    ledger, counts = check_sft(checkpoints / tail_tag, plan, parent, tail_tag, step,
                                               f"sft:{parent_tag}:{PARENT}", "tail", seq)
                    if step == 25:
                        continue
                    stem = directory / "results" / f"{tail_tag}-{step}"
                    result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                        plan["eval_config"], ledger["train_flops"])
                    assert result[0]["model"] == f"sft:{tail_tag}:{step}"
                    assert result[0]["budget"]["data_flops"] == 0
                    groups.setdefault((arm, step), []).append(result)
                    exact = plan["base_flops"] + (PARENT + step) * plan["flops_per_update"]
                    details.append((arm, seed, step, result[0]["summary"], counts, exact))
    assert all(environment == runtimes[0] for environment in runtimes)

    print("# W37 verified validation results\n")
    print("Pending lineages — " + (", ".join(pending) if pending else "none") + ".\n")
    print("Tail 75 is primary. Item intervals use paired subset-stratified bootstraps over validation IDs. "
          "Seed intervals use paired t intervals over seeds 1, 2 and 42.\n")
    print("| Arm | Tail | Overall | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
          "Δ overall (pp) | Item 95% CI | Seed 95% CI |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    means = {}
    for control, treated in pairs:
        for arm in (control, treated):
            for step in STEPS:
                runs = groups.get((arm, step), [])
                if len(runs) != len(SEEDS):
                    continue
                stats = run_stats(runs)
                means[arm, step] = stats["mean_pct"]
                paired = ["—", "—", "—"]
                controls = groups.get((control, step), [])
                if arm == treated and len(controls) == len(SEEDS):
                    change = compare(runs, controls)
                    paired = [f"{change['mean_pp']:+.2f}"]
                    for key in ("item_ci_pp", "seed_ci_pp"):
                        lo, hi = change[key]
                        paired.append(f"[{lo:+.2f}, {hi:+.2f}]")
                subset = [f"{stats['means'][key]:.2f}%" for key in SUBSETS]
                print(f"| {arm} | {step} | {stats['mean_pct']:.2f}% | {stats['seed_sd_pp']:.2f} | "
                      + " | ".join(subset + paired) + " |")
    print("\n## Validation-selected peaks\n")
    for arm in (arm for pair in pairs for arm in pair):
        if all((arm, step) in means for step in STEPS):
            step = max(STEPS, key=lambda value: means[arm, value])
            print(f"- {arm}, best fixed checkpoint at tail {step}, {means[arm, step]:.2f}%.")
    if details:
        arm, seed, step, summary, _, _ = max(details, key=lambda row: row[3]["final_score"])
        print(f"- Best collected individual checkpoint is {arm}, seed {seed}, tail {step}, {summary['final_score']:.2%}.")
    print("\n## Individual scores and MBPP exposure\n")
    print("| Arm | Seed | Tail | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
          "MBPP target positions | Share | Exact FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, seed, step, summary, counts, exact in details:
        subset = " | ".join(f"{summary['subsets'][key]['accuracy']:.2%}" for key in SUBSETS)
        targets = counts["mbpp"]
        print(f"| {arm} | {seed} | {step} | {summary['final_score']:.2%} | {subset} | "
              f"{targets:,} | {targets / sum(counts.values()):.2%} | {exact:,} |")


if __name__ == "__main__":
    action, directory, *options = sys.argv[1:]
    root = Path(directory)
    if action == "preflight":
        print(json.dumps(preflight(root, *(Path(path) for path in options[:3]), *options[3:]), indent=2))
    elif action == "base":
        arm, mix = options
        assert mix == BASE_MIXES[arm]
        base_checkpoint(root / arm / "nanochat/base_checkpoints/d14", read(root / "preflight.json"), mix)
    elif action == "markdown":
        markdown(root)
    elif action == "diagnostics":
        diagnostics(root)
    else:
        raise ValueError(action)
