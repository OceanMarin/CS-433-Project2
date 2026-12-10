"""Reuse W28 ledger and score verification for the W36c arms."""

import json
from pathlib import Path
import sys

import w28_reference as w28
from combo_reference import SEEDS, STEPS, compare, evaluation, read, run_stats


def preflight(root, final, previous_parent, previous_tail):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from parity_trainer import selection
    from tasks import registry
    from trainer import adapted_source
    import runpy

    adapted_source(Path("scripts/chat_sft.py"))
    plan = read(previous_parent / "preflight.json")
    reference = read(final / "preflight.json")
    base = read(root / "nanochat/base_checkpoints/d14/meta_004737.json")
    ledger = base["compute_ledger"]
    config = base["model_config"]
    assert base["step"] == reference["base_step"] == 4737
    assert config == plan["model_config"] == reference["model_config"]
    assert ledger == plan["base_ledger"] == reference["base_ledger"]
    with torch.device("meta"):
        per_position = int(GPT(GPTConfig(**config)).estimate_flops())
    stage, = ledger["stages"]
    base_flops = per_position * stage["tokens"]
    assert ledger["train_flops"] == float(base_flops)
    per_update = per_position * w28.POSITIONS
    assert per_update == plan["flops_per_update"] == reference["flops_per_update"]
    exact = {str(step): base_flops + (w28.PARENT_STEP + step) * per_update for step in (0, *STEPS)}
    assert exact == plan["exact_flops"] and exact["100"] <= w28.CAP
    data = {kind: fingerprints(registry.mixture_sources(mix), "sft")
            for kind, mix in (("parent", w28.BASE_MIX), ("tail", w28.TAIL_MIX))}
    assert data == plan["data"]
    assert plan["eval_config"] == read(final / "results/t-s1-75.json")["config"]
    train, _ = registry.build_task("gsm8k")
    indices = selection(train)
    digest = runpy.run_path(str(root / "runner/w20-trainer.py"))["digest"](indices)
    selected = {"rows": len(indices), "original": len(train), "sha256": digest}
    assert selected == read(previous_tail / "preflight.json")["parity_selection"]
    return {"base_ledger": ledger, "model_config": config, "data": data,
            "flops_per_update": per_update, "exact_flops": exact, "selection": selected,
            "eval_config": plan["eval_config"]}


def gate(previous):
    plan = read(previous / "preflight.json")
    runs = {"c": [], "parity": []}
    missing = []
    for arm in runs:
        for seed in SEEDS:
            tag = f"{arm}-s{seed}"
            stem = previous / f"results/{tag}-75"
            paths = [stem.with_suffix(suffix) for suffix in (".json", ".predictions.jsonl", ".calls.json")]
            if not all(path.is_file() for path in paths):
                missing.append(tag)
                continue
            parent = read(previous / f"nanochat/chatsft_checkpoints/double-s{seed}/meta_001416.json")["compute_ledger"]
            meta = read(previous / f"nanochat/chatsft_checkpoints/{tag}/meta_000075.json")
            ledger = meta["compute_ledger"]
            assert ledger["stages"][:-1] == parent["stages"]
            assert ledger["train_flops"] == parent["train_flops"] + 75 * plan["flops_per_update"]
            if arm == "parity":
                assert read(previous / f"selection/{tag}-parity.json") == plan["parity_selection"]
            result = evaluation(paths[0], paths[1], plan["eval_config"], ledger["train_flops"])
            assert result[0]["model"] == f"sft:{tag}:75"
            runs[arm].append(result)
    arms = ["control", "boundary"]
    result = {"arms": arms, "missing": missing, "checkpoint": 75,
              "source_retry_job": (previous / "parity-retry-job-id").read_text().strip()}
    if not missing:
        paired = compare(runs["parity"], runs["c"])
        result.update(control_pct=run_stats(runs["c"])["mean_pct"],
                      parity_pct=run_stats(runs["parity"])["mean_pct"], paired=paired)
        if paired["mean_pp"] > 0:
            arms.append("combined")
    return result


def verify_selection(root, plan, arm, tag):
    if arm == "combined":
        assert read(root / f"selection/{tag}-parity.json") == plan["selection"]


def configure(root):
    arms = read(root / "gate.json")["arms"]
    w28.ARMS = dict.fromkeys(arms, (w28.BASE_MIX, 2220, 192, 32, 512))
    w28.verified_parent = verified_parent
    return arms


def verified_parent(root, plan, arm, seed):
    tag = f"{arm}-parent-s{seed}"
    verify_selection(root, plan, arm, tag)
    return w28.checkpoint(root, plan, tag, w28.PARENT_STEP, *w28.ARMS[arm],
                          plan["base_ledger"], "base:d14:4737", "parent")


def verified_tail(root, plan, arm, seed, step):
    parent = verified_parent(root, plan, arm, seed)
    tag = f"{arm}-s{seed}"
    verify_selection(root, plan, arm, tag)
    w28.checkpoint(root, plan, tag, step, w28.TAIL_MIX, 150, 192, 32, 512, parent["compute_ledger"],
                   f"sft:{arm}-parent-s{seed}:{w28.PARENT_STEP}", "tail")


if __name__ == "__main__":
    action, directory, *args = sys.argv[1:]
    root = Path(directory)
    if action == "preflight":
        print(json.dumps(preflight(root, *map(Path, args)), indent=2))
    elif action == "gate":
        print(json.dumps(gate(Path(args[0])), indent=2))
    else:
        arms = configure(root)
        plan = read(root / "preflight.json")
        if action == "last-index":
            print(len(arms) * len(SEEDS) - 1)
        elif action == "parameters":
            w28.parameters(int(args[0]))
        elif action == "parent":
            verified_parent(root, plan, args[0], int(args[1]))
        elif action == "tail":
            verified_tail(root, plan, args[0], int(args[1]), int(args[2]))
        elif action == "markdown":
            for arm in arms:
                for seed in SEEDS:
                    if (root / f"results/{arm}-s{seed}.done").is_file():
                        for step in STEPS:
                            verified_tail(root, plan, arm, seed, step)
            w28.markdown(root)
        else:
            raise ValueError(action)
