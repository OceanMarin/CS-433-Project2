"""Check the fixed W2 lineage and report matched official validation scores."""

import json
import sys
from collections import Counter
from pathlib import Path

from combo_reference import SEEDS, STEPS, SUBSETS, compare, evaluation, read, run_stats


CAP = 3_000_000_000_000_000_000
POSITIONS = 98_304
PARENT_STEP = 1416
BASE_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
# Mixture, schedule horizon, sequence length, device batch, optimizer batch.
ARMS = {
    "control": (BASE_MIX, 2220, 192, 32, 512),
    "rebalance": ("gsm8k:72,mbpp:192,tinygsm:3,metamathqa:3", 2220, 192, 32, 512),
    "horizon": (BASE_MIX, 1416, 192, 32, 512),
    "sl256": (BASE_MIX, 2220, 256, 24, 384),
}


def preflight(root, final):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import get_tokenizer
    from parent_rows import select_rows
    from tasks import registry
    from trainer import adapted_source

    adapted_source(Path("scripts/chat_sft.py"))
    reference = read(final / "preflight.json")
    base = read(root / "nanochat/base_checkpoints/d14/meta_004737.json")
    ledger = base["compute_ledger"]
    config = base["model_config"]
    assert config == reference["model_config"] and ledger == reference["base_ledger"]
    assert base["step"] == reference["base_step"] == 4737
    with torch.device("meta"):
        flops_per_position = int(GPT(GPTConfig(**config)).estimate_flops())
    stage, = ledger["stages"]
    base_flops = flops_per_position * stage["tokens"]
    assert ledger["train_flops"] == float(base_flops)
    for _, _, seq, micro, batch in ARMS.values():
        assert seq * batch == POSITIONS and seq * micro == 6144
        assert batch % micro == 0 and seq <= config["sequence_len"]
    per_update = flops_per_position * POSITIONS
    assert per_update == reference["flops_per_update"]
    at = {step: base_flops + (PARENT_STEP + step) * per_update for step in (0, *STEPS)}
    assert at[100] == reference["max_lineage_flops_exact"] <= CAP
    data = {kind: fingerprints(registry.mixture_sources(mix), "sft")
            for kind, mix in (("parent", BASE_MIX), ("tail", TAIL_MIX))}
    assert data == {kind: reference["data"][kind] for kind in data}
    selections = {}
    registry.build_task = select_rows(registry.build_task, selections)
    train, _, description = registry.build_sft_mixture(ARMS["rebalance"][0])
    tokenizer = get_tokenizer()
    # Bound the epoch length before packing. The loader can bypass at most
    # 100 buffered rows from the first epoch and prefetches one microbatch.
    _, _, seq, micro, batch = ARMS["rebalance"]
    capacity = (PARENT_STEP * batch + micro + 100) * (seq + 1)
    rendered = 0
    for task, repeats in Counter(train.tasks).items():
        for index in range(len(task)):
            ids, _ = tokenizer.render_conversation(task[index], max_tokens=seq + 1)
            rendered += repeats * len(ids)
            if rendered > capacity:
                break
        if rendered > capacity:
            break
    assert rendered > capacity, "Rebalanced mixture can exhaust before the parent update cap"
    return {"base_ledger": ledger, "model_config": config, "data": data,
            "flops_per_update": per_update, "exact_flops": at, "selection": selections,
            "rebalance_rows": len(train), "rebalance_description": description,
            "rebalance_rendered_lower_bound": rendered, "rebalance_required_capacity": capacity,
            "eval_config": read(final / "results/t-s1-75.json")["config"]}


def parameters(index):
    arm = tuple(ARMS)[index % len(ARMS)]
    seed = SEEDS[index // len(ARMS)]
    print(arm, seed, *ARMS[arm])


def checkpoint(root, plan, tag, step, mix, horizon, seq, micro, batch, inherited, parent, kind):
    path = root / "nanochat/chatsft_checkpoints" / tag / f"meta_{step:06}.json"
    meta = read(path)
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    args = meta["user_config"]
    assert meta["step"] == stage["step"] == step and meta["model_config"] == plan["model_config"]
    assert ledger["stages"][:-1] == inherited["stages"] and stage["stage"] == "sft"
    assert (stage["model_tag"], stage["parent"], stage["mixture"]) == (tag, parent, mix)
    assert stage["data"]["sft"] == plan["data"][kind]
    assert stage["tokens"] == step * POSITIONS and stage["flops"] == float(step * plan["flops_per_update"])
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (seq, micro, batch)
    assert meta["total_batch_size"] == POSITIONS
    assert (args["num_iterations"], args["load_optimizer"], args["warmdown_ratio"]) == (horizon, 0, 0.5)
    if kind == "parent":
        assert (args["init_lr_frac"], args["stop_after"]) == (0.8, PARENT_STEP)
        exact = plan["exact_flops"]["0"]
    else:
        assert (args["init_lr_frac"], args["stop_after"]) == (0.4, 100)
        assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
        exact = plan["exact_flops"][str(step)]
    assert int(ledger["train_flops"]) == exact <= CAP
    assert ledger["train_flops"] == inherited["train_flops"] + stage["flops"]
    return meta


def verified_parent(root, plan, arm, seed):
    tag = f"{arm}-parent-s{seed}"
    if arm == "rebalance":
        assert read(root / "selection" / f"{tag}.json") == plan["selection"]
    return checkpoint(root, plan, tag, PARENT_STEP, *ARMS[arm], plan["base_ledger"], "base:d14:4737", "parent")


def markdown(root):
    plan = read(root / "preflight.json")
    groups, rows, parent_rows, pending = {}, [], [], []
    for arm in ARMS:
        for seed in SEEDS:
            tail = f"{arm}-s{seed}"
            if not (root / "results" / f"{tail}.done").is_file():
                pending.append(tail)
                continue
            meta = verified_parent(root, plan, arm, seed)
            counts = meta["consumed_assistant_targets"]
            parent_rows.append((arm, seed, counts))
            for step in STEPS:
                stem = root / "results" / f"{tail}-{step}"
                parent = f"sft:{arm}-parent-s{seed}:{PARENT_STEP}"
                tail_meta = checkpoint(root, plan, tail, step, TAIL_MIX, 150, 192, 32, 512,
                                       meta["compute_ledger"], parent, "tail")
                ledger = tail_meta["compute_ledger"]
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    plan["eval_config"], ledger["train_flops"])
                assert result[0]["model"] == f"sft:{tail}:{step}"
                assert result[0]["budget"]["data_flops"] == 0
                groups.setdefault((arm, step), []).append(result)
                rows.append((arm, seed, step, result[0]["summary"]))

    print("# W28 verified validation results\n")
    print("Pending lineages — " + (", ".join(pending) if pending else "none") + ".\n")
    print("## Three-seed recipe means\n")
    print("Tail 75 is the primary endpoint. Intervals are paired by SFT seed and by validation item. "
          "Item intervals use 20,000 subset-stratified resamples. Seed intervals use paired t intervals.\n")
    print("| Arm | Tail | Mean | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
          "Δ vs control (pp) | Item 95% CI (pp) | Seed 95% CI (pp) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    means = {}
    for (arm, step), runs in groups.items():
        if len(runs) != len(SEEDS):
            continue
        stats = run_stats(runs)
        means[arm, step] = stats["mean_pct"]
        control = groups.get(("control", step), [])
        delta = ["—", "—", "—"]
        if arm != "control" and len(control) == len(SEEDS):
            paired = compare(runs, control)
            delta = [f"{paired['mean_pp']:+.2f}"]
            for key in ("item_ci_pp", "seed_ci_pp"):
                lo, hi = paired[key]
                delta.append(f"[{lo:+.2f}, {hi:+.2f}]")
        subset_scores = [f"{stats['means'][key]:.2f}%" for key in SUBSETS]
        print(f"| {arm} | {step} | {stats['mean_pct']:.2f}% | {stats['seed_sd_pp']:.2f} | "
              + " | ".join(subset_scores + delta) + " |")

    print("\n## Validation-selected peaks\n")
    for arm in ARMS:
        if all((arm, step) in means for step in STEPS):
            best = max(STEPS, key=lambda step: means[arm, step])
            print(f"- {arm} — best fixed checkpoint by mean is tail {best} at {means[arm, best]:.2f}%.")
    if not pending:
        arm, seed, step, summary = max(rows, key=lambda row: row[3]["final_score"])
        print(f"- Best individual checkpoint across recipes is {arm}, seed {seed}, tail {step} "
              f"at {summary['final_score']:.2%}.")

    print("\n## Individual official scores and exact lineage FLOPs\n")
    print("| Arm | Seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, seed, step, record in rows:
        scores = " | ".join(f"{record['subsets'][k]['accuracy']:.2%}" for k in SUBSETS)
        print(f"| {arm} | {seed} | {step} | {record['final_score']:.2%} | {scores} | "
              f"{plan['exact_flops'][str(step)]:,} |")

    print("\n## Consumed parent assistant targets\n")
    print("| Arm | Seed | Total | GSM8K | MBPP | TinyGSM | MetaMathQA |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for arm, seed, counts in parent_rows:
        total = sum(counts.values())
        shares = " | ".join(f"{counts.get(k, 0) / total:.2%}" for k in ("gsm8k", "mbpp", "tinygsm", "metamathqa"))
        print(f"| {arm} | {seed} | {total:,} | {shares} |")
    print("\n## Complete-row selection receipt\n")
    print(f"```json\n{json.dumps(plan['selection'], indent=2)}\n```")


if __name__ == "__main__":
    action, directory, *args = sys.argv[1:]
    root = Path(directory)
    if action == "preflight":
        print(json.dumps(preflight(root, Path(args[0])), indent=2))
    elif action == "parameters":
        parameters(int(args[0]))
    elif action == "parent":
        arm, seed = args
        verified_parent(root, read(root / "preflight.json"), arm, int(seed))
    elif action == "markdown":
        markdown(root)
    else:
        raise ValueError(f"Unknown action {action}")
