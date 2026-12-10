"""Verify exact W2 ledgers and summarize matched official validation receipts."""

import json
from math import isclose
from pathlib import Path
import statistics
import sys

from combo_reference import SUBSETS, compare, evaluation, read, run_stats

SEEDS = (1, 2, 42, 3, 4, 5)
STEPS = (25, 50, 75, 100)
PARENT_STEP = 1416
CAP = 3_000_000_000_000_000_000
ARMS = {
    "stacked": "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1",
    "parent-gsm24": "gsm8k:24,mbpp:16,tinygsm:2,metamathqa:0.513",
}
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"


def preflight(root, final, inputs):
    import torch

    from nanochat.datapipe import read_manifest, sha256_file, source_root
    from nanochat.gpt import GPT, GPTConfig
    from tasks.registry import mixture_sources
    from trainer import adapted_source

    adapted_source(Path("scripts/chat_sft.py"))
    reference = read(final / "preflight.json")
    base = read(root / "nanochat/base_checkpoints/d14/meta_004737.json")
    ledger, config = base["compute_ledger"], base["model_config"]
    assert config == reference["model_config"] and ledger == reference["base_ledger"]
    assert base["step"] == reference["base_step"] == 4737
    base_hash = sha256_file(root / "nanochat/base_checkpoints/d14/model_004737.pt")
    assert base_hash == "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e"
    with torch.device("meta"):
        per_position = int(GPT(GPTConfig(**config)).estimate_flops())
    stage, = ledger["stages"]
    inherited = per_position * stage["tokens"]
    assert stage["data"]["pretrain"] == read(inputs)["pretrain"]
    assert stage["flops"] == ledger["train_flops"] == float(inherited)
    assert 256 * 384 == 192 * 512 == 98_304 and 256 * 24 == 192 * 32
    per_update = per_position * 98_304
    assert per_update == reference["flops_per_update"]
    exact = {step: inherited + (PARENT_STEP + step) * per_update for step in (0, *STEPS)}
    assert exact[100] == reference["max_lineage_flops_exact"] <= CAP
    data, content = {}, {}
    for source in mixture_sources(ARMS["stacked"]):
        manifest = read_manifest(source, "sft")
        source_path = Path(source_root(source, "sft"))
        content[source] = {}
        for filename in ("train.jsonl", "val.jsonl"):
            expected = next(item["content_sha256"] for item in manifest["outputs"] if item["file"] == filename)
            assert sha256_file(source_path / filename) == expected, (source, filename)
            content[source][filename] = expected
        assert manifest.get("data_flops", 0) == 0
        data[source] = manifest["fingerprint"]
    assert data == reference["data"]["parent"]
    assert {name: data[name] for name in mixture_sources(TAIL_MIX)} == reference["data"]["tail"]
    return {"base_ledger": ledger, "base_flops": inherited, "base_sha256": base_hash, "model_config": config,
            "data": reference["data"], "data_sha256": content, "flops_per_position": per_position,
            "flops_per_update": per_update, "exact_flops": exact,
            "eval_config": read(final / "results/t-s1-75.json")["config"]}


def checkpoint(root, plan, arm, seed, tail_step):
    is_tail = tail_step != 0
    tag = f"{arm}-s{seed}-{'tail' if is_tail else 'parent'}"
    step = tail_step if is_tail else PARENT_STEP
    meta = read(root / f"nanochat/chatsft_checkpoints/{tag}/meta_{step:06}.json")
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    args = meta["user_config"]
    assert meta["step"] == stage["step"] == step and meta["model_config"] == plan["model_config"]
    if is_tail:
        inherited = checkpoint(root, plan, arm, seed, 0)["compute_ledger"]
        parent = f"sft:{arm}-s{seed}-parent:{PARENT_STEP}"
        mix, shape, horizon, stop, lr = TAIL_MIX, (192, 32, 512), 150, 100, 0.4
        assert [args[key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    else:
        inherited, parent = plan["base_ledger"], "base:d14:4737"
        mix, shape, horizon, stop, lr = ARMS[arm], (256, 24, 384), PARENT_STEP, PARENT_STEP, 0.8
    assert ledger["stages"][:-1] == inherited["stages"] and stage["stage"] == "sft"
    assert (stage["model_tag"], stage["parent"], stage["mixture"]) == (tag, parent, mix)
    assert stage["data"]["sft"] == plan["data"]["tail" if is_tail else "parent"]
    assert stage["tokens"] == step * 98_304 and stage["flops"] == float(step * plan["flops_per_update"])
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == shape
    assert meta["total_batch_size"] == 98_304
    assert (args["num_iterations"], args["load_optimizer"], args["warmdown_ratio"]) == (horizon, 0, 0.5)
    assert (args["init_lr_frac"], args["stop_after"]) == (lr, stop)
    assert ledger["train_flops"] == inherited["train_flops"] + stage["flops"]
    expected = plan["exact_flops"][str(tail_step)]
    assert max(ledger["train_flops"], expected) <= CAP
    assert isclose(ledger["train_flops"], expected, rel_tol=0, abs_tol=512)
    strict = read(root / "results" / tag / "rank-0.json")
    assert strict["mode"] == "deterministic" and strict["deterministic"] and not strict["deterministic_warn_only"]
    assert strict["math_sdp"] and not any(strict[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    assert strict["world_size"] == 1 and strict["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    counts = meta["consumed_assistant_targets"]
    assert set(counts) == set(stage["data"]["sft"]) and 0 < sum(counts.values()) <= stage["tokens"]
    if seed == 42 and tail_step in (0, 100):
        dry = read(root / "loader.json")["tail" if is_tail else arm][0]
        assert counts == {name: row["assistant_targets"] for name, row in dry["by_source"].items()}
    return meta


def verified(root, plan, arm, seed, step):
    checkpoint(root, plan, arm, seed, step)
    tag = f"{arm}-s{seed}-{'tail' if step else 'parent'}"
    model_step = step or PARENT_STEP
    stem = root / "results" / f"{tag}-{model_step}"
    result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                        plan["eval_config"], plan["exact_flops"][str(step)])
    assert result[0]["model"] == f"sft:{tag}:{model_step}"
    calls = read(stem.with_suffix(".calls.json"))
    arith = result[1]["math/arithmetic"]
    assert calls.keys() == arith.keys() | result[1]["math/gsm8k_easy"].keys()
    returned = {key for key in arith if calls[key]["returned"] > 0}
    return result, {
        "returns": len(returned),
        "correct_with_return": sum(arith[key] for key in returned),
        "multiple": sum(calls[key]["calls"] > 1 for key in arith),
        "no_attempt": sum(not calls[key]["markers"] for key in arith),
        "correct": sum(arith.values()),
    }


def parent_gate(root, plan):
    control, treatment = ARMS
    deltas = []
    for seed in SEEDS:
        _, a = verified(root, plan, control, seed, 0)
        _, b = verified(root, plan, treatment, seed, 0)
        deltas.append({key: b[key] - a[key] for key in a})
    means = {key: statistics.mean(row[key] for row in deltas) for key in deltas[0]}
    passed = means["returns"] >= 20 and means["correct"] >= 10
    return {"passed": passed, "reason": "thresholds met" if passed else "parent thresholds not met",
            "mean_deltas_out_of_200": means, "per_seed_deltas": dict(zip(SEEDS, deltas))}


def gate_receipt(root, plan, path):
    required = (".done", ".json", ".predictions.jsonl", ".calls.json")
    missing = []
    for arm in ARMS:
        for seed in SEEDS:
            stem = root / "results" / f"{arm}-s{seed}-parent-{PARENT_STEP}"
            missing.extend(str(stem.with_suffix(suffix)) for suffix in required
                           if not stem.with_suffix(suffix).is_file())
    if missing:
        result = {"passed": False, "reason": "missing parent evaluation", "missing": missing}
    else:
        try:
            result = parent_gate(root, plan)
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            result = {"passed": False, "reason": "parent evidence failed verification",
                      "detail": f"{type(exc).__name__}: {exc}"}
    text = json.dumps(result, indent=2)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)
    print(text)
    return result["passed"]


def collect(root, plan):
    groups = {}
    print("# W46 paired validation evidence\n")
    print("| Arm | Seed | Endpoint | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | No attempt / 200 | Returns / 200 | Correct with return | Multiple / 200 |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        for seed in SEEDS:
            for step in (0, *STEPS):
                tag = f"{arm}-s{seed}-{'tail' if step else 'parent'}"
                if not (root / "results" / f"{tag}-{step or PARENT_STEP}.done").is_file():
                    continue
                result, diag = verified(root, plan, arm, seed, step)
                groups[arm, step, seed] = result
                summary = result[0]["summary"]
                values = [f"{summary['final_score']:.2%}",
                          *(f"{summary['subsets'][name]['accuracy']:.2%}" for name in SUBSETS),
                          *(str(diag[key]) for key in ("no_attempt", "returns", "correct_with_return", "multiple"))]
                print(f"| {arm} | {seed} | {step or 'parent'} | " + " | ".join(values) + " |")

    control, treatment = ARMS
    for label, seeds in (("Primary seed trio", SEEDS[:3]), ("Replication seed trio", SEEDS[3:])):
        print(f"\n## {label}\n")
        peaks = {arm: [] for arm in ARMS}
        for step in (0, *STEPS):
            if not all((arm, step, seed) in groups for arm in ARMS for seed in seeds):
                print(f"- {step or 'Parent'} pending.")
                continue
            a, b = [[groups[arm, step, seed] for seed in seeds] for arm in ARMS]
            baseline, candidate = run_stats(a), run_stats(b)
            paired = compare(b, a)
            diffs = ", ".join(
                f"{subset}: {candidate['means'][subset] - baseline['means'][subset]:+.2f} pp" for subset in SUBSETS
            )
            arith_sd = [statistics.stdev(100 * run[0]["summary"]["subsets"]["math/arithmetic"]["accuracy"]
                                         for run in arm_runs) for arm_runs in (b, a)]
            print(f"- {step or 'Parent'}: {candidate['mean_pct']:.2f}% vs {baseline['mean_pct']:.2f}%, "
                  f"{paired['mean_pp']:+.2f} pp. Item 95% interval {paired['item_ci_pp']}, "
                  f"seed 95% interval {paired['seed_ci_pp']}. Subset deltas {diffs}. "
                  f"Arithmetic seed SD {arith_sd[0]:.2f} vs {arith_sd[1]:.2f} pp.")
            if step:
                peaks[control].append((baseline["mean_pct"], step))
                peaks[treatment].append((candidate["mean_pct"], step))
        for arm, entries in peaks.items():
            if len(entries) == len(STEPS):
                score, step = max(entries)
                print(f"- Validation-selected {arm} recipe peak: {score:.2f}% at tail {step}.")
    print("\n## Six-seed means\n")
    for step in (0, *STEPS):
        if not all((arm, step, seed) in groups for arm in ARMS for seed in SEEDS):
            continue
        a, b = [run_stats([groups[arm, step, seed] for seed in SEEDS]) for arm in ARMS]
        values = ", ".join(f"{k}: {b['means'][k] - a['means'][k]:+.2f} pp" for k in SUBSETS)
        print(f"- {step or 'Parent'}: {b['mean_pct']:.2f}% vs {a['mean_pct']:.2f}%. {values}.")


if __name__ == "__main__":
    action, directory, *args = sys.argv[1:]
    root = Path(directory)
    if action == "preflight":
        print(json.dumps(preflight(root, *map(Path, args)), indent=2))
    elif action == "parameters":
        print(SEEDS[int(args[0])], TAIL_MIX, *ARMS, *ARMS.values())
    else:
        plan = read(root / "preflight.json")
        if action == "checkpoint":
            arm, seed, step = args
            checkpoint(root, plan, arm, int(seed), int(step))
        elif action == "gate":
            result = parent_gate(root, plan)
            print(json.dumps(result, indent=2))
            sys.exit(0 if result["passed"] else 1)
        elif action == "gate-receipt":
            sys.exit(0 if gate_receipt(root, plan, Path(args[0])) else 3)
        elif action == "collect":
            collect(root, plan)
        else:
            raise ValueError(action)
