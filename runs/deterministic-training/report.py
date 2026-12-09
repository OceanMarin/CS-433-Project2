"""Verify W27 checkpoint, timing, and paired official validation receipts."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import statistics

from adapter import CUDA_PACKAGES, base_probe_source
from combo_reference import SEEDS, STEPS, compare, evaluation, read, run_stats


W2 = Path("/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a")
FINAL = Path("/scratch/bche/cs433-sft-final-d14-9796ab9")
MIXTURE = {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
BUDGET = 3_000_000_000_000_000_000
BASE_POSITIONS = 524_288
SFT_POSITIONS = 98_304
LOSS = re.compile(r"^step (\d+)(?:/\d+)? \([^\n]*?\) \| loss: (\S+) \| lrm: [^\n]*? \| dt: (\d+\.\d+)ms", re.M)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def preflight(_root):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from trainer import adapted_source

    base_probe_source(Path("scripts/base_train.py"), 100)
    adapted_source(Path("scripts/chat_sft.py"))
    expected = read(W2 / "inputs.json")
    assert fingerprints(MIXTURE, "pretrain") == expected["pretrain"]
    assert fingerprints(expected["sft"], "sft") == expected["sft"]
    for name, expected_hash in expected["tokenizer"].items():
        assert digest(W2 / "corpus/tokenizer" / name) == expected_hash, name
    for name, expected_hash in expected["validation"].items():
        assert digest(Path("data/val") / name) == expected_hash, name
    base = read(W2 / "d14/nanochat/base_checkpoints/d14/meta_004737.json")
    assert base["mixture"] == MIXTURE and base["device_batch_size"] == 32 and base["step"] == 4737
    with torch.device("meta"):
        per_position = GPT(GPTConfig(**base["model_config"])).estimate_flops()
    base_flops = per_position * BASE_POSITIONS * 4737
    parent_flops = per_position * SFT_POSITIONS * 1416
    max_flops = base_flops + parent_flops + per_position * SFT_POSITIONS * 100
    assert base["compute_ledger"]["train_flops"] == float(base_flops)
    assert max_flops <= BUDGET < max_flops + per_position * SFT_POSITIONS
    for seed in SEEDS:
        parent = read(FINAL / f"nanochat/chatsft_checkpoints/double-s{seed}/meta_001416.json")
        assert parent["compute_ledger"]["stages"][:-1] == base["compute_ledger"]["stages"]
        assert parent["compute_ledger"]["stages"][-1]["data"]["sft"] == expected["sft"]
        assert parent["compute_ledger"]["train_flops"] == base["compute_ledger"]["train_flops"] + float(parent_flops)
        for step in STEPS:
            tail = read(FINAL / f"nanochat/chatsft_checkpoints/t-s{seed}/meta_{step:06}.json")
            assert tail["compute_ledger"]["stages"][:-1] == parent["compute_ledger"]["stages"]
            stage = tail["compute_ledger"]["stages"][-1]
            assert stage["mixture"] == TAIL_MIX
            assert tail["compute_ledger"]["train_flops"] == parent["compute_ledger"]["train_flops"] + float(per_position * SFT_POSITIONS * step)
            assert stage["data"]["sft"] == {name: expected["sft"][name] for name in ("gsm8k", "mbpp", "tinygsm")}
    return {"base": base, "inputs": expected, "flops_per_position": per_position,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in CUDA_PACKAGES},
            "pretrain_probe_flops": per_position * BASE_POSITIONS * 100,
            "parent_flops": parent_flops, "max_recipe_flops_exact": max_flops}


def check_meta(meta, stage, steps, positions, plan, previous):
    ledger = meta["compute_ledger"]
    last = ledger["stages"][-1]
    assert meta["step"] == last["step"] == steps and meta["model_config"] == plan["base"]["model_config"]
    assert (meta["device_batch_size"], meta["batch_size"], meta["max_seq_len"]) == (32, 512, positions // 512)
    assert last["tokens"] == steps * positions
    assert last["flops"] == float(plan["flops_per_position"] * last["tokens"])
    assert ledger["stages"][:-1] == previous["stages"]
    assert ledger["train_flops"] == previous["train_flops"] + last["flops"] <= BUDGET
    args = meta["user_config"]
    if stage == "base":
        assert last["stage"] == "base_train" and last["mixture"] == MIXTURE and last["init_from"] is None
        assert last["data"]["pretrain"] == plan["inputs"]["pretrain"]
        reference = plan["base"]["user_config"]
        expected = {**reference, "eval_every": -1, "sample_every": -1, "save_every": -1}
        assert args == expected, (args, expected)
    else:
        mix, horizon, lr = (PARENT_MIX, 2220, 0.8) if stage == "parent" else (TAIL_MIX, 150, 0.4)
        assert last["stage"] == "sft" and last["mixture"] == mix
        assert (args["num_iterations"], args["init_lr_frac"], args["load_optimizer"]) == (horizon, lr, 0)
        assert (args["warmdown_ratio"], args["final_lr_frac"]) == (0.5, 0.0)
        assert last["data"]["sft"] == {name: plan["inputs"]["sft"][name] for name in (part.split(":")[0] for part in mix.split(","))}
        prefix = "base" if stage == "parent" else "sft"
        parent_stage = previous["stages"][-1]
        assert last["parent"] == f"{prefix}:{parent_stage['model_tag']}:{parent_stage['step']}"
        assert args["stop_after"] == (steps if stage == "parent" else 100)
        if stage == "tail":
            assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    return ledger


def capture(root, label, stage, mode, steps, seed=0):
    out = root / label
    plan = read(root / "preflight.json")
    log = (out / "train.log").read_text(encoding="utf-8")
    rows = LOSS.findall(log)
    offset = 0 if stage == "base" else 1
    assert [int(number) for number, *rest in rows] == list(range(offset, steps + offset)), label
    if stage != "base":
        assert f"SFT seed: {seed}; GSM8K fit192: False" in log
    loss_path = out / "loss.tsv"
    loss_path.write_text("".join(f"{int(number) - offset + 1}\t{loss}\n" for number, loss, _ in rows), encoding="ascii")
    ranks = 4 if stage == "base" else 1
    positions = BASE_POSITIONS if stage == "base" else SFT_POSITIONS
    for rank in range(ranks):
        env = read(out / f"environment/rank-{rank}.json")
        assert (env["rank"], env["local_rank"], env["world_size"]) == (rank, rank, ranks)
        assert env["mode"] == mode and env["compute_dtype"] == "torch.bfloat16" and env["gpu"] == "NVIDIA L40S"
        assert (env["torch"], env["cuda"], env["packages"]) == (plan["torch"], plan["cuda"], plan["packages"])
        if mode == "deterministic":
            assert env["deterministic"] and not env["deterministic_warn_only"] and env["math_sdp"]
            assert not any(env[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
            assert env["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        else:
            assert not env["deterministic"] and env["environment"]["CUBLAS_WORKSPACE_CONFIG"] is None
    checkpoints = out / "nanochat"
    if stage == "base":
        directory = checkpoints / "base_checkpoints/d14"
        previous = {"stages": [], "train_flops": 0.0}
    elif stage == "parent":
        directory = checkpoints / f"chatsft_checkpoints/double-s{seed}"
        previous = plan["base"]["compute_ledger"]
    else:
        directory = checkpoints / f"chatsft_checkpoints/t-s{seed}"
        previous = read(checkpoints / f"chatsft_checkpoints/double-s{seed}/meta_001416.json")["compute_ledger"]
    checkpoints_to_verify = STEPS if stage == "tail" else (steps,)
    ledgers = {str(step): check_meta(read(directory / f"meta_{step:06}.json"), stage, step, positions, plan, previous)
               for step in checkpoints_to_verify}
    timing = [float(milliseconds) for _, _, milliseconds in rows]
    save(out / "receipt.json", {
        "label": label, "stage": stage, "mode": mode, "updates": steps, "seed": seed,
        "positions_per_update": positions, "weights_sha256": digest(directory / f"model_{steps:06}.pt"),
        "loss_sha256": digest(loss_path), "ledgers": ledgers,
        "positions_per_second_updates_11_100": 1000 * positions / statistics.mean(timing[10:100]),
        "positions_per_second_after_warmup": 1000 * positions / statistics.mean(timing[10:]),
    })


def pair(root, stage):
    labels = [f"{stage}-{suffix}" for suffix in ("default", "a", "b")]
    default, first, second = [read(root / label / "receipt.json") for label in labels]
    gpu_receipts = {(root / label / "gpu.csv").read_bytes() for label in labels}
    assert len(gpu_receipts) == 1
    key = "positions_per_second_updates_11_100"
    mean_speed = statistics.mean([first[key], second[key]])
    stages = [item["ledgers"][str(item["updates"])]["stages"][-1] for item in (default, first, second)]
    equal_rate = all(s["flops"] / s["tokens"] == stages[0]["flops"] / stages[0]["tokens"] for s in stages)
    result = {
        "weights_byte_equal": first["weights_sha256"] == second["weights_sha256"],
        "loss_log_byte_equal": (root / labels[1] / "loss.tsv").read_bytes() == (root / labels[2] / "loss.tsv").read_bytes(),
        "default_positions_per_second": default[key], "deterministic_positions_per_second": mean_speed,
        "throughput_reduction_pct": 100 * (1 - mean_speed / default[key]),
        "time_increase_pct": 100 * (default[key] / mean_speed - 1),
        "ledger_flops_per_position_equal": equal_rate,
        "flops_per_position": stages[0]["flops"] / stages[0]["tokens"],
        "deterministic_recipe_flops_equal": first["ledgers"][str(first["updates"])]["train_flops"] == second["ledgers"][str(second["updates"])]["train_flops"],
    }
    save(root / "results" / f"{stage}-pair.json", result)
    print(json.dumps(result, indent=2))
    assert equal_rate and result["deterministic_recipe_flops_equal"]


def gate(root, stage):
    result = read(root / "results" / f"{stage}-pair.json")
    if not (result["weights_byte_equal"] and result["loss_log_byte_equal"]):
        raise SystemExit(f"W27 {stage} pair differed. The score calibration requires an exact parent match.")


def fmt_interval(values):
    return f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def report(root):
    print("# W27 results\n")
    for stage in ("base", "parent"):
        path = root / "results" / f"{stage}-pair.json"
        print(f"## {stage.capitalize()} reproducibility\n")
        if not path.exists():
            print("Pending.\n")
            continue
        result = read(path)
        print(f"- Weight bytes match: **{result['weights_byte_equal']}**.")
        print(f"- Loss log bytes match: **{result['loss_log_byte_equal']}**.")
        print(f"- Updates 11–100: {result['deterministic_positions_per_second']:,.0f} vs "
              f"{result['default_positions_per_second']:,.0f} positions/s. "
              f"Throughput reduction {result['throughput_reduction_pct']:+.1f}%, "
              f"time per update change {result['time_increase_pct']:+.1f}%.")
        print(f"- Ledger rate matches the default control: {result['ledger_flops_per_position_equal']} "
              f"({result['flops_per_position']:,.0f} FLOPs/position).\n")

    print("## Official validation on the W2 base\n")
    expected = read(FINAL / "results/t-s1-75.json")["config"]
    table = []
    for step in STEPS:
        strict, historical = [], []
        for seed in SEEDS:
            stem = root / "results" / f"t-s{seed}-{step}"
            paths = [stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl")]
            if not all(path.exists() for path in paths):
                continue
            meta = read(root / f"tail-s{seed}/receipt.json")
            total = meta["ledgers"][str(step)]["train_flops"]
            old = FINAL / "results" / stem.name
            assert read(old.with_suffix(".json"))["budget"]["total_flops"] == total
            strict.append(evaluation(*paths, expected, total))
            historical.append(evaluation(old.with_suffix(".json"), old.with_suffix(".predictions.jsonl"), expected, total))
        if len(strict) == len(SEEDS):
            table.append((step, run_stats(strict), run_stats(historical), compare(strict, historical)))
    if not table:
        gate_file = root / "results/parent-pair.json"
        failed = gate_file.exists() and not all(read(gate_file)[key] for key in ("weights_byte_equal", "loss_log_byte_equal"))
        print("Parent equality gate failed." if failed else "Pending.")
        return
    print("| Tail update | Deterministic mean | Historical W2 mean | Difference (pp) | Paired item 95% (pp) | Paired seed 95% (pp) |")
    print("|---:|---:|---:|---:|---:|---:|")
    for step, left, right, delta in table:
        print(f"| {step} | {left['mean_pct']:.2f}% | {right['mean_pct']:.2f}% | {delta['mean_pp']:+.2f} | "
              f"{fmt_interval(delta['item_ci_pp'])} | {fmt_interval(delta['seed_ci_pp'])} |")
    for step, left, right, _ in table:
        print(f"\nTail {step}, seeds 1, 2, 42. Deterministic " + ", ".join(f"{s:.2f}%" for s in left["seed_scores_pct"])
              + ". Historical W2 " + ", ".join(f"{s:.2f}%" for s in right["seed_scores_pct"]) + ".")
    if len(table) == len(STEPS):
        left_peak = max(table, key=lambda row: row[1]["mean_pct"])
        right_peak = max(table, key=lambda row: row[2]["mean_pct"])
        print(f"\nValidation-selected recipe peaks across the three measured steps. Deterministic "
              f"{left_peak[1]['mean_pct']:.2f}% at {left_peak[0]}, historical W2 {right_peak[2]['mean_pct']:.2f}% at {right_peak[0]}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("preflight", "capture", "pair", "gate", "report"))
    cli.add_argument("root", type=Path)
    cli.add_argument("extra", nargs="*")
    args = cli.parse_args()
    if args.action == "preflight":
        print(json.dumps(preflight(args.root), indent=2))
    elif args.action == "capture":
        label, stage, mode, steps, *seed = args.extra
        capture(args.root, label, stage, mode, int(steps), int(seed[0]) if seed else 0)
    else:
        {"pair": pair, "gate": gate, "report": report}[args.action](args.root, *args.extra)
