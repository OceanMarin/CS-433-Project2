"""Preflight, verify, gate, and report W35 W34-stacked SFT for w2 vs soft-qk."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from check_verify import BUDGET, FINAL, PARENT, PARENT_CAP, POSITIONS, SFT_POSITIONS, STEPS, TAIL, read
from combo_reference import SUBSETS, compare, evaluation, run_stats
from model_variant import install


ARMS = ("w2", "soft-qk")
SCREEN_SEEDS = (1, 2, 42)
EXTEND_SEEDS = (3, 4, 5)
ALL_SEEDS = SCREEN_SEEDS + EXTEND_SEEDS
TAILS = (25, 75)
PARENT_SEQ = 256
PARENT_MICRO = 24
PARENT_BATCH = 384
TAIL_SEQ = 192
TAIL_MICRO = 32
TAIL_BATCH = 512
GATE_THRESHOLD_PP = 1.0
MIXTURE = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")


def preflight(root, bases_root):
    import torch

    install("w2")
    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from tasks.registry import mixture_sources
    from trainer import adapted_source

    adapted_source(Path("scripts/chat_sft.py"))
    reference = read(FINAL / "preflight.json")
    sft_data = fingerprints(mixture_sources(PARENT), "sft")
    tail_data = fingerprints(mixture_sources(TAIL), "sft")
    assert sft_data == reference["data"]["parent"]
    assert tail_data == reference["data"]["tail"]
    assert PARENT_SEQ * PARENT_BATCH == SFT_POSITIONS and PARENT_SEQ * PARENT_MICRO == 6144
    assert TAIL_SEQ * TAIL_BATCH == SFT_POSITIONS and TAIL_SEQ * TAIL_MICRO == 6144

    arms = {}
    for arm in ARMS:
        base_json = read(bases_root / "full" / arm / "base.json")
        meta = read(bases_root / "full" / arm / f"nanochat/base_checkpoints/{arm}/meta_{STEPS:06}.json")
        assert base_json["compute_ledger"] == meta["compute_ledger"]
        config = meta["model_config"]
        assert config["architecture"] == arm
        with torch.device("meta"):
            rate = int(GPT(GPTConfig(**config)).estimate_flops())
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["step"] == STEPS
        assert stage["tokens"] == STEPS * POSITIONS
        base_flops = rate * stage["tokens"]
        assert meta["compute_ledger"]["train_flops"] == float(base_flops)
        sft_update = rate * SFT_POSITIONS
        ledgers = {
            "0": base_flops + PARENT_CAP * sft_update,
            "25": base_flops + (PARENT_CAP + 25) * sft_update,
            "75": base_flops + (PARENT_CAP + 75) * sft_update,
        }
        assert max(ledgers.values()) <= BUDGET
        arms[arm] = {
            "model_config": config,
            "base_ledger": meta["compute_ledger"],
            "flops_per_position": rate,
            "sft_flops_per_update": sft_update,
            "base_flops": base_flops,
            "ledgers": ledgers,
        }
    return {
        "arms": arms,
        "sft_data": sft_data,
        "tail_data": tail_data,
        "eval_config": read(FINAL / "results/t-s1-75.json")["config"],
    }


def verify_receipt(directory, stage):
    receipt = read(directory / f"strict-{stage}" / "rank-0.json")
    assert receipt["mode"] == "deterministic"
    assert receipt["fa3"] is False and receipt["deterministic"] is True
    assert receipt["deterministic_warn_only"] is False
    assert receipt["math_sdp"] is True
    assert receipt["flash_sdp"] is False and receipt["efficient_sdp"] is False and receipt["cudnn_sdp"] is False
    assert receipt["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    return receipt


def verify_checkpoint(meta, previous, spec, mixture, data, source, seq, micro, batch, horizon, cap, initial_lr):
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
    assert (meta["max_seq_len"], meta["batch_size"], meta["device_batch_size"]) == (seq, batch, micro)
    assert meta["total_batch_size"] == SFT_POSITIONS
    assert (args["num_iterations"], args["stop_after"], args["load_optimizer"]) == (horizon, cap, 0)
    assert (args["init_lr_frac"], args["warmdown_ratio"], args["final_lr_frac"]) == (initial_lr, 0.5, 0.0)
    return ledger


def verify_run(root, arm, seed, step):
    plan = read(root / "preflight.json")
    spec = plan["arms"][arm]
    out = root / "runs" / f"{arm}-s{seed}"
    verify_receipt(out, "parent")
    verify_receipt(out, "tail")
    ckpt_dir = out / "nanochat/chatsft_checkpoints"
    parent_tag = f"stacked-parent-s{seed}"
    tail_tag = f"stacked-tail-s{seed}"
    parent_meta = read(ckpt_dir / parent_tag / f"meta_{PARENT_CAP:06}.json")
    assert parent_meta["step"] == PARENT_CAP
    parent_ledger = verify_checkpoint(
        parent_meta, spec["base_ledger"], spec, PARENT, plan["sft_data"],
        f"base:{arm}:{STEPS}", PARENT_SEQ, PARENT_MICRO, PARENT_BATCH, PARENT_CAP, PARENT_CAP, 0.8,
    )
    assert int(parent_ledger["train_flops"]) == spec["ledgers"]["0"]
    tail_meta = read(ckpt_dir / tail_tag / f"meta_{step:06}.json")
    assert tail_meta["step"] == step
    args = tail_meta["user_config"]
    assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    tail_ledger = verify_checkpoint(
        tail_meta, parent_ledger, spec, TAIL, plan["tail_data"],
        f"sft:{parent_tag}:{PARENT_CAP}", TAIL_SEQ, TAIL_MICRO, TAIL_BATCH, 150, 75, 0.4,
    )
    assert int(tail_ledger["train_flops"]) == spec["ledgers"][str(step)] <= BUDGET
    return tail_ledger


def load_scores(root):
    plan = read(root / "preflight.json")
    config = plan["eval_config"]
    scores = {}
    for arm in ARMS:
        for seed in ALL_SEEDS:
            out = root / "runs" / f"{arm}-s{seed}"
            if not (out / "results/completed").is_file():
                continue
            for step in TAILS:
                ledger = verify_run(root, arm, seed, step)
                stem = out / "results" / f"stacked-tail-s{seed}-{step}"
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    config, ledger["train_flops"])
                receipt, _ = result
                assert receipt["model"] == f"sft:stacked-tail-s{seed}:{step}"
                assert receipt["budget"]["rl_flops"] == receipt["budget"]["data_flops"] == 0
                assert receipt["budget"]["pretrain_flops"] == ledger["stages"][0]["flops"]
                assert receipt["budget"]["sft_flops"] == sum(s["flops"] for s in ledger["stages"][1:])
                scores[arm, seed, step] = result
    return plan, scores


def gate(root):
    _, scores = load_scores(root)
    summary = {"threshold_pp": GATE_THRESHOLD_PP, "tails": {}}
    extend = False
    for step in TAILS:
        for arm in ARMS:
            missing = [seed for seed in SCREEN_SEEDS if (arm, seed, step) not in scores]
            if missing:
                raise RuntimeError(f"Missing screen results for {arm} tail {step}: {missing}")
        w2_mean = run_stats([scores["w2", seed, step] for seed in SCREEN_SEEDS])["mean_pct"]
        sq_mean = run_stats([scores["soft-qk", seed, step] for seed in SCREEN_SEEDS])["mean_pct"]
        delta = sq_mean - w2_mean
        summary["tails"][str(step)] = {
            "w2_pct": w2_mean,
            "soft_qk_pct": sq_mean,
            "delta_pp": delta,
            "passes": bool(delta >= GATE_THRESHOLD_PP),
        }
        if delta >= GATE_THRESHOLD_PP:
            extend = True
    summary["extend"] = extend
    (root / "gate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if extend else 1


def ci(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def row(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def head(*cells):
    row(*cells)
    row(*("---" for _ in cells))


def report(root, bases_root):
    plan, scores = load_scores(root)
    print("# W35 d14 architecture SFT (W34 stacked, strict deterministic)\n")
    if (root / "gate.json").is_file():
        g = read(root / "gate.json")
        t25, t75 = g["tails"]["25"], g["tails"]["75"]
        print(f"Screen gate (threshold +{GATE_THRESHOLD_PP:.1f} pp): **{'EXTEND' if g['extend'] else 'STOP AT 3 SEEDS'}** "
              f"(tail 25: {t25['delta_pp']:+.2f} pp, tail 75: {t75['delta_pp']:+.2f} pp).\n")
    else:
        print("Screen gate: Pending.\n")

    print("## Base held-out BPB (4,737 updates)\n")
    head("Architecture", "FineWeb BPB", "FineMath BPB", "CodeParrot BPB")
    for arm in ARMS:
        bpb = read(bases_root / "full" / arm / "bpb.json")
        row(arm, *(f"{bpb['sources'][m]['bpb']:.6f}" for m in MIXTURE))

    print("\n## Per-seed stacked SFT evaluations\n")
    head("Architecture", "Tail", "SFT seed", "Official", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy", "Total FLOPs")
    for step in TAILS:
        for seed in ALL_SEEDS:
            for arm in ARMS:
                if (arm, seed, step) not in scores:
                    continue
                receipt, _ = scores[arm, seed, step]
                s = receipt["summary"]
                row(arm, step, seed, f"{100 * s['final_score']:.2f}%",
                    *(f"{100 * s['subsets'][k]['accuracy']:.2f}%" for k in SUBSETS),
                    f"{receipt['budget']['total_flops']:.12e}")

    for label, seed_list in (("Three-seed screen (1, 2, 42)", SCREEN_SEEDS), ("Six-seed panel (1, 2, 42, 3, 4, 5)", ALL_SEEDS)):
        print(f"\n## {label}\n")
        head("Tail", "Architecture", "Official", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy", "Seed SD (pp)")
        contrasts = []
        for step in TAILS:
            if not all((arm, seed, step) in scores for arm in ARMS for seed in seed_list):
                continue
            by_arm = {}
            for arm in ARMS:
                trio = [scores[arm, seed, step] for seed in seed_list]
                stats = run_stats(trio)
                by_arm[arm] = (trio, stats)
                row(step, arm, f"{stats['mean_pct']:.2f}%",
                    *(f"{stats['means'][k]:.2f}%" for k in SUBSETS),
                    f"{stats['seed_sd_pp']:.2f}")
            c = compare(by_arm["soft-qk"][0], by_arm["w2"][0])
            contrasts.append((step, c, by_arm["soft-qk"][1], by_arm["w2"][1]))
        if contrasts:
            print(f"\n### Paired `soft-qk − w2` ({label})\n")
            head("Tail", "Official Δ", "Item 95% CI", "SFT seed 95% CI", "Arithmetic Δ", "GSM8K Easy Δ", "Python Math Δ", "MBPP Easy Δ")
            for step, c, sq_s, w2_s in contrasts:
                row(step, f"{c['mean_pp']:+.2f}", ci(c["item_ci_pp"]), ci(c["seed_ci_pp"]),
                    *(f"{sq_s['means'][k] - w2_s['means'][k]:+.2f}" for k in SUBSETS))
        else:
            print("Pending.")

    print("\n## Validation-selected peaks (separate from prespecified endpoints)\n")
    for arm in ARMS:
        done = [(seed, step) for seed in ALL_SEEDS for step in TAILS if (arm, seed, step) in scores]
        if not done:
            print(f"- {arm}: Pending.")
            continue
        for label, seed_list in (("3-seed", SCREEN_SEEDS), ("6-seed", ALL_SEEDS)):
            avail_steps = [step for step in TAILS if all((arm, seed, step) in scores for seed in seed_list)]
            if avail_steps:
                means = {step: run_stats([scores[arm, seed, step] for seed in seed_list])["mean_pct"] for step in avail_steps}
                best_step = max(avail_steps, key=lambda s: means[s])
                print(f"- {arm} ({label} mean peak): tail {best_step} at {means[best_step]:.2f}%.")
        best_seed, best_step = max(done, key=lambda k: scores[arm, k[0], k[1]][0]["summary"]["final_score"])
        peak = scores[arm, best_seed, best_step][0]["summary"]["final_score"]
        print(f"- {arm} (single checkpoint peak): {100 * peak:.2f}% at seed {best_seed}, tail {best_step}.")

    if (root / "jobs.psv").is_file():
        print("\n## Kuma Slurm receipts\n\n```text")
        print((root / "jobs.psv").read_text(encoding="utf-8").rstrip())
        print("```")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p_pref = sub.add_parser("preflight")
    p_pref.add_argument("root", type=Path)
    p_pref.add_argument("bases_root", type=Path)
    p_parm = sub.add_parser("parameters")
    p_parm.add_argument("phase", choices=("screen", "extend"))
    p_parm.add_argument("task_id", type=int)
    p_ver = sub.add_parser("verify")
    p_ver.add_argument("root", type=Path)
    p_ver.add_argument("arm", choices=ARMS)
    p_ver.add_argument("seed", type=int)
    p_ver.add_argument("step", type=int)
    p_gate = sub.add_parser("gate")
    p_gate.add_argument("root", type=Path)
    p_rep = sub.add_parser("report")
    p_rep.add_argument("root", type=Path)
    p_rep.add_argument("bases_root", type=Path)

    args = parser.parse_args()
    if args.action == "preflight":
        print(json.dumps(preflight(args.root, args.bases_root), indent=2))
    elif args.action == "parameters":
        seeds = SCREEN_SEEDS if args.phase == "screen" else EXTEND_SEEDS
        arm = ARMS[args.task_id % len(ARMS)]
        seed = seeds[args.task_id // len(ARMS)]
        print(arm, seed)
    elif args.action == "verify":
        print(json.dumps(verify_run(args.root, args.arm, args.seed, args.step), indent=2))
    elif args.action == "gate":
        sys.exit(gate(args.root))
    elif args.action == "report":
        report(args.root, args.bases_root)


if __name__ == "__main__":
    main()
