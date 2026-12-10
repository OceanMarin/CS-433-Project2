"""Preflight, ledger gating, checkpoint archiving, and dose-curve reporting for W55."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from combo_reference import SUBSETS, compare, evaluation, read, run_stats
from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
from nanochat.rl import COST_PER_TOKEN, PROBLEM_SOURCES, SOURCES, excluded_problems
from scripts.evaluate import OFFICIAL_CONFIG
from scripts.plan_budget import build_model, cost

CAP = 3_000_000_000_000_000_000
SEEDS = (1, 2, 42)
W42_SEEDS = (1, 2, 42, 3, 4, 5)
ARMS = ("mix", "math", "code")
BASE_STEPS = {"cut10": 4263, "cut20": 3789}
RL_DOSES = {
    "cut10": {
        "mix": (94_000_000, 94_000_000),
        "math": (188_000_000, 0),
        "code": (0, 188_000_000),
    },
    "cut20": {
        "mix": (186_000_000, 186_000_000),
        "math": (372_000_000, 0),
        "code": (0, 372_000_000),
    },
}
SAVE_EVERY = {"cut10": 200, "cut20": 400}
FRACTIONS = (("20pct", 0.20), ("40pct", 0.40), ("60pct", 0.60), ("80pct", 0.80))
LABELS = ("20pct", "40pct", "60pct", "80pct", "final")
GATE_THRESHOLD_PP = 2.0
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
POSITIONS = 98_304
PRETRAIN_POSITIONS = 524_288
PARENT_STEPS = 1416
PARENT_HORIZON = 2220
TAIL_STEPS = 25
TAIL_HORIZON = 150
SCOUT = "SCOUTING ONLY, not submittable"


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hardlink_archive(src_dir, dst_dir, files):
    dst_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for name in files:
        src = src_dir / name
        dst = dst_dir / name
        if not dst.exists():
            dst.hardlink_to(src)
        assert not dst.is_symlink() and src.samefile(dst), (src, dst)
        lines.append(f"{sha256_file(dst)}  {name}\n")
    tmp = dst_dir / "SHA256SUMS.tmp"
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(dst_dir / "SHA256SUMS")


def planner_report(pre_steps, math_tok, code_tok):
    plan = {
        "models": {"policy": {"depth": 14}},
        "train": [
            {"model": "policy", "stage": "pretraining", "steps": pre_steps, "batch_size": 512},
            {"model": "policy", "stage": "sft", "steps": PARENT_STEPS, "batch_size": 96},
            {"model": "policy", "stage": "sft", "steps": TAIL_STEPS, "batch_size": 96},
        ],
    }
    if math_tok > 0 or code_tok > 0:
        plan["train"].append({
            "model": "policy",
            "stage": "rl",
            "math_tokens": math_tok,
            "code_tokens": code_tok,
        })
    report = cost(plan)
    total = int(round(report["total"]))
    assert total <= CAP, (pre_steps, math_tok, code_tok, total)
    return {
        "pretrain_flops": int(round(report["stage_flops"][0][1])),
        "sft_parent_flops": int(round(report["stage_flops"][1][1])),
        "sft_tail_flops": int(round(report["stage_flops"][2][1])),
        "planned_rl_flops": int(round(report["stage_flops"][3][1])) if len(report["stage_flops"]) > 3 else 0,
        "planned_total_flops": total,
        "planned_margin_flops": CAP - total,
    }


def load_w42_reference(w42_root, eval_config):
    expected_flops = int(read(w42_root / "preflight.json")["arms"]["w2/stack512"]["ledger"]["25"])
    runs = []
    files = {}
    for seed in W42_SEEDS:
        stem = w42_root / "runs" / f"stack512-s{seed}" / "tail-25"
        res = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"), eval_config, expected_flops)
        runs.append(res)
        files[str(seed)] = {
            "json": str(stem.with_suffix(".json")),
            "predictions": str(stem.with_suffix(".predictions.jsonl")),
            "flops": expected_flops,
            "score_pct": 100.0 * res[0]["summary"]["final_score"],
        }
    stats6 = run_stats(runs)
    stats3 = run_stats(runs[:3])
    return {
        "eval_config": eval_config,
        "expected_flops": expected_flops,
        "six_seed_mean_pct": stats6["mean_pct"],
        "six_seed_sd_pp": stats6["seed_sd_pp"],
        "three_seed_mean_pct": stats3["mean_pct"],
        "three_seed_sd_pp": stats3["seed_sd_pp"],
        "files": files,
    }, runs


def preflight(root, w42_root):
    model = build_model({"depth": 14})
    unit_flops = int(model.estimate_flops())
    assert unit_flops == 1_139_543_640
    pretrain_update = unit_flops * PRETRAIN_POSITIONS
    sft_update = unit_flops * POSITIONS

    bases = {}
    for base, step in BASE_STEPS.items():
        meta = read(root / "nanochat/base_checkpoints" / base / f"meta_{step:06d}.json")
        assert vars(model.config) == meta["model_config"]
        ledger = meta["compute_ledger"]
        stage, = ledger["stages"]
        assert stage["stage"] == "base_train" and stage["step"] == step
        assert stage["tokens"] == step * PRETRAIN_POSITIONS
        assert int(ledger["train_flops"]) == stage["flops"] == step * pretrain_update
        bases[base] = {
            "step": step,
            "flops": int(ledger["train_flops"]),
            "stage": stage,
            "model_config": meta["model_config"],
        }

    sft_sources = fingerprints(("gsm8k", "mbpp", "tinygsm", "metamathqa"), "sft")
    tail_sources = {k: v for k, v in sft_sources.items() if k != "metamathqa"}
    rl_sources = fingerprints(("gsm8k", "tinygsm", "mbpp"), "rl")
    for source in rl_sources:
        manifest = read_manifest(source, "rl")
        assert manifest["spec"] == PROBLEM_SOURCES[source]
        assert manifest["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))

    plans = {}
    for base, step in BASE_STEPS.items():
        plans[f"{base}/ctrl"] = {"base": base, "arm": "ctrl", "math": 0, "code": 0, **planner_report(step, 0, 0)}
        for arm, (math_tok, code_tok) in RL_DOSES[base].items():
            plans[f"{base}/{arm}"] = {
                "base": base,
                "arm": arm,
                "math": math_tok,
                "code": code_tok,
                "save_every": SAVE_EVERY[base],
                **planner_report(step, math_tok, code_tok),
            }

    w42_ref, _ = load_w42_reference(w42_root, OFFICIAL_CONFIG)
    return {
        "model_config": bases["cut10"]["model_config"],
        "flops_per_position": unit_flops,
        "pretrain_update_flops": pretrain_update,
        "sft_update_flops": sft_update,
        "cost_per_rl_token_factor": COST_PER_TOKEN,
        "bases": bases,
        "sft_sources": sft_sources,
        "tail_sources": tail_sources,
        "rl_sources": rl_sources,
        "plans": plans,
        "eval_config": OFFICIAL_CONFIG,
        "w42_root": str(w42_root),
        "w42_reference": w42_ref,
    }


def verify_sft(root, base, seed, plan):
    out = root / "runs" / f"{base}-sft-s{seed}"
    ckpts = out / "nanochat/chatsft_checkpoints"
    parent = read(ckpts / "parent" / f"meta_{PARENT_STEPS:06d}.json")
    tail = read(ckpts / "tail" / f"meta_{TAIL_STEPS:06d}.json")
    assert parent["model_config"] == tail["model_config"] == plan["model_config"]
    base_stage = plan["bases"][base]["stage"]
    base_step = plan["bases"][base]["step"]
    p_ledger = parent["compute_ledger"]
    t_ledger = tail["compute_ledger"]
    assert p_ledger["stages"][0] == base_stage
    assert t_ledger["stages"][:2] == p_ledger["stages"]
    p_stage = p_ledger["stages"][1]
    t_stage = t_ledger["stages"][2]
    assert p_stage["stage"] == "sft" and p_stage["step"] == PARENT_STEPS
    assert p_stage["parent"] == f"base:{base}:{base_step}" and p_stage["mixture"] == PARENT_MIX
    assert p_stage["data"] == {"sft": plan["sft_sources"]}
    assert p_stage["tokens"] == PARENT_STEPS * POSITIONS
    assert int(p_stage["flops"]) == PARENT_STEPS * plan["sft_update_flops"]
    assert t_stage["stage"] == "sft" and t_stage["step"] == TAIL_STEPS
    assert t_stage["parent"] == f"sft:parent:{PARENT_STEPS}" and t_stage["mixture"] == TAIL_MIX
    assert t_stage["data"] == {"sft": plan["tail_sources"]}
    assert t_stage["tokens"] == TAIL_STEPS * POSITIONS
    assert int(t_stage["flops"]) == TAIL_STEPS * plan["sft_update_flops"]
    assert (parent["max_seq_len"], parent["device_batch_size"], parent["batch_size"]) == (512, 12, 192)
    assert (tail["max_seq_len"], tail["device_batch_size"], tail["batch_size"]) == (192, 32, 512)
    p_cfg, t_cfg = parent["user_config"], tail["user_config"]
    assert (p_cfg["num_iterations"], p_cfg["stop_after"], p_cfg["init_lr_frac"], p_cfg["load_optimizer"], p_cfg["warmdown_ratio"]) == (PARENT_HORIZON, PARENT_STEPS, 0.8, 0, 0.5)
    assert (t_cfg["num_iterations"], t_cfg["stop_after"], t_cfg["init_lr_frac"], t_cfg["load_optimizer"], t_cfg["warmdown_ratio"]) == (TAIL_HORIZON, TAIL_STEPS, 0.4, 0, 0.5)
    assert (t_cfg["embedding_lr"], t_cfg["unembedding_lr"], t_cfg["matrix_lr"]) == (0.3, 0.008, 0.02)
    expected_sft_total = plan["bases"][base]["flops"] + (PARENT_STEPS + TAIL_STEPS) * plan["sft_update_flops"]
    assert int(t_ledger["train_flops"]) == expected_sft_total <= CAP
    for stage in ("parent", "tail"):
        receipt = read(out / stage / "rank-0.json")
        assert receipt["mode"] == "deterministic" and receipt["world_size"] == 1
        assert receipt["deterministic"] and not receipt["deterministic_warn_only"] and receipt["math_sdp"]
        assert not any(receipt[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
        log = (out / f"{stage}.log").read_text(encoding="utf-8")
        assert f"SFT seed: {seed};" in log, (out, stage, seed)
    return tail


def verify_rl_checkpoints(root, base, arm, seed, plan):
    start_meta = verify_sft(root, base, seed, plan)
    before = start_meta["compute_ledger"]
    tag = f"{base}-{arm}-s{seed}"
    spec = plan["plans"][f"{base}/{arm}"]
    ckpt_dir = root / "runs" / tag / "nanochat/chatrl_checkpoints" / tag
    sources = {s for domain in ("math", "code") if spec[domain] > 0 for s in SOURCES[domain]}
    expected_rl_data = {k: plan["rl_sources"][k] for k in sources}
    rows = {}
    for path in sorted(ckpt_dir.glob("meta_*.json")):
        step = int(path.stem.split("_")[1])
        meta = read(path)
        ledger = meta["compute_ledger"]
        stage = ledger["stages"][-1]
        assert meta["model_config"] == start_meta["model_config"]
        assert ledger["stages"][:-1] == before["stages"]
        assert stage["stage"] == "rl" and stage["step"] == step and stage["model_tag"] == tag
        assert stage["parent"] == "sft:tail:25"
        assert stage["data"] == {"rl": expected_rl_data}
        if spec["math"] == 0:
            assert stage["math_tokens"] == 0
        if spec["code"] == 0:
            assert stage["code_tokens"] == 0
        assert stage["flops"] >= stage["rollout_flops"] > 0
        assert ledger["train_flops"] == before["train_flops"] + stage["flops"]
        assert path.with_name(f"model_{step:06d}.pt").stat().st_size > 0
        rows[step] = ledger
    return rows


def select_steps(rows, spec):
    final = max(rows)
    end_stage = rows[final]["stages"][-1]
    assert end_stage["math_tokens"] >= spec["math"] and end_stage["code_tokens"] >= spec["code"]
    total = spec["math"] + spec["code"]
    available = set(rows) - {final}
    chosen = []
    for label, frac in FRACTIONS:
        assert available, "Expected at least four intermediate checkpoints"
        target = frac * total
        step = min(available, key=lambda s: (abs(rows[s]["stages"][-1]["math_tokens"] + rows[s]["stages"][-1]["code_tokens"] - target), s))
        available.remove(step)
        chosen.append((label, step))
    chosen.sort(key=lambda item: item[1])
    ordered = [(label, step) for (_, label), (_, step) in zip(FRACTIONS, chosen)] + [("final", final)]
    return [(label, step) for label, step in ordered if rows[step]["train_flops"] <= CAP]


def compare_vs_w42_six(lhs, rhs6):
    assert len(lhs) == 3 and len(rhs6) == len(W42_SEEDS)
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    for subset, count in SUBSETS.items():
        keys = sorted(lhs[0][1][subset])
        l_vals = np.asarray([[r[1][subset][k] for k in keys] for r in lhs]).mean(axis=0)
        r_vals = np.asarray([[r[1][subset][k] for k in keys] for r in rhs6]).mean(axis=0)
        diff = l_vals - r_vals
        support, freq = np.unique(diff, return_counts=True)
        draws += 25.0 * (rng.multinomial(count, freq / count, len(draws)) @ support) / count
    mean_pp = run_stats(lhs)["mean_pct"] - run_stats(rhs6)["mean_pct"]
    return mean_pp, np.quantile(draws, [0.025, 0.975]).tolist()


def evaluate_gate(root, plan):
    ctrl = []
    for seed in SEEDS:
        meta = verify_sft(root, "cut10", seed, plan)
        stem = root / "results" / f"cut10-ctrl-s{seed}"
        ctrl.append(evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                               plan["eval_config"], meta["compute_ledger"]["train_flops"]))
    ctrl_stats = run_stats(ctrl)
    arms_out = {}
    passed = False
    for arm in ARMS:
        arm_runs = []
        for seed in SEEDS:
            rows = verify_rl_checkpoints(root, "cut10", arm, seed, plan)
            chosen = dict(select_steps(rows, plan["plans"][f"cut10/{arm}"]))
            assert "final" in chosen, f"cut10/{arm}/s{seed} final checkpoint exceeded 3e18 cap"
            step = chosen["final"]
            stem = root / "results" / f"cut10-{arm}-s{seed}-final"
            arm_runs.append(evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                       plan["eval_config"], rows[step]["train_flops"]))
        stats = run_stats(arm_runs)
        delta = compare(arm_runs, ctrl)
        arm_pass = delta["mean_pp"] >= GATE_THRESHOLD_PP
        passed = passed or arm_pass
        arms_out[arm] = {
            "mean_pct": stats["mean_pct"],
            "seed_scores_pct": stats["seed_scores_pct"],
            "delta_vs_ctrl_pp": delta["mean_pp"],
            "item_ci_pp": delta["item_ci_pp"],
            "seed_ci_pp": delta["seed_ci_pp"],
            "passes_gate": arm_pass,
        }
    payload = {
        "threshold_pp": GATE_THRESHOLD_PP,
        "ctrl_mean_pct": ctrl_stats["mean_pct"],
        "ctrl_seed_scores_pct": ctrl_stats["seed_scores_pct"],
        "arms": arms_out,
        "passed": passed,
    }
    write_json(root / "gate.json", payload)
    print(json.dumps(payload, indent=2))
    return passed


def fmt_ci(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def collect(root, plan, archive):
    print("# W55 large RL budget on cut10 (and gated cut20)\n")
    jobs_file = root / "jobs.psv"
    if jobs_file.is_file() and jobs_file.read_text().strip():
        print("## Kuma jobs\n\n```text\n" + jobs_file.read_text().strip() + "\n```\n")

    _, w42_runs6 = load_w42_reference(Path(plan["w42_root"]), plan["eval_config"])
    w42_runs3 = w42_runs6[:3]
    w42_stats6 = run_stats(w42_runs6)
    w42_stats3 = run_stats(w42_runs3)
    print(f"Full-base W42 stack512 single-lineage reference: **{w42_stats6['mean_pct']:.2f}%** (6 seeds, SD {w42_stats6['seed_sd_pp']:.2f} pp) | "
          f"**{w42_stats3['mean_pct']:.2f}%** (seeds 1/2/42, SD {w42_stats3['seed_sd_pp']:.2f} pp).\n")

    if (root / "gate.json").is_file():
        g = read(root / "gate.json")
        verdict = "PASSED (>= +2.00 pp; cut20 unlocked)" if g["passed"] else "NOT PASSED (< +2.00 pp; cut20 skipped)"
        print(f"## cut10 -> cut20 Gate\n\nVerdict: **{verdict}**.\n")

    audit = []
    controls = {}
    rl_evals = {}
    print("## Checkpoint dose curve and strict FLOP ledgers\n")
    print("| Base | Arm | Seed | Readout | Step | Math tok | Code tok | C_RL | Total FLOPs | FLOPs/tok | Official | Arith | GSM8K | PyMath | MBPP | Calc items |")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    bases_to_show = ["cut10"]
    if any((root / "runs" / f"cut20-sft-s{s}").exists() for s in SEEDS):
        bases_to_show.append("cut20")

    for base in bases_to_show:
        for seed in SEEDS:
            sft_done = (root / "runs" / f"{base}-sft-s{seed}" / "sft.done").is_file()
            stem = root / "results" / f"{base}-ctrl-s{seed}"
            if sft_done and stem.with_suffix(".json").is_file():
                meta = verify_sft(root, base, seed, plan)
                flops = meta["compute_ledger"]["train_flops"]
                res = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"), plan["eval_config"], flops)
                controls[base, seed] = res
                s = res[0]["summary"]
                calls = read(stem.with_suffix(".calls.json"))
                calc_items = sum(calls[k]["calls"] > 0 for k in res[1]["math/arithmetic"])
                print(f"| {base} | ctrl | {seed} | start (0%) | sft:25 | 0 | 0 | 0 | {flops:.0f} | — | "
                      f"{100*s['final_score']:.2f}% | {100*s['subsets']['math/arithmetic']['accuracy']:.2f}% | "
                      f"{100*s['subsets']['math/gsm8k_easy']['accuracy']:.2f}% | {100*s['subsets']['code/python_math']['accuracy']:.2f}% | "
                      f"{100*s['subsets']['code/mbpp_easy']['accuracy']:.2f}% | {calc_items}/200 |")
        for arm in ARMS:
            for seed in SEEDS:
                tag = f"{base}-{arm}-s{seed}"
                if not (root / "runs" / tag / "rl.done").is_file():
                    continue
                rows = verify_rl_checkpoints(root, base, arm, seed, plan)
                for step, ledger in rows.items():
                    audit.append((base, arm, seed, step, int(ledger["train_flops"])))
                chosen = select_steps(rows, plan["plans"][f"{base}/{arm}"])
                for label, step in chosen:
                    ledger = rows[step]
                    stage = ledger["stages"][-1]
                    stem = root / "results" / f"{tag}-{label}"
                    res = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                     plan["eval_config"], ledger["train_flops"])
                    rl_evals[base, arm, label, seed] = res
                    s = res[0]["summary"]
                    tok = stage["math_tokens"] + stage["code_tokens"]
                    fpt = stage["flops"] / tok if tok > 0 else 0.0
                    calls = read(stem.with_suffix(".calls.json"))
                    calc_items = sum(calls[k]["calls"] > 0 for k in res[1]["math/arithmetic"])
                    print(f"| {base} | {arm} | {seed} | {label} | {step} | {stage['math_tokens']:.0f} | "
                          f"{stage['code_tokens']:.0f} | {stage['flops']:.3e} | {ledger['train_flops']:.0f} | "
                          f"{fpt:.3e} | {100*s['final_score']:.2f}% | "
                          f"{100*s['subsets']['math/arithmetic']['accuracy']:.2f}% | "
                          f"{100*s['subsets']['math/gsm8k_easy']['accuracy']:.2f}% | "
                          f"{100*s['subsets']['code/python_math']['accuracy']:.2f}% | "
                          f"{100*s['subsets']['code/mbpp_easy']['accuracy']:.2f}% | {calc_items}/200 |")

    if audit:
        eligible = [f for *_, f in audit if f <= CAP]
        over = [row for row in audit if row[4] > CAP]
        print(f"\nAudited {len(audit)} saved RL checkpoints. Largest eligible ledger: **{max(eligible) if eligible else 0:,} FLOPs**.")
        for base, arm, seed, step, total in over:
            print(f"\n**{SCOUT}.** {base}/{arm}, seed {seed}, step {step}, {total:,} FLOPs.")

    print("\n## Paired 3-seed dose-curve summaries\n")
    print("| Base | Arm | Readout | Official mean | Arith | GSM8K | PyMath | MBPP | Seeds (1 / 2 / 42) | Δ vs matched ctrl (pp) | Ctrl item 95% CI | Ctrl seed 95% CI | Δ vs W42 6-seed (pp) | W42 6-seed item CI |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|---|")
    for base in bases_to_show:
        ctrl = [controls.get((base, s)) for s in SEEDS]
        if all(ctrl):
            cs = run_stats(ctrl)
            c_sub = " | ".join(f"{cs['means'][k]:.2f}%" for k in SUBSETS)
            c_seeds = " / ".join(f"{v:.2f}%" for v in cs["seed_scores_pct"])
            w6_d, w6_ci = compare_vs_w42_six(ctrl, w42_runs6)
            print(f"| {base} | ctrl | start | {cs['mean_pct']:.2f}% | {c_sub} | {c_seeds} | — | — | — | {w6_d:+.2f} | {fmt_ci(w6_ci)} |")
        else:
            print(f"| {base} | ctrl | start | Pending ({sum(x is not None for x in ctrl)}/3) | — | — | — | — | — | — | — | — | — | — |")
        for arm in ARMS:
            for label in LABELS:
                lhs = [rl_evals.get((base, arm, label, s)) for s in SEEDS]
                if not all(lhs):
                    print(f"| {base} | {arm} | {label} | Pending ({sum(x is not None for x in lhs)}/3) | — | — | — | — | — | — | — | — | — | — |")
                    continue
                st = run_stats(lhs)
                sub = " | ".join(f"{st['means'][k]:.2f}%" for k in SUBSETS)
                seeds_str = " / ".join(f"{v:.2f}%" for v in st["seed_scores_pct"])
                if all(ctrl):
                    dc = compare(lhs, ctrl)
                    c_delta = f"{dc['mean_pp']:+.2f}"
                    c_item = fmt_ci(dc["item_ci_pp"])
                    c_seed = fmt_ci(dc["seed_ci_pp"])
                else:
                    c_delta = c_item = c_seed = "—"
                w6_d, w6_ci = compare_vs_w42_six(lhs, w42_runs6)
                print(f"| {base} | {arm} | {label} | {st['mean_pct']:.2f}% | {sub} | {seeds_str} | "
                      f"{c_delta} | {c_item} | {c_seed} | {w6_d:+.2f} | {fmt_ci(w6_ci)} |")

    print("\n## Validation-selected peaks\n")
    for base in bases_to_show:
        for arm in ARMS:
            avail = {lbl: [rl_evals.get((base, arm, lbl, s)) for s in SEEDS] for lbl in LABELS}
            avail = {lbl: grp for lbl, grp in avail.items() if all(grp)}
            if not avail:
                print(f"- {base}/{arm}: pending.")
                continue
            best_lbl, best_grp = max(avail.items(), key=lambda kv: run_stats(kv[1])["mean_pct"])
            print(f"- {base}/{arm}: {run_stats(best_grp)['mean_pct']:.2f}% at {best_lbl} ({len(avail)}/{len(LABELS)} dose points complete).")

    if archive.is_dir():
        sums = sorted(archive.glob("*/SHA256SUMS"))
        print(f"\n## Archived weights under `{archive}`\n")
        print(f"Published checkpoint directories: **{len(sums)}**.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "base-step", "parameters", "verify-sft",
                                           "select", "archive-sft", "archive-rl", "gate", "collect"))
    parser.add_argument("args", nargs="*")
    opts = parser.parse_args()
    a = opts.args
    if opts.action == "preflight":
        print(json.dumps(preflight(Path(a[0]), Path(a[1])), indent=2))
        return
    if opts.action == "base-step":
        print(BASE_STEPS[a[0]])
        return
    if opts.action == "parameters":
        base, mode, idx = a[0], a[1], int(a[2])
        if mode == "sft":
            print(SEEDS[idx])
        elif mode == "rl":
            seed_idx, arm_idx = divmod(idx, len(ARMS))
            seed, arm = SEEDS[seed_idx], ARMS[arm_idx]
            math_tok, code_tok = RL_DOSES[base][arm]
            print(arm, seed, math_tok, code_tok, SAVE_EVERY[base])
        else:
            raise SystemExit(f"Unknown mode {mode}")
        return
    root = Path(a[0])
    plan = read(root / "preflight.json")
    if opts.action == "verify-sft":
        verify_sft(root, a[1], int(a[2]), plan)
    elif opts.action == "select":
        base, arm, seed = a[1], a[2], int(a[3])
        rows = verify_rl_checkpoints(root, base, arm, seed, plan)
        for step, ledger in rows.items():
            if ledger["train_flops"] > CAP:
                print(f"{SCOUT}: {base}/{arm}, seed {seed}, step {step}, {ledger['train_flops']:.0f} FLOPs",
                      file=sys.stderr)
        for label, step in select_steps(rows, plan["plans"][f"{base}/{arm}"]):
            print(label, step)
    elif opts.action == "archive-sft":
        base, seed, archive = a[1], int(a[2]), Path(a[3])
        src_dir = root / "runs" / f"{base}-sft-s{seed}" / "nanochat/chatsft_checkpoints/tail"
        hardlink_archive(src_dir, archive / f"{base}-ctrl-s{seed}-t25", ("model_000025.pt", "meta_000025.json"))
    elif opts.action == "archive-rl":
        base, arm, seed, archive = a[1], a[2], int(a[3]), Path(a[4])
        tag = f"{base}-{arm}-s{seed}"
        src_dir = root / "runs" / tag / "nanochat/chatrl_checkpoints" / tag
        sel_lines = (root / "results" / f"{tag}.selection.tsv").read_text().splitlines()
        for line in sel_lines:
            label, step_s = line.split()
            step = int(step_s)
            hardlink_archive(src_dir, archive / f"{tag}-{label}-step{step}",
                             (f"model_{step:06d}.pt", f"meta_{step:06d}.json"))
    elif opts.action == "gate":
        passed = evaluate_gate(root, plan)
        raise SystemExit(0 if passed else 1)
    elif opts.action == "collect":
        collect(root, plan, Path(a[1]))


if __name__ == "__main__":
    main()
