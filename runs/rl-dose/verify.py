"""Preflight, strict FLOP ledger gates, dependent gate selection, and checkpoint archiving for W54."""

import argparse
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

from nanochat.compute import TOTAL_BUDGET_FLOPS, train_flops
from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
from nanochat.gpt import GPT, GPTConfig
from nanochat.rl import COST_PER_TOKEN, PROBLEM_SOURCES, SOURCES, excluded_problems
from scripts.evaluate import OFFICIAL_CONFIG
from tasks.eval_suite import load_suite

CAP = int(TOTAL_BUDGET_FLOPS)
assert CAP == 3_000_000_000_000_000_000
SEEDS = (1, 2, 42)
BASES = ("w2", "s123")
POSITIONS_PRETRAIN = 524_288
POSITIONS_SFT = 98_304
BASE_STEP = 4737
PARENT_STEP = 1416
TAIL_STEP = 25
STAGE1_ARMS = (
    ("math-1m", 1_000_000, 0),
    ("math-3m", 3_000_000, 0),
    ("math-5m", 5_000_000, 0),
    ("code-1m", 0, 1_000_000),
    ("code-3m", 0, 3_000_000),
    ("code-5m", 0, 5_000_000),
)
SUBSETS = {
    "math/arithmetic": 200,
    "math/gsm8k_easy": 147,
    "code/python_math": 200,
    "code/mbpp_easy": 91,
}
SCOUT = "SCOUTING ONLY, not submittable"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parent_source_dir(base, seed):
    if base == "w2":
        return Path(os.environ["W54_W38_ORIG"]) / "runs" / f"w2-stack512-s{seed}"
    if base == "s123":
        return Path(os.environ["W54_W38_SUPP"]) / "runs" / f"s123-stack512-short-s{seed}"
    raise ValueError(f"Unknown base {base}")


def check_deterministic_receipt(path):
    receipt = read_json(path)
    assert receipt["mode"] == "deterministic", path
    assert receipt["deterministic"] is True, path
    assert receipt["deterministic_warn_only"] is False, path
    assert receipt["world_size"] == 1, path
    assert receipt["fa3"] is False, path
    assert receipt["math_sdp"] is True, path
    return receipt


def check_evaluation(json_path, pred_path, expected_flops):
    report = read_json(json_path)
    assert report["config"] == OFFICIAL_CONFIG, json_path
    assert report["suite"] == "data/val", json_path
    assert int(report["budget"]["total_flops"]) == int(expected_flops), (json_path, report["budget"]["total_flops"], expected_flops)
    rows = [json.loads(line) for line in Path(pred_path).read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == sum(SUBSETS.values()), pred_path
    seen = {}
    for row in rows:
        key = f"{row['family']}/{row['subset']}"
        seen.setdefault(key, []).append(row)
    assert {k: len(v) for k, v in seen.items()} == SUBSETS, pred_path
    return report


def preflight(root):
    items = load_suite("data/val")
    assert len(items) == sum(SUBSETS.values())
    parents = {}
    model_cfg = None
    flops_per_pos = None

    for base in BASES:
        for seed in SEEDS:
            src = parent_source_dir(base, seed)
            assert (src / "done").is_file(), f"Missing done marker in {src}"
            p_receipt = check_deterministic_receipt(src / "parent" / "rank-0.json")
            t_receipt = check_deterministic_receipt(src / "tail" / "rank-0.json")
            p_dir = src / "nanochat" / "chatsft_checkpoints" / "parent"
            p_meta = read_json(p_dir / f"meta_{PARENT_STEP:06d}.json")
            if model_cfg is None:
                model_cfg = p_meta["model_config"]
                with torch.device("meta"):
                    flops_per_pos = int(GPT(GPTConfig(**model_cfg)).estimate_flops())
            else:
                assert p_meta["model_config"] == model_cfg
            ledger = p_meta["compute_ledger"]
            pre, sft = ledger["stages"]
            assert pre["stage"] == "base_train" and pre["step"] == BASE_STEP
            assert pre["tokens"] == BASE_STEP * POSITIONS_PRETRAIN
            assert int(pre["flops"]) == pre["tokens"] * flops_per_pos
            assert sft["stage"] == "sft" and sft["step"] == PARENT_STEP
            assert sft["tokens"] == PARENT_STEP * POSITIONS_SFT
            assert int(sft["flops"]) == sft["tokens"] * flops_per_pos
            assert int(ledger["train_flops"]) == int(pre["flops"]) + int(sft["flops"])
            p_model = p_dir / f"model_{PARENT_STEP:06d}.pt"
            p_optim = p_dir / f"optim_{PARENT_STEP:06d}_rank0.pt"
            assert p_model.is_file() and p_optim.is_file()
            arch_t25 = src / "nanochat" / "chatsft_checkpoints" / "tail" / f"model_{TAIL_STEP:06d}.pt"
            parents[f"{base}/s{seed}"] = {
                "source_dir": str(src),
                "parent_model_sha256": sha256_file(p_model),
                "parent_meta_sha256": sha256_file(p_dir / f"meta_{PARENT_STEP:06d}.json"),
                "archived_tail25_sha256": sha256_file(arch_t25) if arch_t25.is_file() else None,
                "parent_flops": int(ledger["train_flops"]),
                "parent_stages": ledger["stages"],
                "parent_gpu": p_receipt["gpu"],
                "tail_gpu": t_receipt["gpu"],
            }

    all_rl_sources = SOURCES["math"] + SOURCES["code"]
    rl_fp = fingerprints(all_rl_sources, "rl")
    for s in all_rl_sources:
        m = read_manifest(s, "rl")
        assert m["spec"] == PROBLEM_SOURCES[s], s
        assert m["decontamination"]["exclude"] == exclude_signature(excluded_problems(s)), s

    pretrain_flops = BASE_STEP * POSITIONS_PRETRAIN * flops_per_pos
    parent_sft_flops = PARENT_STEP * POSITIONS_SFT * flops_per_pos
    tail_sft_flops = TAIL_STEP * POSITIONS_SFT * flops_per_pos
    tail25_total = pretrain_flops + parent_sft_flops + tail_sft_flops
    plan_cost_per_tok = Decimal(str(COST_PER_TOKEN)) * Decimal(flops_per_pos)

    planned_arms = {
        "tail25-control": {
            "math_tokens": 0,
            "code_tokens": 0,
            "pre_rl_flops": tail25_total,
            "planned_rl_flops": 0,
            "planned_total_flops": tail25_total,
            "headroom_flops": CAP - tail25_total,
            "within_budget": tail25_total <= CAP,
        }
    }
    for arm, m_tok, c_tok in [*STAGE1_ARMS, ("mix-1m", 500_000, 500_000), ("mix-3m", 1_500_000, 1_500_000), ("mix-5m", 2_500_000, 2_500_000)]:
        rl_flops = int(Decimal(m_tok + c_tok) * plan_cost_per_tok)
        tot = tail25_total + rl_flops
        assert tot <= CAP, (arm, tot)
        planned_arms[arm] = {
            "math_tokens": m_tok,
            "code_tokens": c_tok,
            "pre_rl_flops": tail25_total,
            "planned_rl_flops": rl_flops,
            "planned_total_flops": tot,
            "headroom_flops": CAP - tot,
            "within_budget": tot <= CAP,
        }

    payload = {
        "cap_flops": CAP,
        "model_config": model_cfg,
        "flops_per_position": flops_per_pos,
        "pretrain_flops": pretrain_flops,
        "parent_sft_flops": parent_sft_flops,
        "tail25_sft_flops": tail_sft_flops,
        "tail25_total_flops": tail25_total,
        "planner_flops_per_rl_token": str(plan_cost_per_tok),
        "rl_fingerprints": rl_fp,
        "parents": parents,
        "planned_arms": planned_arms,
    }
    print(json.dumps(payload, indent=2))


def verify_tail(root, base, seed):
    plan = read_json(root / "preflight.json")
    parent_info = plan["parents"][f"{base}/s{seed}"]
    tail_dir = root / "runs" / f"tail25-{base}-s{seed}"
    check_deterministic_receipt(tail_dir / "tail" / "rank-0.json")
    ckpt_dir = tail_dir / "nanochat" / "chatsft_checkpoints" / "tail25"
    meta = read_json(ckpt_dir / f"meta_{TAIL_STEP:06d}.json")
    ledger = meta["compute_ledger"]
    assert ledger["stages"][:-1] == parent_info["parent_stages"]
    stage = ledger["stages"][-1]
    assert stage["stage"] == "sft" and stage["step"] == TAIL_STEP
    assert stage["parent"] == f"sft:parent:{PARENT_STEP}"
    assert stage["mixture"] == "gsm8k:16,mbpp:8,tinygsm:0.125"
    assert stage["tokens"] == TAIL_STEP * POSITIONS_SFT
    assert int(stage["flops"]) == plan["tail25_sft_flops"]
    assert int(ledger["train_flops"]) == plan["tail25_total_flops"] <= CAP
    model_path = ckpt_dir / f"model_{TAIL_STEP:06d}.pt"
    assert model_path.stat().st_size > 0
    actual_sha = sha256_file(model_path)
    matched = actual_sha == parent_info["archived_tail25_sha256"]
    print(json.dumps({
        "base": base,
        "seed": seed,
        "tail25_sha256": actual_sha,
        "matches_archived_w38": matched,
        "train_flops": int(ledger["train_flops"]),
    }))


def verify_rl(root, arm, base, seed, math_tokens, code_tokens):
    plan = read_json(root / "preflight.json")
    tail_dir = root / "runs" / f"tail25-{base}-s{seed}"
    tail_meta = read_json(tail_dir / "nanochat" / "chatsft_checkpoints" / "tail25" / f"meta_{TAIL_STEP:06d}.json")
    before = tail_meta["compute_ledger"]

    tag = f"rl-{arm}-{base}-s{seed}"
    ckpt_dir = root / "runs" / f"{arm}-{base}-s{seed}" / "nanochat" / "chatrl_checkpoints" / tag
    metas = sorted(ckpt_dir.glob("meta_*.json"))
    assert metas, f"No RL checkpoints in {ckpt_dir}"
    final_step = max(int(p.stem.split("_")[1]) for p in metas)
    meta = read_json(ckpt_dir / f"meta_{final_step:06d}.json")
    ledger = meta["compute_ledger"]
    assert ledger["stages"][:-1] == before["stages"]
    stage = ledger["stages"][-1]
    assert stage["stage"] == "rl" and stage["step"] == final_step
    assert stage["parent"] == f"sft:tail25:{TAIL_STEP}"
    assert stage["model_tag"] == tag

    expected_sources = []
    if math_tokens > 0:
        expected_sources.extend(SOURCES["math"])
    if code_tokens > 0:
        expected_sources.extend(SOURCES["code"])
    expected_fp = {s: plan["rl_fingerprints"][s] for s in expected_sources}
    assert stage["data"] == {"rl": expected_fp}, (stage["data"], expected_fp)

    if math_tokens > 0:
        assert stage["math_tokens"] >= math_tokens, (stage["math_tokens"], math_tokens)
    else:
        assert stage["math_tokens"] == 0, stage["math_tokens"]
    if code_tokens > 0:
        assert stage["code_tokens"] >= code_tokens, (stage["code_tokens"], code_tokens)
    else:
        assert stage["code_tokens"] == 0, stage["code_tokens"]

    assert (ckpt_dir / f"model_{final_step:06d}.pt").stat().st_size > 0
    total_flops = int(ledger["train_flops"])
    assert ledger["train_flops"] == float(before["train_flops"]) + float(stage["flops"]), (
        ledger["train_flops"], before["train_flops"], stage["flops"]
    )
    if total_flops > CAP:
        print(f"{SCOUT}: {arm} {base} seed {seed} step {final_step} = {total_flops} > {CAP}", file=sys.stderr)
        raise SystemExit(1)
    print(final_step)


def archive_rl(root, arm, base, seed, step, archive):
    tag = f"rl-{arm}-{base}-s{seed}"
    src_dir = root / "runs" / f"{arm}-{base}-s{seed}" / "nanochat" / "chatrl_checkpoints" / tag
    dst_dir = archive / f"{arm}-{base}-s{seed}-r{step}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for name in (f"model_{step:06d}.pt", f"meta_{step:06d}.json"):
        src = src_dir / name
        dst = dst_dir / name
        if not dst.exists():
            dst.hardlink_to(src)
        assert not dst.is_symlink() and src.samefile(dst), dst
        lines.append(f"{sha256_file(dst)}  {name}\n")
    tmp = dst_dir / "SHA256SUMS.tmp"
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(dst_dir / "SHA256SUMS")


def arm_mean_score(root, arm, base):
    scores = []
    for seed in SEEDS:
        run_dir = root / "runs" / f"{arm}-{base}-s{seed}"
        step = int((run_dir / "rl_step").read_text().strip())
        meta = read_json(run_dir / "nanochat" / "chatrl_checkpoints" / f"rl-{arm}-{base}-s{seed}" / f"meta_{step:06d}.json")
        flops = int(meta["compute_ledger"]["train_flops"])
        assert flops <= CAP, f"{arm} {base} s{seed} over cap: {flops}"
        report = check_evaluation(run_dir / "eval.json", run_dir / "eval.predictions.jsonl", flops)
        scores.append(100.0 * report["summary"]["final_score"])
    return sum(scores) / len(scores), scores


def gate_stage2(root):
    gate_path = root / "gate_stage2.json"
    with (root / "gate_stage2.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if gate_path.is_file():
            return read_json(gate_path)
        table = []
        for arm, m_tok, c_tok in STAGE1_ARMS:
            mean_pct, seed_scores = arm_mean_score(root, arm, "w2")
            table.append({
                "arm": arm,
                "math_tokens": m_tok,
                "code_tokens": c_tok,
                "total_tokens": m_tok + c_tok,
                "mean_pct": mean_pct,
                "seed_scores_pct": seed_scores,
            })
        best = max(table, key=lambda r: r["mean_pct"])
        dose = best["total_tokens"]
        assert dose % 2 == 0
        payload = {
            "selected_stage1_arm": best["arm"],
            "selected_stage1_mean_pct": best["mean_pct"],
            "mix_math_tokens": dose // 2,
            "mix_code_tokens": dose // 2,
            "stage1_ranking": sorted(table, key=lambda r: r["mean_pct"], reverse=True),
        }
        write_json(gate_path, payload)
        return payload


def gate_stage3(root):
    gate_path = root / "gate_stage3.json"
    with (root / "gate_stage3.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if gate_path.is_file():
            return read_json(gate_path)
        s2 = read_json(root / "gate_stage2.json")
        candidates = [*STAGE1_ARMS, ("mix-best", s2["mix_math_tokens"], s2["mix_code_tokens"])]
        table = []
        for arm, m_tok, c_tok in candidates:
            mean_pct, seed_scores = arm_mean_score(root, arm, "w2")
            table.append({
                "arm": arm,
                "math_tokens": m_tok,
                "code_tokens": c_tok,
                "mean_pct": mean_pct,
                "seed_scores_pct": seed_scores,
            })
        best = max(table, key=lambda r: r["mean_pct"])
        payload = {
            "selected_w2_arm": best["arm"],
            "selected_w2_mean_pct": best["mean_pct"],
            "math_tokens": best["math_tokens"],
            "code_tokens": best["code_tokens"],
            "w2_ranking": sorted(table, key=lambda r: r["mean_pct"], reverse=True),
        }
        write_json(gate_path, payload)
        return payload


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("root", type=Path)

    p = sub.add_parser("verify-tail")
    p.add_argument("root", type=Path)
    p.add_argument("base")
    p.add_argument("seed", type=int)

    p = sub.add_parser("verify-rl")
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("base")
    p.add_argument("seed", type=int)
    p.add_argument("math_tokens", type=int)
    p.add_argument("code_tokens", type=int)

    p = sub.add_parser("archive-rl")
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("base")
    p.add_argument("seed", type=int)
    p.add_argument("step", type=int)
    p.add_argument("archive", type=Path)

    p = sub.add_parser("gate-stage2")
    p.add_argument("root", type=Path)

    p = sub.add_parser("gate-stage3")
    p.add_argument("root", type=Path)

    args = parser.parse_args()
    if args.cmd == "preflight":
        preflight(args.root)
    elif args.cmd == "verify-tail":
        verify_tail(args.root, args.base, args.seed)
    elif args.cmd == "verify-rl":
        verify_rl(args.root, args.arm, args.base, args.seed, args.math_tokens, args.code_tokens)
    elif args.cmd == "archive-rl":
        archive_rl(args.root, args.arm, args.base, args.seed, args.step, args.archive)
    elif args.cmd == "gate-stage2":
        d = gate_stage2(args.root)
        print(d["mix_math_tokens"], d["mix_code_tokens"], d["selected_stage1_arm"])
    elif args.cmd == "gate-stage3":
        d = gate_stage3(args.root)
        print(d["math_tokens"], d["code_tokens"], d["selected_w2_arm"])


if __name__ == "__main__":
    main()
