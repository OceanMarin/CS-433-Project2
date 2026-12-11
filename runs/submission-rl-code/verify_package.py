"""Verify packaged W53 soup-then-rl-code-r02 ledger, SHA-256s, and mid-run FLOP cap."""

import hashlib
import json
from math import isclose
from pathlib import Path
import sys

from nanochat.compute import TOTAL_BUDGET_FLOPS, budget_report, train_flops_by_term

CAP = 3_000_000_000_000_000_000


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(w53_root, pkg_dir):
    w53_root, pkg_dir = Path(w53_root), Path(pkg_dir)

    print("=== 1. Mid-run strict 3e18 cap check across all saved code-RL checkpoints ===")
    for rep in (1, 2):
        tag = f"soup-then-rl-code-r0{rep}"
        ckpt_dir = w53_root / "runs" / tag / "nanochat/chatrl_checkpoints" / tag
        for meta_path in sorted(ckpt_dir.glob("meta_*.json")):
            meta = json.loads(meta_path.read_text())
            ledger = meta["compute_ledger"]
            rl_stage = ledger["stages"][-1]
            tot = ledger["train_flops"]
            assert tot <= CAP, f"{tag} step {rl_stage['step']} exceeded strict cap: {tot}"
            print(f"  {tag} step={rl_stage['step']:4d} | code_tokens={int(rl_stage['code_tokens']):10,d} | "
                  f"C_RL={rl_stage['flops']:,.0f} | total={tot:,.0f} ({100*tot/CAP:.3f}%) | <= 3e18: OK")

    print("\n=== 2. Packaged policy strict ledger and SHA-256 verification ===")
    policy_dir = pkg_dir / "policy"
    weights = sorted(policy_dir.glob("model_*.pt"))
    metas = sorted(policy_dir.glob("meta_*.json"))
    assert len(weights) == 1 and len(metas) == 1
    w_path, m_path = weights[0], metas[0]
    archive_dir = Path("/scratch/bche/results/checkpoints/rl/rl-soup/soup-then-rl-code-r02")
    assert sha256(w_path) == sha256(archive_dir / w_path.name)
    assert sha256(m_path) == sha256(archive_dir / m_path.name)

    meta = json.loads(m_path.read_text())
    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    assert [s["stage"] for s in stages] == ["base_train", "sft", "sft", "sft", "sft", "rl"]
    uids = [s["uid"] for s in stages]
    assert len(set(uids)) == 6

    base_flops = stages[0]["flops"]
    sft_flops = sum(s["flops"] for s in stages[1:5])
    rl_stage = stages[5]
    rl_flops = rl_stage["flops"]
    assert base_flops == 2_830_116_177_932_451_840
    assert sft_flops == 107_988_916_859_043_840
    assert rl_stage["math_tokens"] == 0 and int(rl_stage["code_tokens"]) == 40_014_516
    assert rl_stage["rollout_flops"] > 0 and rl_flops > rl_stage["rollout_flops"]
    # Confirm RL ledger is measured (not 1.35 * estimate_flops * tokens)
    planned_approx = rl_stage["code_tokens"] * 1.35 * 1_139_543_640
    assert abs(rl_flops - planned_approx) > 1e14, "RL FLOPs suspiciously close to planned constant"
    exact_sum = sum(s["flops"] for s in stages)
    assert isclose(ledger["train_flops"], exact_sum, rel_tol=0, abs_tol=1024)
    assert ledger["train_flops"] <= CAP and exact_sum <= CAP
    terms = train_flops_by_term([meta])
    rep = budget_report(terms, data_flops=0.0, budget=TOTAL_BUDGET_FLOPS)
    assert rep["total_flops"] <= CAP

    print(f"  Packaged file: {w_path.name} (SHA-256: {sha256(w_path)})")
    print(f"  C_pretrain:    {base_flops:,.0f}")
    print(f"  C_SFT:         {sft_flops:,.0f} (4 stages: 457+25+457+25 = 964 updates)")
    print(f"  C_RL:          {rl_flops:,.0f} (measured: rollout={rl_stage['rollout_flops']:,.0f} + PG={rl_flops - rl_stage['rollout_flops']:,.0f}; 40,014,516 code tokens)")
    print(f"  C_total:       {exact_sum:,.0f} ({100*exact_sum/CAP:.4f}% of 3e18; headroom {CAP - exact_sum:,.0f} FLOPs)")
    print(f"  Strict <= 3e18 (no tolerance): OK")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
