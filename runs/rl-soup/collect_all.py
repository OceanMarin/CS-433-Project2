"""Full W53 collector across screen, gated r03, and code-RL extension r04-r07."""

from collections import Counter
from pathlib import Path
from statistics import stdev
import json
import os
import sys

import numpy as np

import study
from report import LABELS, evaluation, item_intervals, run_means
from soup import CAP, metadata, read, sha


def run_rl_final_only(root, ext_plan, slot):
    """Run one extension RL slot and evaluate ONLY the final checkpoint (no midpoint eval)."""
    spec = ext_plan["rl_runs"][int(slot)]
    tag = spec["tag"]
    rep = spec["replicate"]
    done = root / "results" / f"{tag}.done"
    if done.exists():
        print(f"RL slot {slot} ({tag}) already done.")
        return

    out = root / "runs" / tag
    data = out / "nanochat"
    (data / "chatsft_checkpoints").mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer", "data"):
        link = data / name
        if not link.is_symlink():
            link.symlink_to(root / "nanochat" / name)
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(data))

    ctrl_tag = f"no-rl-control-r0{rep}"
    ctrl_dir = root / "soups" / ctrl_tag / "nanochat/chatsft_checkpoints" / ctrl_tag
    link = data / "chatsft_checkpoints" / ctrl_tag
    if not link.is_symlink():
        link.symlink_to(ctrl_dir)
    ctrl_meta = read(ctrl_dir / "meta_000000.json")
    expected_rl_sources = {k: ext_plan["rl_fingerprints"][k] for k in ("tinygsm", "mbpp")}

    import subprocess
    cmd = [
        sys.executable, "-m", "scripts.chat_rl", "--source", "sft",
        "--model-tag", ctrl_tag, "--model-step", "0", "--output-tag", tag,
        "--math-tokens", str(spec["math"]), "--code-tokens", str(spec["code"]),
        "--save-every", "200",
    ]
    with (out / "rl.log").open("w") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    rows = study.audit_rl_checkpoints(
        data / "chatrl_checkpoints" / tag, ctrl_meta["compute_ledger"]["stages"],
        f"sft:{ctrl_tag}:0", tag, expected_rl_sources, spec["math"], spec["code"],
    )
    for step, m in rows.items():
        assert m["compute_ledger"]["train_flops"] <= CAP, (
            f"Mid-run cap exceeded at step {step}: {m['compute_ledger']['train_flops']}"
        )
    final_step = max(rows)
    final_meta = rows[final_step]
    final_stage = final_meta["compute_ledger"]["stages"][-1]
    assert final_stage["code_tokens"] >= spec["code"]
    final_flops = final_meta["compute_ledger"]["train_flops"]
    if final_flops > CAP:
        raise RuntimeError(f"{tag} final step {final_step} exceeded strict 3e18 CAP: {final_flops}")

    stem = root / "results" / tag
    study.eval_capture(env, f"rl:{tag}:{final_step}", stem)
    study.rl_evaluation(stem, f"rl:{tag}:{final_step}", final_flops, final_stage["flops"],
                        ext_plan["design"]["eval_config"], [])
    weight_path = study.rl_ckpt(out, tag, final_step)
    study.publish_checkpoint(weight_path, tag, {
        "arm": spec["arm"],
        "replicate": rep,
        "kind": spec["kind"],
        "final_step": final_step,
        "mid_step": None,
        "status": "within strict cap",
        "train_flops": final_flops,
        "rl_flops": final_stage["flops"],
        "math_tokens": final_stage["math_tokens"],
        "code_tokens": final_stage["code_tokens"],
        "start_checkpoint": str(ctrl_dir / "model_000000.pt"),
        "start_sha256": sha(ctrl_dir / "model_000000.pt"),
        "sha256": sha(weight_path),
        "compute_ledger": final_meta["compute_ledger"],
    })
    done.touch()
    print(f"Completed and published {tag} (final only)")


def summarize_panel(label, reps, loaded, w41b_items, w41b_mean, w41b_runs):
    panel = [loaded[("soup-then-rl-code" if "code" in label else label, r)]["scores"] for r in reps]
    ctrl_panel = [loaded[("no-rl-control", r)]["scores"] for r in reps]
    arm_scores = run_means(panel)
    ctrl_scores = run_means(ctrl_panel)
    arm_mean = arm_scores.mean(axis=0)
    ctrl_mean = ctrl_scores.mean(axis=0)
    sd = 100 * stdev(arm_scores[:, 0]) if len(reps) >= 2 else 0.0
    ctrl_sd = 100 * stdev(ctrl_scores[:, 0]) if len(reps) >= 2 else 0.0
    by_item_ctrl = [np.mean(a, axis=0) - np.mean(b, axis=0) for a, b in zip(zip(*panel), zip(*ctrl_panel))]
    ci_ctrl = item_intervals([x[None, :] for x in by_item_ctrl])
    by_item_w41b = [np.mean(a, axis=0)[None, :] - ref for a, ref in zip(zip(*panel), w41b_items)]
    ci_w41b = item_intervals(by_item_w41b)
    return {
        "reps": reps, "arm_mean": arm_mean, "ctrl_mean": ctrl_mean, "sd": sd, "ctrl_sd": ctrl_sd,
        "ci_ctrl": ci_ctrl, "ci_w41b": ci_w41b, "w41b_mean": w41b_mean,
    }


def main(root):
    plan = read(root / "plan.json")
    ext_path = root / "extend-plan.json"
    ext_plan = read(ext_path) if ext_path.exists() else {"rl_runs": [], "controls": []}
    config = plan["design"]["eval_config"]
    index = []
    w41b_runs = study.w41b_reference(config, index)
    w41b_items = [np.mean(values, axis=0) for values in zip(*w41b_runs, strict=True)]
    w41b_means = run_means(w41b_runs)
    w41b_mean = w41b_means.mean(axis=0)

    arm_order = ["no-rl-control", *(a[0] for a in study.RL_ARMS)]
    all_reps = (1, 2, 3, 4, 5, 6, 7)
    loaded, mid_loaded = {}, {}
    for rep in all_reps:
        for arm in arm_order:
            tag = f"{arm}-r0{rep}"
            res = study.load_arm_result(root, plan, tag, config, index)
            if res is not None:
                loaded[(arm, rep)] = res
            mid_stem = root / "results" / f"{tag}-mid"
            if mid_stem.with_suffix(".json").is_file():
                mid_report = read(mid_stem.with_suffix(".json"))
                mid_scores = study.rl_evaluation(
                    mid_stem, mid_report["model"], mid_report["budget"]["total_flops"],
                    mid_report["budget"]["rl_flops"], config, index,
                )
                mid_loaded[(arm, rep)] = {"scores": mid_scores, "report": mid_report}

    gate_file = root / "gate.json"
    decisions = read(gate_file) if gate_file.exists() else {}

    print("# W53 Complete Status & Results\n")
    print(f"- **W41b split2 reference:** {w41b_mean[0]:.2%} "
          f"({', '.join(f'{x:.2%}' for x in w41b_means[:, 0])}, SD {100 * w41b_means[:, 0].std(ddof=1):.2f} pp).\n")

    print("## Per-replicate scores and exact ledgers\n")
    print("| Arm | Rep | Stage | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Math RL tok | Code RL tok | Total FLOPs | FLOPs/RL tok |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rep in (1, 2, 3):
        print(f"| W41b split2 | {rep} | final | " + " | ".join(f"{x:.2%}" for x in w41b_means[rep - 1]) +
              f" | 0 | 0 | {study.W41B_SPLIT2_FLOPS:,} | — |")

    for arm in arm_order:
        reps_for_arm = all_reps if arm in ("no-rl-control", "soup-then-rl-code") else (1, 2, 3)
        for rep in reps_for_arm:
            res = loaded.get((arm, rep))
            if res is None:
                if rep == 3 and arm in decisions and not decisions[arm]["passed"]:
                    state = "Screened out"
                elif arm == "soup-then-rl-code" and rep == 5:
                    state = "Pending (6h rerun)"
                elif rep <= 3:
                    state = "Pending"
                else:
                    continue
                print(f"| {arm} | {rep} | final | {state} | — | — | — | — | — | — | — | — |")
                continue
            means = run_means([res["scores"]])[0]
            b = res["report"]["budget"]
            info = res["info"]
            if arm == "no-rl-control":
                mtok, ctok, rate_str = 0, 0, "—"
            elif info["kind"] == "soup_then_rl":
                mtok, ctok = int(info["math_tokens"]), int(info["code_tokens"])
                rate_str = f"{info['rl_flops'] / (mtok + ctok):,.0f}"
            else:
                mtok = sum(int(x["math_tokens"]) for x in info["ingredients"])
                ctok = sum(int(x["code_tokens"]) for x in info["ingredients"])
                rate_str = f"{info['rl_flops'] / (mtok + ctok):,.0f}"
            print(f"| {arm} | {rep} | final | " + " | ".join(f"{x:.2%}" for x in means) +
                  f" | {mtok:,} | {ctok:,} | {int(b['total_flops']):,} | {rate_str} |")
            mid = mid_loaded.get((arm, rep))
            if mid is not None:
                m_means = run_means([mid["scores"]])[0]
                mb = mid["report"]["budget"]
                print(f"| {arm} | {rep} | mid (~20M) | " + " | ".join(f"{x:.2%}" for x in m_means) +
                      f" | — | — | {int(mb['total_flops']):,} | — |")

    print("\n## Paired arm comparisons (all completed replicates per arm)\n")
    print("| Arm | Reps | Metric | Arm mean | Arm SD (pp) | Control mean | Δ vs ctrl (pp) | Ctrl item 95% CI | W41b mean | Δ vs W41b (pp) | W41b item 95% CI |")
    print("|---|---|---|---:|---:|---:|---:|---|---:|---:|---|")
    for arm in arm_order:
        reps = sorted(rep for (a, rep) in loaded if a == arm)
        if not reps:
            continue
        panel = [loaded[(arm, r)]["scores"] for r in reps]
        arm_scores = run_means(panel)
        arm_mean = arm_scores.mean(axis=0)
        sd_str = lambda i: f"{100 * stdev(arm_scores[:, i]):.2f}" if len(reps) >= 2 else "—"
        if arm != "no-rl-control" and all((("no-rl-control", r) in loaded) for r in reps):
            ctrl_panel = [loaded[("no-rl-control", r)]["scores"] for r in reps]
            ctrl_mean = run_means(ctrl_panel).mean(axis=0)
            by_item = [np.mean(a, axis=0) - np.mean(b, axis=0) for a, b in zip(zip(*panel), zip(*ctrl_panel))]
            ci_ctrl = item_intervals([x[None, :] for x in by_item])
        else:
            ctrl_mean, ci_ctrl = None, None
        by_item_w41b = [np.mean(a, axis=0)[None, :] - ref for a, ref in zip(zip(*panel), w41b_items)]
        ci_w41b = item_intervals(by_item_w41b)
        rep_str = ",".join(map(str, reps))
        for i, label in enumerate(LABELS):
            c_str = f"{ctrl_mean[i]:.2%}" if ctrl_mean is not None else "—"
            dc_str = f"{100 * (arm_mean[i] - ctrl_mean[i]):+.2f}" if ctrl_mean is not None else "—"
            ci_c_str = f"[{100*ci_ctrl[i,0]:+.2f}, {100*ci_ctrl[i,1]:+.2f}]" if ci_ctrl is not None else "—"
            print(f"| {arm} | {rep_str} (n={len(reps)}) | {label} | {arm_mean[i]:.2%} | {sd_str(i)} | "
                  f"{c_str} | {dc_str} | {ci_c_str} | {w41b_mean[i]:.2%} | "
                  f"{100 * (arm_mean[i] - w41b_mean[i]):+.2f} | [{100*ci_w41b[i,0]:+.2f}, {100*ci_w41b[i,1]:+.2f}] |")

    # Dedicated soup-then-rl-code summary panels
    print("\n## `soup-then-rl-code` panel summaries\n")
    ext_reps = [r for r in (1, 2, 4, 5, 6, 7) if ("soup-then-rl-code", r) in loaded]
    all_code_reps = sorted(r for (a, r) in loaded if a == "soup-then-rl-code")
    ext_title = (
        "Six-soup extension panel (r01, r02, r04-r07)"
        if len(ext_reps) == 6
        else "Extension panel so far (r01, r02, r04-r07; r05 pending)"
    )
    for title, reps in (
        (ext_title, ext_reps),
        ("All completed soup-then-rl-code replicates (incl. gated r03)", all_code_reps),
    ):
        if not reps:
            continue
        s = summarize_panel("soup-then-rl-code", reps, loaded, w41b_items, w41b_mean, w41b_runs)
        print(f"### {title} (`reps = {reps}`, `n = {len(reps)}`)\n")
        print(f"- Overall mean: **{s['arm_mean'][0]:.2%}** (SD **{s['sd']:.2f} pp**) vs matched `no-rl-control` **{s['ctrl_mean'][0]:.2%}** (SD **{s['ctrl_sd']:.2f} pp**), "
              f"paired Δ **+{100*(s['arm_mean'][0]-s['ctrl_mean'][0]):.2f} pp** (item 95% CI **[{100*s['ci_ctrl'][0,0]:+.2f}, {100*s['ci_ctrl'][0,1]:+.2f}]**); "
              f"vs W41b `split2` (**47.76%**): **+{100*(s['arm_mean'][0]-w41b_mean[0]):.2f} pp** (item 95% CI **[{100*s['ci_w41b'][0,0]:+.2f}, {100*s['ci_w41b'][0,1]:+.2f}]**).\n")
        print("| Metric | `soup-then-rl-code` | `no-rl-control` | Δ vs ctrl (pp) | Ctrl item 95% CI | W41b `split2` | Δ vs W41b (pp) | W41b item 95% CI |")
        print("|---|---:|---:|---:|---|---:|---:|---|")
        for i, label in enumerate(LABELS):
            print(f"| {label} | {s['arm_mean'][i]:.2%} | {s['ctrl_mean'][i]:.2%} | "
                  f"{100*(s['arm_mean'][i]-s['ctrl_mean'][i]):+.2f} | [{100*s['ci_ctrl'][i,0]:+.2f}, {100*s['ci_ctrl'][i,1]:+.2f}] | "
                  f"{w41b_mean[i]:.2%} | {100*(s['arm_mean'][i]-w41b_mean[i]):+.2f} | [{100*s['ci_w41b'][i,0]:+.2f}, {100*s['ci_w41b'][i,1]:+.2f}] |")
        print()

    # Arithmetic calculator call diagnostics
    neg_ids = study.arithmetic_neg_sub_ids()
    print("## Arithmetic calculator call behaviour (200 items/rep; 24 negative-subtraction items/rep)\n")
    print("| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arm_order:
        reps = sorted(rep for (a, rep) in loaded if a == arm)
        if not reps:
            continue
        c = Counter()
        for rep in reps:
            res = loaded[(arm, rep)]
            calls = res["calls"]
            for row in res["preds"]:
                if row["subset"] != "arithmetic":
                    continue
                iid = row["id"]
                info = calls[iid]
                called = info["calls"] > 0
                c["n"] += 1
                c["correct"] += int(row["correct"])
                c["called"] += int(called)
                c["total_calls"] += info["calls"]
                c["returned"] += info["returned"]
                c["correct_called"] += int(row["correct"] and called)
                c["uncalled"] += int(not called)
                c["correct_uncalled"] += int(row["correct"] and not called)
                if iid in neg_ids:
                    c["neg_n"] += 1
                    c["neg_called"] += int(called)
                    c["neg_correct"] += int(row["correct"])
        n = c["n"]
        acc_called = f"{100 * c['correct_called'] / c['called']:.1f}%" if c["called"] else "—"
        acc_uncalled = f"{100 * c['correct_uncalled'] / c['uncalled']:.1f}%" if c["uncalled"] else "—"
        print(f"| {arm} | {len(reps)} | {100 * c['correct'] / n:.2f}% | "
              f"{c['called']}/{n} ({100 * c['called'] / n:.1f}%) | {c['total_calls']} | {c['returned']} | "
              f"{acc_called} | {acc_uncalled} | {c['neg_called']}/{c['neg_n']} | "
              f"{100 * c['neg_correct'] / c['neg_n']:.1f}% |")

    # Mid-run cap check across all code-RL runs
    print("\n## Mid-run 3e18 cap check across all `soup-then-rl-code` saved checkpoints\n")
    print("| Replicate | Step | Code tokens | `C_RL` (FLOPs) | Total FLOPs | % of `3e18` | <= `3e18` |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for rep in (1, 2, 3, 4, 5, 6, 7):
        tag = f"soup-then-rl-code-r0{rep}"
        ckpt_dir = root / "runs" / tag / "nanochat/chatrl_checkpoints" / tag
        if not ckpt_dir.exists():
            continue
        for mp in sorted(ckpt_dir.glob("meta_*.json")):
            m = read(mp)
            st = m["compute_ledger"]["stages"][-1]
            tot = int(m["compute_ledger"]["train_flops"])
            ok = "OK" if tot <= CAP else "OVER"
            print(f"| r0{rep} | {st['step']} | {int(st['code_tokens']):,} | {int(st['flops']):,} | {tot:,} | {100*tot/CAP:.3f}% | {ok} |")

    print("\n## Gate status\n")
    for arm, d in decisions.items():
        verdict = "PASSED -> r03 ran" if d["passed"] else "Screened out"
        print(f"- `{arm}`: 2-rep mean {d['mean']:.2%} (vs control {100 * d['delta_vs_control']:+.2f} pp) — **{verdict}**")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
