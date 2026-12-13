"""Prepare, run, and report W65: shifting ~10M RL tokens into SFT (520+25 split2 + 30M code RL)."""

from collections import Counter
from fractions import Fraction
import json
from math import isclose
import os
from pathlib import Path
import socket
from statistics import stdev
import subprocess
import sys

import numpy as np

from design import FULL_HORIZON, FULL_PARENT, RATE, W41, stage_total, status
from report import LABELS, SUBSETS, item_intervals, run_means
from soup import (BASE, BASE_SHA, CAP, POSITIONS, average, ckpt, metadata,
                  read, sha, stages, union_stage_records, write)


BASE_FLOPS = 2_830_116_177_932_451_840
PARENT_UPDATES = 520
PARENT_HORIZON = round(Fraction(FULL_HORIZON * PARENT_UPDATES, FULL_PARENT))  # 815
TAIL_UPDATES = 25
TAIL_HORIZON = 150
SFT_UPDATES = 2 * (PARENT_UPDATES + TAIL_UPDATES)  # 1,090
SOUP_FLOPS = BASE_FLOPS + SFT_UPDATES * RATE  # 2,952,219,828,737,802,240

PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"

TARGET_CODE_TOKENS = 30_000_000
MEASURED_RL_RATE = 1_508_000_000
RL_MARGIN = 1.025

# Exact seeds of W53 replicates r01, r02, r04 for 1-to-1 pairing.
PAIRS = (
    (1, (53101, 53102)),
    (2, (53201, 53202)),
    (4, (53401, 53402)),
)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def rl_ckpt(root_dir, tag, step):
    return root_dir / "nanochat/chatrl_checkpoints" / tag / f"model_{step:06d}.pt"


def verify_evaluation(stem, model, expected_total, expected_rl, config, index):
    stem = Path(stem)
    report = read(stem.with_suffix(".json"))
    assert (report["model"], report["suite"], report["config"]) == (model, "data/val", config), (
        report["model"], model
    )
    budget = report["budget"]
    assert budget["data_flops"] == 0
    assert budget["within_budget"] and budget["total_flops"] <= CAP
    assert isclose(budget["total_flops"], expected_total, rel_tol=0, abs_tol=4096), (
        budget["total_flops"], expected_total
    )
    assert isclose(budget["rl_flops"], expected_rl, rel_tol=0, abs_tol=4096), (
        budget["rl_flops"], expected_rl
    )
    rows = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text().splitlines()]
    assert report["summary"]["num_problems"] == len(rows) == sum(SUBSETS.values())
    keys = {(row["family"] + "/" + row["subset"], row["id"]) for row in rows}
    assert len(keys) == len(rows)
    item_scores = {(row["family"] + "/" + row["subset"], row["id"]): bool(row["correct"]) for row in rows}
    if not index:
        for subset, length in SUBSETS.items():
            index.append(sorted(key for key in keys if key[0] == subset))
            assert len(index[-1]) == length
    assert keys == {key for group in index for key in group}
    result = tuple(np.array([item_scores[key] for key in group], dtype=float) for group in index)
    means = [float(values.mean()) for values in result]
    for subset, accuracy in zip(SUBSETS, means, strict=True):
        assert isclose(report["summary"]["subsets"][subset]["accuracy"], accuracy)
    assert isclose(report["summary"]["final_score"], np.mean(means))
    return result


def compute_strict_ledger(unit_flops, cost_per_token, target_tokens):
    measured_rl_flops = round(target_tokens * MEASURED_RL_RATE)
    measured_margin_rl_flops = round(target_tokens * MEASURED_RL_RATE * RL_MARGIN)
    planned_rl_flops = round(target_tokens * cost_per_token * unit_flops)
    planned_margin_rl_flops = round(planned_rl_flops * RL_MARGIN)
    return {
        "target_tokens": target_tokens,
        "soup_flops": SOUP_FLOPS,
        "headroom_before_rl": CAP - SOUP_FLOPS,
        "measured_rate_est": MEASURED_RL_RATE,
        "safety_margin": RL_MARGIN,
        "measured_rl_flops": measured_rl_flops,
        "measured_margin_rl_flops": measured_margin_rl_flops,
        "measured_margin_total_flops": SOUP_FLOPS + measured_margin_rl_flops,
        "planned_rl_flops": planned_rl_flops,
        "planned_total_flops": SOUP_FLOPS + planned_rl_flops,
        "planned_margin_total_flops": SOUP_FLOPS + planned_margin_rl_flops,
    }


def prepare(root):
    import torch
    from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.rl import COST_PER_TOKEN, PROBLEM_SOURCES, excluded_problems
    from scripts.evaluate import OFFICIAL_CONFIG
    from scripts.plan_budget import cost as plan_cost, print_report as print_budget_report

    design = read(W41 / "plan.json")["design"]
    assert OFFICIAL_CONFIG == design["eval_config"]
    with torch.device("meta"):
        model = GPT(GPTConfig(**design["model_config"]))
    unit_flops = model.estimate_flops()
    assert unit_flops * POSITIONS == RATE == design["flops_per_update"]

    base = {
        "path": str(BASE),
        "sha256": sha(BASE),
        "meta_sha256": sha(metadata(BASE)),
    }
    assert base["sha256"] == BASE_SHA
    assert (root / "nanochat/base_checkpoints/w2/model_004737.pt").resolve() == BASE.resolve()
    base_ledger = stages(read(metadata(BASE)))
    assert base_ledger == design["base_ledger"]["stages"]
    assert stage_total(base_ledger) == BASE_FLOPS == unit_flops * base_ledger[0]["tokens"]

    # Choose token target <= 30M so BOTH (1.508e9 + 2.5% margin) AND scripts.plan_budget stay <= 3e18.
    target_tokens = TARGET_CODE_TOKENS
    strict_ledger = compute_strict_ledger(unit_flops, COST_PER_TOKEN, target_tokens)
    while (strict_ledger["measured_margin_total_flops"] > CAP
           or strict_ledger["planned_total_flops"] > CAP):
        target_tokens -= 500_000
        strict_ledger = compute_strict_ledger(unit_flops, COST_PER_TOKEN, target_tokens)

    d14_spec = {"depth": 14, "aspect_ratio": 64, "head_dim": 128, "max_seq_len": 1024, "window_pattern": "L"}
    ctrl_plan = {
        "models": {"policy": d14_spec},
        "train": [
            {"model": "policy", "stage": "pretraining", "tokens": 4737 * 524_288},
            {"model": "policy", "stage": "sft", "steps": SFT_UPDATES, "batch_size": 96},
        ],
    }
    rl_plan = {
        "models": {"policy": d14_spec},
        "train": [
            {"model": "policy", "stage": "pretraining", "tokens": 4737 * 524_288},
            {"model": "policy", "stage": "sft", "steps": SFT_UPDATES, "batch_size": 96},
            {"model": "policy", "stage": "rl", "math_tokens": 0, "code_tokens": target_tokens},
        ],
    }
    ctrl_report = plan_cost(ctrl_plan, budget=CAP)
    rl_report = plan_cost(rl_plan, budget=CAP)
    assert ctrl_report["total"] == SOUP_FLOPS <= CAP
    assert isclose(rl_report["rows"][2][3], strict_ledger["planned_rl_flops"], rel_tol=0, abs_tol=1)
    assert rl_report["total"] <= CAP and strict_ledger["measured_margin_total_flops"] <= CAP

    print("=== Strict Ledger Verification (W65: 520+25 split2 + code RL) ===")
    print_budget_report(rl_plan, rl_report)
    print(f"\nPre-RL soup FLOPs:             {SOUP_FLOPS:,} ({100 * SOUP_FLOPS / CAP:.3f}% of B)")
    print(f"Remaining headroom for RL:     {CAP - SOUP_FLOPS:,} FLOPs")
    print(f"Measured RL rate (1.508e9)     : {strict_ledger['measured_rl_flops']:,} FLOPs for {target_tokens:,} tok")
    print(f"Measured rate + 2.5% margin    : {strict_ledger['measured_margin_rl_flops']:,} FLOPs "
          f"-> total {strict_ledger['measured_margin_total_flops']:,} "
          f"(headroom {CAP - strict_ledger['measured_margin_total_flops']:,})")
    print(f"plan_budget + 2.5% margin total: {strict_ledger['planned_margin_total_flops']:,} "
          f"(headroom {CAP - strict_ledger['planned_margin_total_flops']:,})")

    # Verify SFT and RL manifests.
    sft_dir = root / "nanochat/data/sft"
    for sources in design["data"].values():
        for name, digest in sources.items():
            assert read(sft_dir / name / "manifest.json")["fingerprint"] == digest
    rl_fingerprints = fingerprints(("gsm8k", "mbpp", "tinygsm"), "rl")
    for source in rl_fingerprints:
        manifest = read_manifest(source, "rl")
        assert manifest["spec"] == PROBLEM_SOURCES[source]
        assert manifest["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))

    # Verify W53 paired baseline data exists read-only.
    index = []
    w53_scores = load_w53_paired(OFFICIAL_CONFIG, index)
    w53_rl_means = run_means([w53_scores[("w53-code", r)]["scores"] for r, _ in PAIRS])[:, 0]
    w53_ctrl_means = run_means([w53_scores[("w53-ctrl", r)]["scores"] for r, _ in PAIRS])[:, 0]
    print(f"\nVerified paired W53 (r01, r02, r04): code RL {w53_rl_means.mean():.2%} "
          f"({', '.join(f'{x:.2%}' for x in w53_rl_means)}) vs ctrl {w53_ctrl_means.mean():.2%}")

    # Verify exact seeds against W53 plan/extend-plan.
    w53_root = Path(os.environ["W65_W53"])
    w53_plan = read(w53_root / "plan.json")
    w53_ext = read(w53_root / "extend-plan.json")
    w53_seed_map = {}
    for ctrl in w53_plan["controls"] + w53_ext["controls"]:
        w53_seed_map[ctrl["replicate"]] = tuple(ctrl["seeds"])
    for rep, seeds in PAIRS:
        assert w53_seed_map[rep] == seeds, (rep, seeds, w53_seed_map[rep])

    branches, controls, rl_runs = [], [], []
    for rep, seeds in PAIRS:
        for b_idx, seed in enumerate(seeds, 1):
            branches.append({
                "replicate": rep,
                "branch": b_idx,
                "seed": seed,
                "label": f"r0{rep}-b{b_idx}",
                "parent_updates": PARENT_UPDATES,
                "parent_horizon": PARENT_HORIZON,
                "tail_updates": TAIL_UPDATES,
                "tail_horizon": TAIL_HORIZON,
                "lineage_flops": BASE_FLOPS + (PARENT_UPDATES + TAIL_UPDATES) * RATE,
            })
        controls.append({
            "replicate": rep,
            "arm": "no-rl-control",
            "tag": f"no-rl-control-r0{rep}",
            "seeds": list(seeds),
            "parent_updates": PARENT_UPDATES,
            "tail_updates": TAIL_UPDATES,
            "flops": SOUP_FLOPS,
        })
        rl_runs.append({
            "replicate": rep,
            "arm": "rl-soup-520",
            "tag": f"rl-soup-520-r0{rep}",
            "kind": "soup_then_rl",
            "math": 0,
            "code": target_tokens,
            "total_rl_tokens": target_tokens,
            "start_flops": SOUP_FLOPS,
            "planned_rl_flops": strict_ledger["planned_rl_flops"],
            "planned_total_flops": strict_ledger["planned_total_flops"],
        })

    plan = {
        "design": design,
        "base": base,
        "base_flops": BASE_FLOPS,
        "rate_flops": RATE,
        "unit_flops": unit_flops,
        "parent_updates": PARENT_UPDATES,
        "parent_horizon": PARENT_HORIZON,
        "tail_updates": TAIL_UPDATES,
        "tail_horizon": TAIL_HORIZON,
        "sft_updates": SFT_UPDATES,
        "soup_flops": SOUP_FLOPS,
        "strict_ledger": strict_ledger,
        "rl_fingerprints": rl_fingerprints,
        "branches": branches,
        "controls": controls,
        "rl_runs": rl_runs,
    }
    write(root / "plan.json", plan)
    print(f"Wrote plan.json: {len(branches)} SFT branches, {len(controls)} controls, {len(rl_runs)} RL runs.")


def sft_branch(root, plan, idx):
    branch = plan["branches"][idx]
    label = branch["label"]
    out = root / "branches" / label
    ready_file = out / "ready.json"
    if ready_file.exists():
        info = read(ready_file)
        assert sha(Path(info["tail"]["path"])) == info["tail"]["sha256"]
        print(f"Reusing verified SFT branch {label}.")
        return

    out.mkdir(parents=True, exist_ok=True)
    data = out / "nanochat"
    data.mkdir(exist_ok=True)
    for name in ("tokenizer", "data", "base_checkpoints"):
        link = data / name
        if not link.is_symlink():
            link.symlink_to(root / "nanochat" / name)

    w42 = Path(os.environ["W65_W42"])
    shared = w42 / "shared"
    seed = branch["seed"]
    steps = branch["parent_updates"]
    horizon = branch["parent_horizon"]

    def run_sft(stage_tag, wrapper, args_list):
        receipt_dir = out / stage_tag
        receipt_dir.mkdir(exist_ok=True)
        env = dict(os.environ, NANOCHAT_BASE_DIR=str(data), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   W27_RECEIPT_DIR=str(receipt_dir), W38_PARENT_SEQUENCE="512", W38_ROOT=str(w42))
        torchrun = str(Path(sys.executable).with_name("torchrun"))
        cmd = [
            torchrun, "--standalone", "--nproc_per_node=1", "--master_port", str(free_port()),
            "--", str(shared / "adapter.py"), "deterministic", str(shared / "trainer.py"),
            "--", str(shared / wrapper), "--seed", str(seed), "--load-optimizer", "0",
            "--val-every", "-1", "--run", "dummy", *args_list,
        ]
        logfile = out / f"{stage_tag}.log"
        with logfile.open("w") as log:
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        receipt = receipt_dir / "rank-0.json"
        strict = read(receipt)
        assert strict["gpu"] == "NVIDIA L40S" and strict["world_size"] == 1
        assert strict["deterministic"] and strict["math_sdp"] and not strict["deterministic_warn_only"]
        assert not any(strict[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
        assert f"SFT seed: {seed};" in logfile.read_text()
        return receipt

    parent_pt = ckpt(out, "parent", steps)
    if not parent_pt.exists():
        p_receipt = run_sft("parent", "parent_rows.py", [
            "--source", "base", "--model-tag", "w2", "--model-step", "4737", "--output-tag", "parent",
            "--max-seq-len", "512", "--device-batch-size", "12", "--batch-size", "192",
            "--mixture", PARENT_MIX, "--num-iterations", str(horizon), "--stop-after", str(steps),
            "--init-lr-frac", "0.8", "--save-every", "-1",
        ])
    else:
        p_receipt = out / "parent/rank-0.json"

    tail_pt = ckpt(out, "tail", TAIL_UPDATES)
    if not tail_pt.exists():
        t_receipt = run_sft("tail", "w5-trainer.py", [
            "--source", "sft", "--model-tag", "parent", "--model-step", str(steps), "--output-tag", "tail",
            "--max-seq-len", "192", "--device-batch-size", "32", "--batch-size", "512",
            "--mixture", TAIL_MIX, "--num-iterations", str(TAIL_HORIZON), "--stop-after", str(TAIL_UPDATES),
            "--save-every", str(TAIL_UPDATES), "--init-lr-frac", "0.4",
            "--embedding-lr", "0.3", "--unembedding-lr", "0.008", "--matrix-lr", "0.02",
        ])
    else:
        t_receipt = out / "tail/rank-0.json"

    base_stages = stages(read(metadata(Path(plan["base"]["path"]))))
    p_meta = read(metadata(parent_pt))
    t_meta = read(metadata(tail_pt))
    assert p_meta["model_config"] == t_meta["model_config"] == plan["design"]["model_config"]
    assert stages(p_meta)[:-1] == base_stages
    assert stages(t_meta)[:-1] == stages(p_meta)
    p_stage, t_stage = stages(p_meta)[-1], stages(t_meta)[-1]
    assert p_stage["stage"] == "sft" and p_stage["step"] == steps and p_stage["flops"] == steps * RATE
    assert t_stage["stage"] == "sft" and t_stage["step"] == TAIL_UPDATES and t_stage["flops"] == TAIL_UPDATES * RATE
    assert stage_total(stages(t_meta)) == branch["lineage_flops"]
    write(ready_file, {
        "branch": branch,
        "parent": {"path": str(parent_pt), "sha256": sha(parent_pt), "meta_sha256": sha(metadata(parent_pt)),
                   "receipt_sha256": sha(p_receipt)},
        "tail": {"path": str(tail_pt), "sha256": sha(tail_pt), "meta_sha256": sha(metadata(tail_pt)),
                 "receipt_sha256": sha(t_receipt)},
    })
    print(f"Verified SFT branch {label} (seed {seed}): {branch['lineage_flops']:,} FLOPs")


def eval_capture(env, model_spec, stem):
    capture = Path(os.environ["W65_SFT_FINAL"]) / "shared/w5-capture.py"
    cmd = [
        sys.executable, str(capture), "--model", model_spec,
        "--output", f"{stem}.json", "--save-outputs", f"{stem}.predictions.jsonl",
        "--diagnostics", f"{stem}.calls.json",
    ]
    subprocess.run(cmd, check=True, env=env)


def publish_checkpoint(weight_path, tag, provenance):
    archive = Path(os.environ["W65_ARCHIVE"]) / tag
    archive.mkdir(parents=True, exist_ok=True)
    meta_path = metadata(weight_path)
    links = [(weight_path, sha(weight_path)), (meta_path, sha(meta_path))]
    for source, _ in links:
        target = archive / source.name
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        tmp.hardlink_to(source)
        tmp.replace(target)
        assert not target.is_symlink() and target.samefile(source)
    receipt = archive / "ingredients.json"
    write(receipt, provenance)
    sums = "".join(f"{digest}  {path.name}\n" for path, digest in [*links, (receipt, sha(receipt))])
    tmp_sums = archive / "SHA256SUMS.tmp"
    tmp_sums.write_text(sums)
    tmp_sums.replace(archive / "SHA256SUMS")


def run_ctrl(root, plan, idx):
    ctrl = plan["controls"][int(idx)]
    rep = ctrl["replicate"]
    tag = ctrl["tag"]
    done = root / "results" / f"{tag}.done"
    if done.exists():
        print(f"Control {tag} already done.")
        return

    b1 = read(root / "branches" / f"r0{rep}-b1" / "ready.json")
    b2 = read(root / "branches" / f"r0{rep}-b2" / "ready.json")
    inputs = [b1["tail"], b2["tail"]]
    metas = []
    for info in inputs:
        p = Path(info["path"])
        assert sha(p) == info["sha256"] and sha(metadata(p)) == info["meta_sha256"]
        metas.append(read(metadata(p)))

    merged = union_stage_records(metas, False)
    total = stage_total(merged)
    assert len(merged) == 5 and total == SOUP_FLOPS <= CAP

    out = root / "soups" / tag
    data = out / "nanochat"
    data.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer", "data"):
        link = data / name
        if not link.is_symlink():
            link.symlink_to(root / "nanochat" / name)

    target = ckpt(out, tag, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    import torch
    tmp = target.with_suffix(".pt.tmp")
    torch.save(average([info["path"] for info in inputs]), tmp)
    tmp.replace(target)
    record = {
        "arm": "no-rl-control",
        "replicate": rep,
        "seeds": ctrl["seeds"],
        "status": status(total),
        "sha256": sha(target),
        "train_flops_exact": total,
        "base": plan["base"],
        "ingredients": [
            {**info, "weight_numerator": 1, "weight_denominator": 2, "compute_ledger": meta["compute_ledger"]}
            for info, meta in zip(inputs, metas, strict=True)
        ],
    }
    write(metadata(target), {
        "step": 0,
        "model_config": plan["design"]["model_config"],
        "compute_ledger": {"stages": merged, "train_flops": total},
        "weight_average": record,
    })

    env = dict(os.environ, NANOCHAT_BASE_DIR=str(data))
    stem = root / "results" / tag
    eval_capture(env, f"sft:{tag}:0", stem)
    verify_evaluation(stem, f"sft:{tag}:0", total, 0.0, plan["design"]["eval_config"], [])
    publish_checkpoint(target, tag, record)
    done.touch()
    print(f"Completed and published {tag}: {total:,} FLOPs")


def audit_rl_checkpoints(rl_dir, expected_parent_stages, expected_parent_str, expected_tag,
                         expected_rl_sources, code_budget):
    rows = {}
    for path in sorted(rl_dir.glob("meta_*.json")):
        step = int(path.stem.split("_")[1])
        if step == 0:
            continue
        meta = read(path)
        ledger = meta["compute_ledger"]
        st = ledger["stages"]
        assert st[:-1] == expected_parent_stages
        last = st[-1]
        assert last["stage"] == "rl" and last["step"] == step
        assert last["model_tag"] == expected_tag and last["parent"] == expected_parent_str
        assert last["data"] == {"rl": expected_rl_sources}
        assert last["math_tokens"] == 0
        assert last["flops"] >= last["rollout_flops"] > 0
        assert isclose(ledger["train_flops"], sum(s["flops"] for s in st), rel_tol=0, abs_tol=2048)
        assert ledger["train_flops"] <= CAP, (
            f"Saved checkpoint step {step} exceeded strict 3e18 CAP: {ledger['train_flops']}"
        )
        assert path.with_name(f"model_{step:06d}.pt").stat().st_size > 0
        rows[step] = meta
    assert rows, f"No RL checkpoints in {rl_dir}"
    final_step = max(rows)
    assert rows[final_step]["compute_ledger"]["stages"][-1]["code_tokens"] >= code_budget
    return rows


def run_rl(root, plan, slot):
    slot = int(slot)
    spec = plan["rl_runs"][slot]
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
    expected_rl_sources = {k: plan["rl_fingerprints"][k] for k in ("tinygsm", "mbpp")}

    cmd = [
        sys.executable, "-m", "scripts.chat_rl", "--source", "sft",
        "--model-tag", ctrl_tag, "--model-step", "0", "--output-tag", tag,
        "--math-tokens", "0", "--code-tokens", str(spec["code"]),
        "--save-every", "200",
    ]
    with (out / "rl.log").open("w") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    rows = audit_rl_checkpoints(
        data / "chatrl_checkpoints" / tag, ctrl_meta["compute_ledger"]["stages"],
        f"sft:{ctrl_tag}:0", tag, expected_rl_sources, spec["code"],
    )
    final_step = max(rows)
    final_meta = rows[final_step]
    final_stage = final_meta["compute_ledger"]["stages"][-1]
    final_flops = final_meta["compute_ledger"]["train_flops"]

    # Score ONLY the final checkpoint.
    stem = root / "results" / tag
    eval_capture(env, f"rl:{tag}:{final_step}", stem)
    verify_evaluation(stem, f"rl:{tag}:{final_step}", final_flops, final_stage["flops"],
                      plan["design"]["eval_config"], [])
    weight_path = rl_ckpt(out, tag, final_step)
    publish_checkpoint(weight_path, tag, {
        "arm": spec["arm"],
        "replicate": rep,
        "kind": spec["kind"],
        "final_step": final_step,
        "saved_steps": sorted(rows),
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
    print(f"Completed and published {tag} (final step {final_step}, {final_flops:,} FLOPs)")


def load_result_from(results_dir, archive_root, tag, config, index, ctrl_prefix="no-rl-control"):
    info = read(archive_root / tag / "ingredients.json")
    if tag.startswith(ctrl_prefix):
        expected_total = info["train_flops_exact"]
        expected_rl = 0.0
        model_spec = f"sft:{tag}:0"
    else:
        expected_total = info["train_flops"]
        expected_rl = info["rl_flops"]
        model_spec = f"rl:{tag}:{info['final_step']}"
    stem = results_dir / tag
    scores = verify_evaluation(stem, model_spec, expected_total, expected_rl, config, index)
    calls = read(stem.with_suffix(".calls.json"))
    preds = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text().splitlines()]
    return {"scores": scores, "info": info, "calls": calls, "preds": preds, "report": read(stem.with_suffix(".json"))}


def load_w53_paired(config, index):
    w53_root = Path(os.environ["W65_W53"])
    w53_archive = Path("/scratch/bche/results/checkpoints/rl/rl-soup")
    out = {}
    for rep, _ in PAIRS:
        out[("w53-ctrl", rep)] = load_result_from(
            w53_root / "results", w53_archive, f"no-rl-control-r0{rep}", config, index
        )
        out[("w53-code", rep)] = load_result_from(
            w53_root / "results", w53_archive, f"soup-then-rl-code-r0{rep}", config, index
        )
    return out


def arithmetic_neg_sub_ids():
    from tasks.eval_suite import load_suite, parse_number
    neg_ids = set()
    for item in load_suite("data/val", families=("math",)):
        if item["subset"] == "arithmetic":
            val = parse_number(item["answer"])
            op = item["id"].split("/")[1].split("-")[0][-1]
            if op == "s" and val is not None and val < 0:
                neg_ids.add(item["id"])
    return neg_ids


def paired_ci(panel_a, panel_b):
    by_item = [np.mean(a, axis=0) - np.mean(b, axis=0) for a, b in zip(zip(*panel_a), zip(*panel_b))]
    return item_intervals([x[None, :] for x in by_item])


def collect(root, plan):
    config = plan["design"]["eval_config"]
    index = []
    loaded = load_w53_paired(config, index)
    w65_archive = Path(os.environ["W65_ARCHIVE"])

    for rep, _ in PAIRS:
        for arm_key, tag in (("w65-ctrl", f"no-rl-control-r0{rep}"), ("w65-code", f"rl-soup-520-r0{rep}")):
            if (root / "results" / f"{tag}.done").exists():
                loaded[(arm_key, rep)] = load_result_from(
                    root / "results", w65_archive, tag, config, index
                )

    reps_list = [r for r, _ in PAIRS]
    print("# W65: 520-update stack512 + 25 tail soup with 30M code RL\n")
    sl = plan["strict_ledger"]
    print(f"- **SFT change vs W53:** Parent updates `457 -> {PARENT_UPDATES}` (horizon `716 -> {PARENT_HORIZON}`); "
          f"2×(520+25) = `{SFT_UPDATES:,}` SFT updates total (`+126` vs W53's `964`, consuming `+14,114,733,946,306,560` FLOPs); "
          f"pre-RL soup = `{SOUP_FLOPS:,}` FLOPs.")
    print(f"- **RL target:** `{sl['target_tokens']:,}` code RL tokens (`{100 * sl['measured_rl_flops'] / CAP:.2f}%` of `B` at `1.508e9`/tok; "
          f"with `2.5%` margin = `{sl['measured_margin_total_flops']:,}` FLOPs <= `3e18`).\n")

    print("## Per-replicate final scores and exact ledgers\n")
    print("| Study & Arm | Rep | Seeds | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Code RL tok | Total FLOPs | FLOPs/RL tok |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    order = (
        ("w53-ctrl", "W53 no-rl-control (457+25)"),
        ("w53-code", "W53 soup-then-rl-code"),
        ("w65-ctrl", "W65 no-rl-control (520+25)"),
        ("w65-code", "W65 rl-soup-520 (30M code)"),
    )
    for rep, seeds in PAIRS:
        seed_str = f"{seeds[0]},{seeds[1]}"
        for key, title in order:
            res = loaded.get((key, rep))
            if res is None:
                print(f"| {title} | {rep} | {seed_str} | Pending | — | — | — | — | — | — | — |")
                continue
            means = run_means([res["scores"]])[0]
            b = res["report"]["budget"]
            info = res["info"]
            ctok = int(info.get("code_tokens", 0))
            rate_str = f"{info['rl_flops'] / ctok:,.0f}" if ctok > 0 else "—"
            print(f"| {title} | {rep} | {seed_str} | " + " | ".join(f"{x:.2%}" for x in means) +
                  f" | {ctok:,} | {int(b['total_flops']):,} | {rate_str} |")

    complete_w65 = all(("w65-code", r) in loaded and ("w65-ctrl", r) in loaded for r in reps_list)
    if not complete_w65:
        print("\n*Pending completion of all 3 replicates (`r01, r02, r04`) for paired comparison and decision gate.*")
        return

    w53_ctrl_panel = [loaded[("w53-ctrl", r)]["scores"] for r in reps_list]
    w53_code_panel = [loaded[("w53-code", r)]["scores"] for r in reps_list]
    w65_ctrl_panel = [loaded[("w65-ctrl", r)]["scores"] for r in reps_list]
    w65_code_panel = [loaded[("w65-code", r)]["scores"] for r in reps_list]

    w53_ctrl_runs = run_means(w53_ctrl_panel)
    w53_code_runs = run_means(w53_code_panel)
    w65_ctrl_runs = run_means(w65_ctrl_panel)
    w65_code_runs = run_means(w65_code_panel)

    print("\n## Paired per-replicate deltas (`r01, r02, r04`)\n")
    print("| Rep | W53 ctrl | W65 ctrl | Δ ctrl | W53 code RL | W65 code RL | Δ W65−W53 (RL) | Pair improved? |")
    print("|---:|---:|---:|---:|---:|---:|---:|---|")
    pairs_improved = 0
    for idx_r, rep in enumerate(reps_list):
        c53, c65 = w53_ctrl_runs[idx_r, 0], w65_ctrl_runs[idx_r, 0]
        r53, r65 = w53_code_runs[idx_r, 0], w65_code_runs[idx_r, 0]
        improved = r65 > r53
        pairs_improved += int(improved)
        print(f"| r0{rep} | {c53:.2%} | {c65:.2%} | {100*(c65-c53):+.2f} pp | "
              f"{r53:.2%} | {r65:.2%} | {100*(r65-r53):+.2f} pp | {'YES' if improved else 'NO'} |")

    # Item-bootstrap 95% CIs (20,000 stratified resamples) — reported separately from seed spread.
    ci_w65_vs_ctrl = paired_ci(w65_code_panel, w65_ctrl_panel)
    ci_w65_vs_w53 = paired_ci(w65_code_panel, w53_code_panel)
    ci_ctrl65_vs_ctrl53 = paired_ci(w65_ctrl_panel, w53_ctrl_panel)

    print("\n## Paired comparisons and item-bootstrap 95% CIs (20,000 stratified resamples)\n")
    print("| Metric | W65 `rl-soup-520` | W65 `no-rl-control` | Δ vs W65 ctrl (item 95% CI) | Paired W53 `code-rl` | Δ vs W53 (item 95% CI) |")
    print("|---|---:|---:|---|---:|---|")
    w65_m = w65_code_runs.mean(axis=0)
    ctrl65_m = w65_ctrl_runs.mean(axis=0)
    w53_m = w53_code_runs.mean(axis=0)
    ctrl53_m = w53_ctrl_runs.mean(axis=0)
    for i, label in enumerate(LABELS):
        lo_c, hi_c = 100 * ci_w65_vs_ctrl[i]
        lo_w, hi_w = 100 * ci_w65_vs_w53[i]
        print(f"| {label} | {w65_m[i]:.2%} | {ctrl65_m[i]:.2%} | "
              f"{100*(w65_m[i]-ctrl65_m[i]):+.2f} pp [{lo_c:+.2f}, {hi_c:+.2f}] | "
              f"{w53_m[i]:.2%} | {100*(w65_m[i]-w53_m[i]):+.2f} pp [{lo_w:+.2f}, {hi_w:+.2f}] |")
    print(f"\nMatched no-RL control shift (`520+25` vs `457+25`, overall): "
          f"{ctrl65_m[0]:.2%} vs {ctrl53_m[0]:.2%} "
          f"({100*(ctrl65_m[0]-ctrl53_m[0]):+.2f} pp, item 95% CI "
          f"[{100*ci_ctrl65_vs_ctrl53[0,0]:+.2f}, {100*ci_ctrl65_vs_ctrl53[0,1]:+.2f}]).")

    # Seed spread reported separately.
    print("\n## Seed spread across replicates (`n = 3`, `r01, r02, r04`)\n")
    print("| Arm | Metric | Mean | Sample SD (pp) | Min | Max |")
    print("|---|---|---:|---:|---:|---:|")
    for arm_name, runs_arr in (
        ("W65 `rl-soup-520`", w65_code_runs),
        ("W65 `no-rl-control`", w65_ctrl_runs),
        ("W53 paired `soup-then-rl-code`", w53_code_runs),
        ("W53 paired `no-rl-control`", w53_ctrl_runs),
    ):
        for i, label in enumerate(LABELS):
            col = runs_arr[:, i]
            print(f"| {arm_name} | {label} | {col.mean():.2%} | {100*stdev(col):.2f} | {col.min():.2%} | {col.max():.2%} |")

    # Fixed pre-registered decision rule.
    overall_delta_pp = 100.0 * (w65_m[0] - w53_m[0])
    sig_drops = [LABELS[i] for i in range(1, 5) if 100 * ci_w65_vs_w53[i, 1] < 0.0]
    gate1 = overall_delta_pp >= 1.0
    gate2 = pairs_improved >= 2
    gate3 = len(sig_drops) == 0
    w65_better = gate1 and gate2 and gate3
    print("\n## Fixed decision rule verdict\n")
    print(f"- **Criterion 1 (3-pair mean beats paired W53 by >= +1.00 pp):** "
          f"`{overall_delta_pp:+.2f} pp` (`{w65_m[0]:.2%}` vs `{w53_m[0]:.2%}`) -> **{'PASS' if gate1 else 'FAIL'}**")
    print(f"- **Criterion 2 (at least 2 of 3 pairs improve):** "
          f"`{pairs_improved}/3` pairs improved -> **{'PASS' if gate2 else 'FAIL'}**")
    print(f"- **Criterion 3 (no subset drops significantly, 95% item-bootstrap CI upper bound < 0 vs W53):** "
          f"significant drops = `{sig_drops or 'none'}` -> **{'PASS' if gate3 else 'FAIL'}**")
    print(f"- **Overall W65 verdict:** **{'BETTER than W53' if w65_better else 'NOT BETTER than W53'}**")

    # Mid-run cap audit across all saved W65 RL checkpoints.
    print("\n## Mid-run 3e18 cap audit across all W65 saved RL checkpoints\n")
    print("| Replicate | Step | Code tokens | `C_RL` (FLOPs) | Total FLOPs | % of `3e18` | <= `3e18` |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for rep in reps_list:
        tag = f"rl-soup-520-r0{rep}"
        ckpt_dir = root / "runs" / tag / "nanochat/chatrl_checkpoints" / tag
        for mp in sorted(ckpt_dir.glob("meta_*.json")):
            m = read(mp)
            st = m["compute_ledger"]["stages"][-1]
            tot = int(m["compute_ledger"]["train_flops"])
            ok = "OK" if tot <= CAP else "OVER"
            print(f"| r0{rep} | {st['step']} | {int(st['code_tokens']):,} | {int(st['flops']):,} | {tot:,} | {100*tot/CAP:.3f}% | {ok} |")

    # Arithmetic calculator call diagnostics.
    neg_ids = arithmetic_neg_sub_ids()
    print("\n## Arithmetic calculator call behaviour (`r01, r02, r04`; 200 items/rep, 24 neg-sub items/rep)\n")
    print("| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, title in order:
        c = Counter()
        for rep in reps_list:
            res = loaded[(key, rep)]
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
        print(f"| {title} | {len(reps_list)} | {100 * c['correct'] / n:.2f}% | "
              f"{c['called']}/{n} ({100 * c['called'] / n:.1f}%) | {c['total_calls']} | {c['returned']} | "
              f"{acc_called} | {acc_uncalled} | {c['neg_called']}/{c['neg_n']} | "
              f"{100 * c['neg_correct'] / c['neg_n']:.1f}% |")


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "prepare":
        prepare(root)
    else:
        plan = read(root / "plan.json")
        if action == "sft":
            sft_branch(root, plan, int(args[0]))
        elif action == "ctrl":
            run_ctrl(root, plan, int(args[0]))
        elif action == "rl":
            run_rl(root, plan, int(args[0]))
        elif action == "collect":
            collect(root, plan)
        else:
            raise ValueError(action)
