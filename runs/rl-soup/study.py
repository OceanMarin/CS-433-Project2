"""Register, execute, gate, and report W53 (RL on top of split2 soup)."""

from collections import Counter
from fractions import Fraction
import json
from math import isclose, sqrt
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

from design import FULL_HORIZON, FULL_PARENT, RATE, W41, stage_total, status
from report import LABELS, SUBSETS, evaluation, item_intervals, run_means
from soup import (BASE, BASE_SHA, CAP, POSITIONS, SCOUTING, average,
                  ckpt, metadata, read, sha, stages, union_stage_records, write)


BASE_FLOPS = 2_830_116_177_932_451_840
W41B_SPLIT2_FLOPS = 2_999_941_072_080_076_800
PARENT_UPDATES = 457
PARENT_HORIZON = round(Fraction(FULL_HORIZON * PARENT_UPDATES, FULL_PARENT))  # 716
TAIL_UPDATES = 25
TAIL_HORIZON = 150
RL_BUDGET_TOKENS = 40_000_000
HALF_RL_TOKENS = RL_BUDGET_TOKENS // 2
BRANCH_RL_TOKENS = RL_BUDGET_TOKENS // 4  # 10M math + 10M code per branch in rl-then-soup
SHORT_SOUP_SFT_UPDATES = 2 * (PARENT_UPDATES + TAIL_UPDATES)  # 964
SFT_UPDATES_REMOVED = 2 * (733 + 25) - SHORT_SOUP_SFT_UPDATES  # 552
SHORT_SOUP_FLOPS = BASE_FLOPS + SHORT_SOUP_SFT_UPDATES * RATE

PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"

SEED_BLOCKS = {
    1: (53101, 53102),
    2: (53201, 53202),
    3: (53301, 53302),
}

RL_ARMS = [
    ("soup-then-rl-math", "soup_then_rl", 39_000_000, 0),
    ("soup-then-rl-code", "soup_then_rl", 0, 40_000_000),
    ("soup-then-rl-mix", "soup_then_rl", HALF_RL_TOKENS, HALF_RL_TOKENS),
    ("rl-then-soup", "rl_then_soup", 9_750_000, 9_750_000),
]

GATE_ABS = Fraction(47, 100)
GATE_DELTA = Fraction(1, 100)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def rl_ckpt(root_dir, tag, step):
    return root_dir / "nanochat/chatrl_checkpoints" / tag / f"model_{step:06d}.pt"


def w41b_reference(config, index):
    w41b = Path(os.environ["W53_W41B"])
    return [
        evaluation(w41b / "results" / f"split2-r{rep:02}", f"sft:split2-r{rep:02}:0",
                   W41B_SPLIT2_FLOPS, config, index)
        for rep in (1, 2, 3)
    ]


def rl_evaluation(stem, model, expected_total, expected_rl, config, index):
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

    # Official scripts.plan_budget check BEFORE submitting.
    d14_spec = {"depth": 14, "aspect_ratio": 64, "head_dim": 128, "max_seq_len": 1024, "window_pattern": "L"}
    ctrl_plan = {
        "models": {"policy": d14_spec},
        "train": [
            {"model": "policy", "stage": "pretraining", "tokens": 4737 * 524_288},
            {"model": "policy", "stage": "sft", "steps": SHORT_SOUP_SFT_UPDATES, "batch_size": 96},
        ],
    }
    rl_plan = {
        "models": {"policy": d14_spec},
        "train": [
            {"model": "policy", "stage": "pretraining", "tokens": 4737 * 524_288},
            {"model": "policy", "stage": "sft", "steps": SHORT_SOUP_SFT_UPDATES, "batch_size": 96},
            {"model": "policy", "stage": "rl", "math_tokens": HALF_RL_TOKENS, "code_tokens": HALF_RL_TOKENS},
        ],
    }
    ctrl_report = plan_cost(ctrl_plan, budget=CAP)
    rl_report = plan_cost(rl_plan, budget=CAP)
    assert ctrl_report["total"] == SHORT_SOUP_FLOPS <= CAP
    planned_rl_flops = round(RL_BUDGET_TOKENS * COST_PER_TOKEN * unit_flops)
    assert isclose(rl_report["rows"][2][3], planned_rl_flops, rel_tol=0, abs_tol=1)
    assert rl_report["total"] <= CAP, f"Planned total {rl_report['total']} exceeds strict CAP {CAP}"
    print("=== Official scripts.plan_budget verification ===")
    print_budget_report(rl_plan, rl_report)
    print(f"\nStrict planned headroom: {CAP - rl_report['total']:,.0f} FLOPs "
          f"(~{(CAP - rl_report['total']) / (COST_PER_TOKEN * unit_flops):,.0f} planned RL tokens)")

    # Verify SFT and RL data manifests.
    sft_dir = root / "nanochat/data/sft"
    for sources in design["data"].values():
        for name, digest in sources.items():
            assert read(sft_dir / name / "manifest.json")["fingerprint"] == digest
    rl_fingerprints = fingerprints(("gsm8k", "mbpp", "tinygsm"), "rl")
    for source in rl_fingerprints:
        manifest = read_manifest(source, "rl")
        assert manifest["spec"] == PROBLEM_SOURCES[source]
        assert manifest["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))

    # Verify W41b reference scores.
    index = []
    ref_runs = w41b_reference(OFFICIAL_CONFIG, index)
    ref_means = run_means(ref_runs)[:, 0]
    print(f"\nVerified W41b split2 reference: {ref_means.mean():.2%} "
          f"({', '.join(f'{x:.2%}' for x in ref_means)})")

    # Verify disjoint seeds across W41b, W51, W52.
    used = set()
    w41b = Path(os.environ["W53_W41B"])
    used.update(b["seed"] for b in read(w41b / "budget.json")["branches"])
    w51 = Path(os.environ["W53_W38"]).parent / "cs433-weight-averaging-6a85a28-w51/plan.json"
    if w51.exists():
        used.update(b["seed"] for b in read(w51)["branches"])
    w52 = Path(os.environ["W53_W38"]).parent / "cs433-weight-averaging-0d48585-w52/plan.json"
    if w52.exists():
        for r in read(w52)["recipes"]:
            used.update(r["parent_seeds"])
            used.update(t["seed"] for t in r["tails"])

    branches, controls, rl_runs = [], [], []
    for rep in (1, 2, 3):
        seeds = SEED_BLOCKS[rep]
        assert not set(seeds) & used, (seeds, used)
        used.update(seeds)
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
            "flops": SHORT_SOUP_FLOPS,
        })
    for rep in (1, 2, 3):
        for arm, kind, math_tok, code_tok in RL_ARMS:
            total_tok = (math_tok + code_tok) * (2 if kind == "rl_then_soup" else 1)
            arm_rl_flops = round(total_tok * COST_PER_TOKEN * unit_flops)
            rl_runs.append({
                "replicate": rep,
                "arm": arm,
                "tag": f"{arm}-r0{rep}",
                "kind": kind,
                "math": math_tok,
                "code": code_tok,
                "total_rl_tokens": total_tok,
                "start_flops": SHORT_SOUP_FLOPS,
                "planned_rl_flops": arm_rl_flops,
                "planned_total_flops": SHORT_SOUP_FLOPS + arm_rl_flops,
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
        "sft_updates_removed": SFT_UPDATES_REMOVED,
        "short_soup_flops": SHORT_SOUP_FLOPS,
        "rl_budget_tokens": RL_BUDGET_TOKENS,
        "planned_rl_flops": planned_rl_flops,
        "planned_total_flops": SHORT_SOUP_FLOPS + planned_rl_flops,
        "rl_fingerprints": rl_fingerprints,
        "branches": branches,
        "controls": controls,
        "rl_runs": rl_runs,
    }
    write(root / "plan.json", plan)
    print(f"Wrote plan.json: {len(branches)} SFT branches, {len(controls)} controls, {len(rl_runs)} RL slots.")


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

    w42 = Path(os.environ["W53_W42"])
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

    # Verify ledgers.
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
    capture = Path(os.environ["W53_SFT_FINAL"]) / "shared/w5-capture.py"
    cmd = [
        sys.executable, str(capture), "--model", model_spec,
        "--output", f"{stem}.json", "--save-outputs", f"{stem}.predictions.jsonl",
        "--diagnostics", f"{stem}.calls.json",
    ]
    subprocess.run(cmd, check=True, env=env)


def publish_checkpoint(weight_path, tag, provenance):
    archive = Path(os.environ["W53_ARCHIVE"]) / tag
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
    assert len(merged) == 5 and total == SHORT_SOUP_FLOPS <= CAP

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
    rl_evaluation(stem, f"sft:{tag}:0", total, 0.0, plan["design"]["eval_config"], [])
    publish_checkpoint(target, tag, record)
    done.touch()
    print(f"Completed and published {tag}: {total:,} FLOPs")


def audit_rl_checkpoints(rl_dir, expected_parent_stages, expected_parent_str, expected_tag,
                         expected_rl_sources, math_budget, code_budget):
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
        if math_budget == 0:
            assert last["math_tokens"] == 0
        if code_budget == 0:
            assert last["code_tokens"] == 0
        assert last["flops"] >= last["rollout_flops"] > 0
        assert isclose(ledger["train_flops"], sum(s["flops"] for s in st), rel_tol=0, abs_tol=2048)
        assert path.with_name(f"model_{step:06d}.pt").stat().st_size > 0
        rows[step] = meta
    assert rows, f"No RL checkpoints in {rl_dir}"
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

    expected_rl_keys = []
    if spec["math"] > 0:
        expected_rl_keys.append("gsm8k")
    if spec["code"] > 0:
        expected_rl_keys.extend(["tinygsm", "mbpp"])
    expected_rl_sources = {k: plan["rl_fingerprints"][k] for k in expected_rl_keys}

    if spec["kind"] == "soup_then_rl":
        ctrl_tag = f"no-rl-control-r0{rep}"
        ctrl_dir = root / "soups" / ctrl_tag / "nanochat/chatsft_checkpoints" / ctrl_tag
        link = data / "chatsft_checkpoints" / ctrl_tag
        if not link.is_symlink():
            link.symlink_to(ctrl_dir)
        ctrl_meta = read(ctrl_dir / "meta_000000.json")
        cmd = [
            sys.executable, "-m", "scripts.chat_rl", "--source", "sft",
            "--model-tag", ctrl_tag, "--model-step", "0", "--output-tag", tag,
            "--math-tokens", str(spec["math"]), "--code-tokens", str(spec["code"]),
            "--save-every", "200",
        ]
        with (out / "rl.log").open("w") as log:
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

        rows = audit_rl_checkpoints(
            data / "chatrl_checkpoints" / tag, ctrl_meta["compute_ledger"]["stages"],
            f"sft:{ctrl_tag}:0", tag, expected_rl_sources, spec["math"], spec["code"],
        )
        final_step = max(rows)
        final_meta = rows[final_step]
        final_stage = final_meta["compute_ledger"]["stages"][-1]
        assert final_stage["math_tokens"] >= spec["math"] and final_stage["code_tokens"] >= spec["code"]

        earlier = [s for s in rows if s < final_step]
        mid_step = min(
            earlier,
            key=lambda s: abs(
                rows[s]["compute_ledger"]["stages"][-1]["math_tokens"]
                + rows[s]["compute_ledger"]["stages"][-1]["code_tokens"]
                - 0.5 * spec["total_rl_tokens"]
            ),
        ) if earlier else None

        if mid_step is not None:
            mid_ledger = rows[mid_step]["compute_ledger"]
            if mid_ledger["train_flops"] <= CAP:
                mid_stem = root / "results" / f"{tag}-mid"
                eval_capture(env, f"rl:{tag}:{mid_step}", mid_stem)
                rl_evaluation(mid_stem, f"rl:{tag}:{mid_step}", mid_ledger["train_flops"],
                              mid_ledger["stages"][-1]["flops"], plan["design"]["eval_config"], [])
            else:
                print(f"{SCOUTING}: {tag} mid step {mid_step} FLOPs {mid_ledger['train_flops']:.0f}", file=sys.stderr)

        final_flops = final_meta["compute_ledger"]["train_flops"]
        if final_flops > CAP:
            print(f"{SCOUTING}: {tag} final step {final_step} FLOPs {final_flops:.0f}", file=sys.stderr)
            raise RuntimeError(f"{tag} final checkpoint exceeded strict 3e18 CAP: {final_flops}")

        stem = root / "results" / tag
        eval_capture(env, f"rl:{tag}:{final_step}", stem)
        rl_evaluation(stem, f"rl:{tag}:{final_step}", final_flops, final_stage["flops"],
                      plan["design"]["eval_config"], [])
        weight_path = rl_ckpt(out, tag, final_step)
        publish_checkpoint(weight_path, tag, {
            "arm": spec["arm"],
            "replicate": rep,
            "kind": spec["kind"],
            "final_step": final_step,
            "mid_step": mid_step,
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
    else:
        # rl_then_soup: run 10M math + 10M code on each shortened SFT lineage, then uniformly average.
        branch_rows = {}
        branch_metas = {}
        for b_idx in (1, 2):
            b_tag = f"r0{rep}-b{b_idx}"
            sft_dir = root / "branches" / b_tag / "nanochat/chatsft_checkpoints/tail"
            link_tag = f"b{b_idx}-tail"
            link = data / "chatsft_checkpoints" / link_tag
            if not link.is_symlink():
                link.symlink_to(sft_dir)
            sft_meta = read(sft_dir / "meta_000025.json")
            out_tag = f"{tag}-b{b_idx}"
            cmd = [
                sys.executable, "-m", "scripts.chat_rl", "--source", "sft",
                "--model-tag", link_tag, "--model-step", "25", "--output-tag", out_tag,
                "--math-tokens", str(spec["math"]), "--code-tokens", str(spec["code"]),
                "--save-every", "100",
            ]
            with (out / f"rl-b{b_idx}.log").open("w") as log:
                subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            rows = audit_rl_checkpoints(
                data / "chatrl_checkpoints" / out_tag, sft_meta["compute_ledger"]["stages"],
                f"sft:{link_tag}:25", out_tag, expected_rl_sources, spec["math"], spec["code"],
            )
            branch_rows[b_idx] = rows
            branch_metas[b_idx] = sft_meta

        def build_rl_soup(soup_tag, b1_step, b2_step):
            p1 = rl_ckpt(out, f"{tag}-b1", b1_step)
            p2 = rl_ckpt(out, f"{tag}-b2", b2_step)
            m1 = branch_rows[1][b1_step]
            m2 = branch_rows[2][b2_step]
            merged = union_stage_records([m1, m2], snapshots=False)
            assert len(merged) == 7 and merged[0]["stage"] == "base_train"
            assert [s["stage"] for s in merged] == ["base_train", "sft", "sft", "rl", "sft", "sft", "rl"]
            total = sum(s["flops"] for s in merged)
            rl_flops = sum(s["flops"] for s in merged if s["stage"] == "rl")
            target = rl_ckpt(out, soup_tag, 0)
            target.parent.mkdir(parents=True, exist_ok=True)
            import torch
            tmp = target.with_suffix(".pt.tmp")
            torch.save(average([p1, p2]), tmp)
            tmp.replace(target)
            info = {
                "arm": spec["arm"],
                "replicate": rep,
                "kind": spec["kind"],
                "status": SCOUTING if total > CAP else "within strict cap",
                "train_flops": total,
                "rl_flops": rl_flops,
                "sha256": sha(target),
                "ingredients": [
                    {"branch": 1, "step": b1_step, "path": str(p1), "sha256": sha(p1),
                     "math_tokens": m1["compute_ledger"]["stages"][-1]["math_tokens"],
                     "code_tokens": m1["compute_ledger"]["stages"][-1]["code_tokens"],
                     "weight_numerator": 1, "weight_denominator": 2},
                    {"branch": 2, "step": b2_step, "path": str(p2), "sha256": sha(p2),
                     "math_tokens": m2["compute_ledger"]["stages"][-1]["math_tokens"],
                     "code_tokens": m2["compute_ledger"]["stages"][-1]["code_tokens"],
                     "weight_numerator": 1, "weight_denominator": 2},
                ],
            }
            write(metadata(target), {
                "step": 0,
                "model_config": plan["design"]["model_config"],
                "compute_ledger": {"stages": merged, "train_flops": total},
                "weight_average": info,
            })
            return target, total, rl_flops, info

        for b_idx in (1, 2):
            f_step = max(branch_rows[b_idx])
            st = branch_rows[b_idx][f_step]["compute_ledger"]["stages"][-1]
            assert st["math_tokens"] >= spec["math"] and st["code_tokens"] >= spec["code"]
        f1, f2 = max(branch_rows[1]), max(branch_rows[2])

        def pick_mid(rows, final_s):
            cand = [s for s in rows if s < final_s]
            return min(cand, key=lambda s: abs(
                rows[s]["compute_ledger"]["stages"][-1]["math_tokens"]
                + rows[s]["compute_ledger"]["stages"][-1]["code_tokens"]
                - (spec["math"] + spec["code"]) * 0.5
            )) if cand else None

        m1_step, m2_step = pick_mid(branch_rows[1], f1), pick_mid(branch_rows[2], f2)
        if m1_step is not None and m2_step is not None:
            mid_tag = f"{tag}-mid"
            _, mid_total, mid_rl, _ = build_rl_soup(mid_tag, m1_step, m2_step)
            if mid_total <= CAP:
                mid_stem = root / "results" / mid_tag
                eval_capture(env, f"rl:{mid_tag}:0", mid_stem)
                rl_evaluation(mid_stem, f"rl:{mid_tag}:0", mid_total, mid_rl, plan["design"]["eval_config"], [])
            else:
                print(f"{SCOUTING}: {mid_tag} FLOPs {mid_total:.0f}", file=sys.stderr)

        final_target, final_total, final_rl, final_info = build_rl_soup(tag, f1, f2)
        if final_total > CAP:
            print(f"{SCOUTING}: {tag} final FLOPs {final_total:.0f}", file=sys.stderr)
            raise RuntimeError(f"{tag} final soup exceeded strict 3e18 CAP: {final_total}")

        stem = root / "results" / tag
        eval_capture(env, f"rl:{tag}:0", stem)
        rl_evaluation(stem, f"rl:{tag}:0", final_total, final_rl, plan["design"]["eval_config"], [])
        publish_checkpoint(final_target, tag, final_info)

    done.touch()
    print(f"Completed and published {tag}")


def load_arm_result(root, plan, tag, config, index):
    done = root / "results" / f"{tag}.done"
    if not done.exists():
        return None
    archive = Path(os.environ["W53_ARCHIVE"]) / tag
    info = read(archive / "ingredients.json")
    if tag.startswith("no-rl-control"):
        expected_total = info["train_flops_exact"]
        expected_rl = 0.0
        model_spec = f"sft:{tag}:0"
    else:
        expected_total = info["train_flops"]
        expected_rl = info["rl_flops"]
        model_spec = (f"rl:{tag}:{info['final_step']}" if info["kind"] == "soup_then_rl" else f"rl:{tag}:0")
    stem = root / "results" / tag
    scores = rl_evaluation(stem, model_spec, expected_total, expected_rl, config, index)
    calls = read(stem.with_suffix(".calls.json"))
    preds = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text().splitlines()]
    return {"scores": scores, "info": info, "calls": calls, "preds": preds, "report": read(stem.with_suffix(".json"))}


def exact_mean(panels):
    return sum(Fraction(int(values.sum()), len(values)) for row in panels for values in row) / (4 * len(panels))


def gate(root, plan):
    config = plan["design"]["eval_config"]
    index = []
    controls = []
    for rep in (1, 2):
        res = load_arm_result(root, plan, f"no-rl-control-r0{rep}", config, index)
        assert res is not None, f"Missing control r0{rep}"
        controls.append(res["scores"])
    control_mean = exact_mean(controls)
    decisions = {}
    slots = []
    for slot, spec in enumerate(plan["rl_runs"][8:], 8):
        arm = spec["arm"]
        panel = []
        for rep in (1, 2):
            res = load_arm_result(root, plan, f"{arm}-r0{rep}", config, index)
            assert res is not None, f"Missing {arm}-r0{rep}"
            panel.append(res["scores"])
        arm_mean = exact_mean(panel)
        delta = arm_mean - control_mean
        passed = arm_mean >= GATE_ABS or delta >= GATE_DELTA
        decisions[arm] = {
            "mean": float(arm_mean),
            "control_mean": float(control_mean),
            "delta_vs_control": float(delta),
            "exact_mean": str(arm_mean),
            "passed": passed,
            "r03_slot": slot,
        }
        if passed:
            slots.append(str(slot))
    write(root / "gate.json", decisions)
    print(",".join(slots))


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


def collect(root, plan):
    config = plan["design"]["eval_config"]
    index = []
    w41b_runs = w41b_reference(config, index)
    w41b_items = [np.mean(values, axis=0) for values in zip(*w41b_runs, strict=True)]
    w41b_means = run_means(w41b_runs)
    w41b_mean = w41b_means.mean(axis=0)

    arm_order = ["no-rl-control", *(a[0] for a in RL_ARMS)]
    loaded = {}
    mid_loaded = {}
    for rep in (1, 2, 3):
        for arm in arm_order:
            tag = f"{arm}-r0{rep}"
            res = load_arm_result(root, plan, tag, config, index)
            if res is not None:
                loaded[(arm, rep)] = res
            mid_stem = root / "results" / f"{tag}-mid"
            if mid_stem.with_suffix(".json").is_file():
                mid_report = read(mid_stem.with_suffix(".json"))
                mid_model = mid_report["model"]
                mid_scores = rl_evaluation(mid_stem, mid_model, mid_report["budget"]["total_flops"],
                                           mid_report["budget"]["rl_flops"], config, index)
                mid_loaded[(arm, rep)] = {
                    "scores": mid_scores,
                    "report": mid_report,
                    "calls": read(mid_stem.with_suffix(".calls.json")),
                }

    gate_file = root / "gate.json"
    decisions = read(gate_file) if gate_file.exists() else {}

    print("# W53 RL on top of the split2 soup\n")
    print(f"- **RL budget:** 40,000,000 tokens (`soup-then-rl-code`, `soup-then-rl-mix`; `plan_budget` cost "
          f"{plan['planned_rl_flops']:,} FLOPs = {100 * plan['planned_rl_flops'] / CAP:.2f}% of B at "
          f"{1.35 * plan['unit_flops']:,.0f} FLOPs/token) and 39,000,000 tokens (`soup-then-rl-math`, "
          f"`rl-then-soup`: 2.5% safety margin for measured ~1.548e9 FLOPs/token rate and 4-boundary overshoot); "
          f"`estimate_flops()` = {plan['unit_flops']:,}.")
    print(f"- **SFT funding:** Shortened both `stack512` parents from `733` to `{PARENT_UPDATES}` updates "
          f"(horizon `{PARENT_HORIZON}`), removing `{SFT_UPDATES_REMOVED}` SFT updates (`{SFT_UPDATES_REMOVED * RATE:,}` FLOPs) "
          f"while keeping both `{TAIL_UPDATES}`-update tails.")
    print(f"- **W41b split2 reference:** {w41b_mean[0]:.2%} "
          f"({', '.join(f'{x:.2%}' for x in w41b_means[:, 0])}, SD {100 * w41b_means[:, 0].std(ddof=1):.2f} pp).\n")

    print("## Per-replicate scores and exact ledgers\n")
    print("| Arm | Rep | Stage | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Math RL tok | Code RL tok | Total FLOPs | FLOPs/RL tok |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rep in (1, 2, 3):
        print(f"| W41b split2 | {rep} | final | " + " | ".join(f"{x:.2%}" for x in w41b_means[rep - 1]) +
              f" | 0 | 0 | {W41B_SPLIT2_FLOPS:,} | — |")
    for arm in arm_order:
        for rep in (1, 2, 3):
            res = loaded.get((arm, rep))
            if res is None:
                skipped = (rep == 3 and arm in decisions and not decisions[arm]["passed"])
                state = "Screened out" if skipped else "Pending"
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

    print("\n## Paired arm comparisons (terminal checkpoints)\n")
    print("| Arm | n | Comparator | Metric | Arm mean | Comp mean | Δ (pp) | Paired item 95% CI (pp) |")
    print("|---|---:|---|---|---:|---:|---:|---|")
    for arm in arm_order:
        reps = sorted(rep for (a, rep) in loaded if a == arm)
        if not reps:
            continue
        panel = [loaded[(arm, r)]["scores"] for r in reps]
        arm_means = run_means(panel).mean(axis=0)
        # Comparator 1: matched no-RL control on the same replicates
        if arm != "no-rl-control" and all((("no-rl-control", r) in loaded) for r in reps):
            ctrl_panel = [loaded[("no-rl-control", r)]["scores"] for r in reps]
            ctrl_means = run_means(ctrl_panel).mean(axis=0)
            by_item = [np.mean(a, axis=0) - np.mean(b, axis=0) for a, b in zip(zip(*panel), zip(*ctrl_panel))]
            ci = item_intervals([x[None, :] for x in by_item])
            for i, label in enumerate(LABELS):
                lo, hi = 100 * ci[i]
                print(f"| {arm} | {len(reps)} | Matched no-rl-control | {label} | {arm_means[i]:.2%} | "
                      f"{ctrl_means[i]:.2%} | {100 * (arm_means[i] - ctrl_means[i]):+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        # Comparator 2: W41b split2 (3 replicates)
        by_item_w41b = [np.mean(a, axis=0)[None, :] - ref for a, ref in zip(zip(*panel), w41b_items)]
        ci_w41b = item_intervals(by_item_w41b)
        for i, label in enumerate(LABELS):
            lo, hi = 100 * ci_w41b[i]
            print(f"| {arm} | {len(reps)} | W41b split2 (3 reps) | {label} | {arm_means[i]:.2%} | "
                  f"{w41b_mean[i]:.2%} | {100 * (arm_means[i] - w41b_mean[i]):+.2f} | [{lo:+.2f}, {hi:+.2f}] |")

    # Arithmetic calculator call diagnostics
    neg_ids = arithmetic_neg_sub_ids()
    print("\n## Arithmetic calculator call behaviour (200 items/rep; 25 negative-subtraction items)\n")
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

    print("\n## Gate status\n")
    if not decisions:
        print("- Gate pending completion of the 2-replicate screen (`r01`, `r02`).")
    else:
        for arm, d in decisions.items():
            verdict = "PASSED -> r03 submitted" if d["passed"] else "Screened out"
            print(f"- `{arm}`: 2-rep mean {d['mean']:.2%} (vs control {100 * d['delta_vs_control']:+.2f} pp) — **{verdict}**")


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
        elif action == "gate":
            gate(root, plan)
        elif action == "collect":
            collect(root, plan)
        else:
            raise ValueError(action)
