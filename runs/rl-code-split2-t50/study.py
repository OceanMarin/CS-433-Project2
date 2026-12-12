"""Register, execute, and report W56 (40M code-only RL on split2-t50)."""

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

from soup import CAP, POSITIONS, SCOUTING, sha, write

BASE_FLOPS = 2_830_116_177_932_451_840
RATE = 112_021_697_986_560
BASE_SHA = "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e"
SUBMISSION_FLOPS = 2_999_941_072_080_076_800
SUBMISSION_SCORE = 0.5249345892203034

FULL_PARENT_W34 = 1416
FULL_HORIZON_W34 = 2220
FULL_PARENT_T50 = 708
FULL_HORIZON_T50 = 1110

TAIL_UPDATES = 50
TAIL_HORIZON = 150
RL_CODE_TOKENS = 40_000_000
SAFETY_MARGIN_FLOPS = 400_000_000_000_000  # >= 2.6x W53's 1.5e14 worst overshoot at 1.35x plan_budget

PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"

SEED_BLOCKS = {
    1: ((52131, 52133), (52132, 52134)),  # Submitted split2-t50 seeds
    2: ((56101, 56103), (56102, 56104)),  # Fresh block 1
    3: ((56201, 56203), (56202, 56204)),  # Fresh block 2
}

SUBSETS = {
    "math/arithmetic": 200,
    "math/gsm8k_easy": 147,
    "code/python_math": 200,
    "code/mbpp_easy": 91,
}
LABELS = ("Overall", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")
EVAL_CONFIG = {
    "num_samples": 1,
    "temperature": 0.0,
    "top_k": 50,
    "max_new_tokens": 512,
    "math_aggregation": "first",
    "code_selection": "first",
}
MODEL_CONFIG = {
    "sequence_len": 1024,
    "vocab_size": 32768,
    "n_layer": 14,
    "n_head": 7,
    "n_kv_head": 7,
    "n_embd": 896,
    "window_pattern": "L",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metadata(path):
    return path.with_name(path.name.replace("model_", "meta_")).with_suffix(".json")


def stages(meta):
    return meta["compute_ledger"]["stages"]


def stage_total(stage_list):
    return sum(int(s["flops"]) for s in stage_list)


def ckpt(root_dir, kind_dir, tag, step):
    return root_dir / "nanochat" / kind_dir / tag / f"model_{step:06d}.pt"


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def item_intervals(delta):
    rng = np.random.default_rng(433)
    means = []
    for subset in delta:
        averaged = subset.mean(axis=0)
        ids = rng.integers(0, len(averaged), size=(20_000, len(averaged)))
        means.append(averaged[ids].mean(axis=1))
    return np.percentile(np.vstack([np.mean(means, axis=0), *means]), [2.5, 97.5], axis=1).T


def run_means(runs):
    subsets = np.array([[items.mean() for items in seed] for seed in runs])
    return np.column_stack([subsets.mean(axis=1), subsets])


def load_eval(json_path, preds_path, expected_model, expected_total, expected_rl, config, index):
    report = read(json_path)
    if expected_model is not None:
        assert report["model"] == expected_model, (report["model"], expected_model)
    assert (report["suite"], report["config"]) == ("data/val", config), (report["suite"], report["config"])
    budget = report["budget"]
    assert budget["data_flops"] == 0
    assert budget["within_budget"] and budget["total_flops"] <= CAP
    assert isclose(budget["total_flops"], expected_total, rel_tol=0, abs_tol=4096), (
        budget["total_flops"], expected_total
    )
    assert isclose(budget["rl_flops"], expected_rl, rel_tol=0, abs_tol=4096), (
        budget["rl_flops"], expected_rl
    )
    rows = [json.loads(line) for line in Path(preds_path).read_text(encoding="utf-8").splitlines()]
    assert report["summary"]["num_problems"] == len(rows) == sum(SUBSETS.values())
    keys = {(row["family"] + "/" + row["subset"], row["id"]) for row in rows}
    assert len(keys) == len(rows)
    for row in rows:
        assert isinstance(row["correct"], bool)
    item_scores = {(row["family"] + "/" + row["subset"], row["id"]): float(row["correct"]) for row in rows}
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
    return result, rows, report


def prepare(root):
    import torch
    from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.rl import COST_PER_TOKEN, PROBLEM_SOURCES, excluded_problems
    from scripts.evaluate import OFFICIAL_CONFIG
    from scripts.plan_budget import cost as plan_cost, print_report as print_budget_report

    assert OFFICIAL_CONFIG == EVAL_CONFIG
    with torch.device("meta"):
        model = GPT(GPTConfig(**MODEL_CONFIG))
    unit_flops = model.estimate_flops()
    assert unit_flops * POSITIONS == RATE

    base_path = (root / "nanochat/base_checkpoints/w2/model_004737.pt").resolve()
    assert sha(base_path) == BASE_SHA
    base_ledger = stages(read(metadata(base_path)))
    assert len(base_ledger) == 1 and base_ledger[0]["stage"] == "base_train"
    assert stage_total(base_ledger) == BASE_FLOPS == unit_flops * base_ledger[0]["tokens"]

    # Solve maximum symmetric parent update count P keeping strict plan_budget <= 3e18 - SAFETY_MARGIN_FLOPS
    d14_spec = {"depth": 14, "aspect_ratio": 64, "head_dim": 128, "max_seq_len": 1024, "window_pattern": "L"}
    def make_plan(sft_steps, rl_code_tokens):
        train = [
            {"model": "policy", "stage": "pretraining", "tokens": 4737 * 524_288},
            {"model": "policy", "stage": "sft", "steps": sft_steps, "batch_size": 96},
        ]
        if rl_code_tokens > 0:
            train.append({"model": "policy", "stage": "rl", "math_tokens": 0, "code_tokens": rl_code_tokens})
        return {"models": {"policy": d14_spec}, "train": train}

    parent_updates = None
    for p in range(FULL_PARENT_T50, 0, -1):
        rep = plan_cost(make_plan(2 * (p + TAIL_UPDATES), RL_CODE_TOKENS), budget=CAP)
        if rep["total"] <= CAP - SAFETY_MARGIN_FLOPS:
            parent_updates = p
            break
    assert parent_updates == 431, f"Expected 431 parent updates, got {parent_updates}"
    over_rep = plan_cost(make_plan(2 * (434 + TAIL_UPDATES), RL_CODE_TOKENS), budget=CAP)
    assert over_rep["total"] > CAP

    parent_horizon = round(Fraction(FULL_HORIZON_W34 * parent_updates, FULL_PARENT_W34))
    assert parent_horizon == round(Fraction(FULL_HORIZON_T50 * parent_updates, FULL_PARENT_T50)) == 676
    short_sft_updates = 2 * (parent_updates + TAIL_UPDATES)  # 962
    sft_removed = 2 * (FULL_PARENT_T50 + TAIL_UPDATES) - short_sft_updates  # 554
    ctrl_flops = BASE_FLOPS + short_sft_updates * RATE

    ctrl_report = plan_cost(make_plan(short_sft_updates, 0), budget=CAP)
    rl_report = plan_cost(make_plan(short_sft_updates, RL_CODE_TOKENS), budget=CAP)
    assert ctrl_report["total"] == ctrl_flops <= CAP
    planned_rl_flops = round(RL_CODE_TOKENS * COST_PER_TOKEN * unit_flops)
    assert isclose(rl_report["rows"][2][3], planned_rl_flops, rel_tol=0, abs_tol=1)
    assert rl_report["total"] <= CAP

    print("=== Official scripts.plan_budget verification ===")
    print_budget_report(make_plan(short_sft_updates, RL_CODE_TOKENS), rl_report)
    print(f"Parent length P={parent_updates} (horizon={parent_horizon}), tail={TAIL_UPDATES} (horizon={TAIL_HORIZON})")
    print(f"P=434 would cost {over_rep['total']:,.0f} FLOPs (> strict CAP {CAP:,.0f}).")
    print(f"Strict planned headroom at P={parent_updates}: {CAP - rl_report['total']:,.0f} FLOPs "
          f"(safety margin >= {SAFETY_MARGIN_FLOPS:,.0f}).\n")

    # Verify SFT and RL data manifests.
    sft_fingerprints = fingerprints(("gsm8k", "mbpp", "tinygsm", "metamathqa"), "sft")
    w41 = Path(os.environ["W56_W41B"])
    if (w41 / "budget.json").exists():
        # Verify SFT manifests match W52/W41 design where present
        w41_design = read(Path("/scratch/bche/cs433-weight-averaging-6a85a28-w41/plan.json"))["design"]
        sft_dir = root / "nanochat/data/sft"
        for src in ("gsm8k", "mbpp", "tinygsm", "metamathqa"):
            expected_fp = w41_design["data"]["parent"].get(src)
            if expected_fp is not None:
                assert read(sft_dir / src / "manifest.json")["fingerprint"] == expected_fp

    rl_fingerprints = fingerprints(("gsm8k", "mbpp", "tinygsm"), "rl")
    for source in rl_fingerprints:
        manifest = read_manifest(source, "rl")
        assert manifest["spec"] == PROBLEM_SOURCES[source]
        assert manifest["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))

    # Verify 52.49% submission evaluation artifact.
    w59 = Path(os.environ["W56_W59"])
    index = []
    _, _, sub_report = load_eval(
        w59 / "rerun-a/evaluation.json", w59 / "rerun-a/predictions.jsonl",
        "/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/submission/policy",
        SUBMISSION_FLOPS, 0.0, EVAL_CONFIG, index,
    )
    assert isclose(sub_report["summary"]["final_score"], SUBMISSION_SCORE, rel_tol=0, abs_tol=1e-9)
    print(f"Verified 52.49% submission baseline: {sub_report['summary']['final_score']:.4%}")

    # Verify fresh seed blocks r02/r03 are disjoint from historical studies and r01.
    historical_used = set()
    w41b = Path(os.environ["W56_W41B"])
    if (w41b / "budget.json").exists():
        historical_used.update(b["seed"] for b in read(w41b / "budget.json")["branches"])
    w51 = Path(os.environ["W56_W51"])
    if (w51 / "plan.json").exists():
        historical_used.update(b["seed"] for b in read(w51 / "plan.json")["branches"])
    w52 = Path(os.environ["W56_W52"])
    if (w52 / "plan.json").exists():
        for r in read(w52 / "plan.json")["recipes"]:
            historical_used.update(r["parent_seeds"])
            historical_used.update(t["seed"] for t in r["tails"])
    w52b = w52.parent / "cs433-weight-averaging-0d48585-w52b/plan.json"
    if w52b.exists():
        w52b_plan = read(w52b)
        for item in w52b_plan.get("branches", []):
            for k in ("parent_seed", "tail_seed", "seed"):
                if k in item:
                    historical_used.add(item[k])
    w53_plan = w52.parent / "cs433-rl-soup-0d48585-w53/plan.json"
    if w53_plan.exists():
        for b in read(w53_plan)["branches"]:
            historical_used.add(b["seed"])

    r01_seeds = {s for pair in SEED_BLOCKS[1] for s in pair}
    assert r01_seeds == {52131, 52132, 52133, 52134}
    fresh_used = set(historical_used) | r01_seeds

    branches, controls, rl_runs = [], [], []
    for rep in (1, 2, 3):
        rep_pairs = SEED_BLOCKS[rep]
        rep_seeds = [s for pair in rep_pairs for s in pair]
        if rep > 1:
            assert not set(rep_seeds) & fresh_used, (rep, rep_seeds)
            fresh_used.update(rep_seeds)
        for b_idx, (pseed, tseed) in enumerate(rep_pairs, 1):
            branches.append({
                "replicate": rep,
                "branch": b_idx,
                "pseed": pseed,
                "tseed": tseed,
                "label": f"r0{rep}-b{b_idx}",
                "parent_updates": parent_updates,
                "parent_horizon": parent_horizon,
                "tail_updates": TAIL_UPDATES,
                "tail_horizon": TAIL_HORIZON,
                "lineage_flops": BASE_FLOPS + (parent_updates + TAIL_UPDATES) * RATE,
            })
        controls.append({
            "replicate": rep,
            "arm": "no-rl-control",
            "tag": f"no-rl-control-r0{rep}",
            "branches": [{"pseed": p, "tseed": t} for p, t in rep_pairs],
            "parent_updates": parent_updates,
            "tail_updates": TAIL_UPDATES,
            "flops": ctrl_flops,
        })
        rl_runs.append({
            "replicate": rep,
            "arm": "code-rl",
            "tag": f"code-rl-r0{rep}",
            "ctrl_tag": f"no-rl-control-r0{rep}",
            "math": 0,
            "code": RL_CODE_TOKENS,
            "start_flops": ctrl_flops,
            "planned_rl_flops": planned_rl_flops,
            "planned_total_flops": ctrl_flops + planned_rl_flops,
        })

    plan = {
        "base": {
            "path": str(base_path),
            "sha256": BASE_SHA,
            "meta_sha256": sha(metadata(base_path)),
        },
        "base_flops": BASE_FLOPS,
        "rate_flops": RATE,
        "unit_flops": unit_flops,
        "model_config": MODEL_CONFIG,
        "eval_config": EVAL_CONFIG,
        "parent_updates": parent_updates,
        "parent_horizon": parent_horizon,
        "tail_updates": TAIL_UPDATES,
        "tail_horizon": TAIL_HORIZON,
        "short_sft_updates": short_sft_updates,
        "sft_updates_removed": sft_removed,
        "ctrl_flops": ctrl_flops,
        "rl_code_tokens": RL_CODE_TOKENS,
        "planned_rl_flops": planned_rl_flops,
        "planned_total_flops": ctrl_flops + planned_rl_flops,
        "sft_fingerprints": sft_fingerprints,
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

    repo = Path(os.environ["W56_REPO"])
    adapter = repo / "runs/sft-redesign/adapter.py"
    train_parent = repo / "runs/submission-best/train_parent.py"
    chat_sft = repo / "scripts/chat_sft.py"

    pseed = branch["pseed"]
    tseed = branch["tseed"]
    p_steps = branch["parent_updates"]
    p_horizon = branch["parent_horizon"]
    parent_tag = f"parent-{label}-s{pseed}"
    tail_tag = f"tail-{label}-s{tseed}"

    def run_sft(stage_tag, entry_path, seed, args_list):
        receipt_dir = out / stage_tag
        receipt_dir.mkdir(exist_ok=True)
        env = dict(
            os.environ,
            NANOCHAT_BASE_DIR=str(data),
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            W27_RECEIPT_DIR=str(receipt_dir),
        )
        torchrun = str(Path(sys.executable).with_name("torchrun"))
        cmd = [
            torchrun, "--standalone", "--nproc_per_node=1", "--master_port", str(free_port()),
            "--", str(adapter), "deterministic", str(entry_path), "--",
            "--load-optimizer", "0", "--val-every", "-1", "--run", "dummy",
            "--seed", str(seed), *args_list,
        ]
        logfile = out / f"{stage_tag}.log"
        with logfile.open("w", encoding="utf-8") as log:
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        receipt = receipt_dir / "rank-0.json"
        strict = read(receipt)
        assert strict["gpu"] == "NVIDIA L40S" and strict["world_size"] == 1
        assert strict["deterministic"] and strict["math_sdp"] and not strict["deterministic_warn_only"]
        assert not any(strict[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
        assert f"SFT seed: {seed}" in logfile.read_text(encoding="utf-8")
        return receipt

    parent_pt = ckpt(out, "chatsft_checkpoints", parent_tag, p_steps)
    if not parent_pt.exists():
        p_receipt = run_sft("parent", train_parent, pseed, [
            "--source", "base", "--model-tag", "w2", "--model-step", "4737", "--output-tag", parent_tag,
            "--max-seq-len", "512", "--device-batch-size", "12", "--batch-size", "192",
            "--mixture", PARENT_MIX, "--num-iterations", str(p_horizon), "--stop-after", str(p_steps),
            "--init-lr-frac", "0.8", "--save-every", "-1",
        ])
    else:
        p_receipt = out / "parent/rank-0.json"

    tail_pt = ckpt(out, "chatsft_checkpoints", tail_tag, TAIL_UPDATES)
    if not tail_pt.exists():
        t_receipt = run_sft("tail", chat_sft, tseed, [
            "--source", "sft", "--model-tag", parent_tag, "--model-step", str(p_steps), "--output-tag", tail_tag,
            "--max-seq-len", "192", "--device-batch-size", "32", "--batch-size", "512",
            "--mixture", TAIL_MIX, "--num-iterations", str(TAIL_HORIZON), "--stop-after", str(TAIL_UPDATES),
            "--save-every", str(TAIL_UPDATES), "--init-lr-frac", "0.4",
            "--warmdown-ratio", "0.5", "--embedding-lr", "0.3", "--unembedding-lr", "0.008", "--matrix-lr", "0.02",
        ])
    else:
        t_receipt = out / "tail/rank-0.json"

    base_stages = stages(read(metadata(Path(plan["base"]["path"]))))
    p_meta = read(metadata(parent_pt))
    t_meta = read(metadata(tail_pt))
    assert p_meta["model_config"] == t_meta["model_config"] == plan["model_config"]
    assert stages(p_meta)[:-1] == base_stages
    assert stages(t_meta)[:-1] == stages(p_meta)
    p_stage, t_stage = stages(p_meta)[-1], stages(t_meta)[-1]
    assert p_stage["stage"] == "sft" and p_stage["step"] == p_steps and p_stage["flops"] == p_steps * RATE
    assert t_stage["stage"] == "sft" and t_stage["step"] == TAIL_UPDATES and t_stage["flops"] == TAIL_UPDATES * RATE
    assert stage_total(stages(t_meta)) == branch["lineage_flops"]
    write(ready_file, {
        "branch": branch,
        "parent": {
            "path": str(parent_pt), "sha256": sha(parent_pt),
            "meta_sha256": sha(metadata(parent_pt)), "receipt_sha256": sha(p_receipt),
        },
        "tail": {
            "path": str(tail_pt), "sha256": sha(tail_pt),
            "meta_sha256": sha(metadata(tail_pt)), "receipt_sha256": sha(t_receipt),
        },
    })
    print(f"Verified SFT branch {label} (seeds {pseed}/{tseed}): {branch['lineage_flops']:,} FLOPs")


def eval_capture(env, model_spec, stem):
    capture = Path(os.environ["W56_SFT_FINAL"]) / "shared/w5-capture.py"
    cmd = [
        sys.executable, str(capture), "--model", model_spec,
        "--output", f"{stem}.json", "--save-outputs", f"{stem}.predictions.jsonl",
        "--diagnostics", f"{stem}.calls.json",
    ]
    subprocess.run(cmd, check=True, env=env)


def publish_checkpoint(weight_path, tag, provenance):
    archive = Path(os.environ["W56_ARCHIVE"]) / tag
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
    tmp_sums.write_text(sums, encoding="utf-8")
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

    out = root / "soups" / tag
    data = out / "nanochat"
    data.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer", "data"):
        link = data / name
        if not link.is_symlink():
            link.symlink_to(root / "nanochat" / name)

    repo = Path(os.environ["W56_REPO"])
    ckpt_dir = data / "chatsft_checkpoints" / tag
    target = ckpt_dir / "model_000000.pt"
    if not target.exists():
        exporter = repo / "runs/weight-averaging/export_split2.py"
        cmd = [
            sys.executable, str(exporter),
            inputs[0]["path"], inputs[1]["path"],
            "--out", str(ckpt_dir),
            "--expected-flops", str(plan["ctrl_flops"]),
        ]
        subprocess.run(cmd, check=True)

    meta_out = read(metadata(target))
    total = int(meta_out["compute_ledger"]["train_flops"])
    assert total == plan["ctrl_flops"] <= CAP
    assert len(meta_out["compute_ledger"]["stages"]) == 5

    record = {
        "arm": "no-rl-control",
        "replicate": rep,
        "branches": ctrl["branches"],
        "sha256": sha(target),
        "train_flops_exact": total,
        "base": plan["base"],
        "ingredients": [
            {**info, "weight_numerator": 1, "weight_denominator": 2, "compute_ledger": meta["compute_ledger"]}
            for info, meta in zip(inputs, metas, strict=True)
        ],
    }

    env = dict(os.environ, NANOCHAT_BASE_DIR=str(data))
    stem = root / "results" / tag
    eval_capture(env, f"sft:{tag}:0", stem)
    load_eval(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
              f"sft:{tag}:0", total, 0.0, plan["eval_config"], [])
    publish_checkpoint(target, tag, record)
    done.touch()
    print(f"Completed and published {tag}: {total:,} FLOPs")


def audit_rl_checkpoints(rl_dir, expected_parent_stages, expected_parent_str, expected_tag, expected_rl_sources):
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
        assert last["math_tokens"] == 0 and last["code_tokens"] > 0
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
    ctrl_tag = spec["ctrl_tag"]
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
    with (out / "rl.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    rl_dir = data / "chatrl_checkpoints" / tag
    rows = audit_rl_checkpoints(
        rl_dir, ctrl_meta["compute_ledger"]["stages"],
        f"sft:{ctrl_tag}:0", tag, expected_rl_sources,
    )
    final_step = max(rows)
    final_meta = rows[final_step]
    final_stage = final_meta["compute_ledger"]["stages"][-1]
    assert final_stage["math_tokens"] == 0 and final_stage["code_tokens"] >= spec["code"]

    # Prospective rule: score ONLY the final RL checkpoint, never intermediate checkpoints.
    final_flops = final_meta["compute_ledger"]["train_flops"]
    if final_flops > CAP:
        print(f"{SCOUTING}: {tag} final step {final_step} FLOPs {final_flops:.0f}", file=sys.stderr)
        raise RuntimeError(f"{tag} final checkpoint exceeded strict 3e18 CAP: {final_flops}")

    stem = root / "results" / tag
    eval_capture(env, f"rl:{tag}:{final_step}", stem)
    load_eval(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
              f"rl:{tag}:{final_step}", final_flops, final_stage["flops"], plan["eval_config"], [])
    weight_path = ckpt(out, "chatrl_checkpoints", tag, final_step)
    publish_checkpoint(weight_path, tag, {
        "arm": spec["arm"],
        "replicate": rep,
        "final_step": final_step,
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
    print(f"Completed and published {tag} (step {final_step}): {final_flops:,} FLOPs")


def load_arm_result(root, plan, tag, config, index):
    done = root / "results" / f"{tag}.done"
    if not done.exists():
        return None
    archive = Path(os.environ["W56_ARCHIVE"]) / tag
    info = read(archive / "ingredients.json")
    if tag.startswith("no-rl-control"):
        expected_total = info["train_flops_exact"]
        expected_rl = 0.0
        model_spec = f"sft:{tag}:0"
    else:
        expected_total = info["train_flops"]
        expected_rl = info["rl_flops"]
        model_spec = f"rl:{tag}:{info['final_step']}"
    stem = root / "results" / tag
    scores, preds, report = load_eval(
        stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
        model_spec, expected_total, expected_rl, config, index,
    )
    calls = read(stem.with_suffix(".calls.json"))
    return {"scores": scores, "info": info, "calls": calls, "preds": preds, "report": report}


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


def print_paired_table(title, panel_a, panel_b, name_a, name_b, *, seed_ci=False):
    a_means = run_means(panel_a)
    b_means = run_means(panel_b)
    a_mean = a_means.mean(axis=0)
    b_mean = b_means.mean(axis=0)
    by_item = [np.mean(a, axis=0) - np.mean(b, axis=0) for a, b in zip(zip(*panel_a), zip(*panel_b))]
    ci = item_intervals([x[None, :] for x in by_item])

    print(f"### {title}\n")
    if seed_ci:
        print(f"| Metric | {name_a} | {name_b} | Δ (pp) | Paired item 95% CI (pp) | Seed 95% CI (df=2, pp) |")
        print("|---|---:|---:|---:|---|---|")
    else:
        print(f"| Metric | {name_a} | {name_b} | Δ (pp) | Paired item 95% CI (pp) |")
        print("|---|---:|---:|---:|---|")
    t_crit = 4.3026527297
    for i, label in enumerate(LABELS):
        delta_pp = 100 * (a_mean[i] - b_mean[i])
        lo, hi = 100 * ci[i]
        row = f"| {label} | {a_mean[i]:.2%} | {b_mean[i]:.2%} | {delta_pp:+.2f} | [{lo:+.2f}, {hi:+.2f}] |"
        if seed_ci:
            diff_vec = 100 * (a_means[:, i] - b_means[:, i])
            half = t_crit * diff_vec.std(ddof=1) / sqrt(len(diff_vec))
            row += f" [{delta_pp - half:+.2f}, {delta_pp + half:+.2f}] |"
        print(row)
    print()


def collect(root, plan):
    config = plan["eval_config"]
    index = []
    w59 = Path(os.environ["W56_W59"])
    sub_scores, _, sub_report = load_eval(
        w59 / "rerun-a/evaluation.json", w59 / "rerun-a/predictions.jsonl",
        "/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/submission/policy",
        SUBMISSION_FLOPS, 0.0, config, index,
    )
    sub_means = run_means([sub_scores])[0]

    loaded = {}
    for rep in (1, 2, 3):
        for arm in ("no-rl-control", "code-rl"):
            tag = f"{arm}-r0{rep}"
            res = load_arm_result(root, plan, tag, config, index)
            if res is not None:
                loaded[(arm, rep)] = res

    print("# W56 40M code-only RL on split2-t50\n")
    print(f"- **Shortened parent:** `{plan['parent_updates']}` updates (horizon `{plan['parent_horizon']}`), "
          f"keeping `{plan['tail_updates']}`-update tails (`{2 * (plan['parent_updates'] + plan['tail_updates'])}` total SFT updates across 2 branches; "
          f"`{plan['sft_updates_removed']}` SFT updates removed vs full `split2-t50`).")
    print(f"- **Code-only RL budget:** `{RL_CODE_TOKENS:,}` tokens (`scripts.plan_budget` cost "
          f"`{plan['planned_rl_flops']:,}` FLOPs; planned total `{plan['planned_total_flops']:,}` FLOPs <= `3e18`; "
          f"only the final checkpoint scored).")
    print(f"- **52.49% submission reference:** `{sub_means[0]:.4%}` "
          f"(Arith `{sub_means[1]:.2%}`, GSM8K `{sub_means[2]:.2%}`, PyMath `{sub_means[3]:.2%}`, MBPP `{sub_means[4]:.2%}`; "
          f"`{SUBMISSION_FLOPS:,}` FLOPs).\n")

    print("## Per-replicate scores and exact ledgers\n")
    print("| Arm | Rep | Branches (p/t seeds) | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Code RL tok | RL FLOPs | Total FLOPs | FLOPs/RL tok |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    print("| submission-t50 | r01 | 52131/52133, 52132/52134 | "
          + " | ".join(f"{x:.2%}" for x in sub_means)
          + f" | 0 | 0 | {SUBMISSION_FLOPS:,} | — |")
    for arm in ("no-rl-control", "code-rl"):
        for rep in (1, 2, 3):
            res = loaded.get((arm, rep))
            seeds_str = ", ".join(f"{p}/{t}" for p, t in SEED_BLOCKS[rep])
            if res is None:
                print(f"| {arm} | r0{rep} | {seeds_str} | Pending | — | — | — | — | — | — | — | — |")
                continue
            means = run_means([res["scores"]])[0]
            b = res["report"]["budget"]
            info = res["info"]
            if arm == "no-rl-control":
                ctok, rl_f, rate_str = 0, 0, "—"
            else:
                ctok = int(info["code_tokens"])
                rl_f = int(round(info["rl_flops"]))
                rate_str = f"{info['rl_flops'] / ctok:,.0f}"
            print(f"| {arm} | r0{rep} | {seeds_str} | "
                  + " | ".join(f"{x:.2%}" for x in means)
                  + f" | {ctok:,} | {rl_f:,} | {int(round(b['total_flops'])):,} | {rate_str} |")
    print()

    ctrl_reps = [r for r in (1, 2, 3) if ("no-rl-control", r) in loaded]
    rl_reps = [r for r in (1, 2, 3) if ("code-rl", r) in loaded]
    if len(ctrl_reps) == 3 and len(rl_reps) == 3:
        ctrl_panel = [loaded[("no-rl-control", r)]["scores"] for r in (1, 2, 3)]
        rl_panel = [loaded[("code-rl", r)]["scores"] for r in (1, 2, 3)]
        print("## Paired comparisons\n")
        print_paired_table("code-rl vs matched no-rl-control (n = 3 soups)", rl_panel, ctrl_panel,
                           "code-rl", "no-rl-control", seed_ci=True)
        print_paired_table("code-rl (n = 3 soups) vs 52.49% submission", rl_panel, [sub_scores],
                           "code-rl (3 soups)", "52.49% sub")
        print_paired_table("no-rl-control (n = 3 soups) vs 52.49% submission", ctrl_panel, [sub_scores],
                           "ctrl (3 soups)", "52.49% sub")
        print_paired_table("Matched submitted seeds r01 (52131-52134): code-rl vs 52.49% submission",
                           [loaded[("code-rl", 1)]["scores"]], [sub_scores], "code-rl r01", "52.49% sub")

    if ctrl_reps or rl_reps:
        neg_ids = arithmetic_neg_sub_ids()
        print("## Arithmetic calculator call behaviour (200 items/rep; 25 negative-subtraction items)\n")
        print("| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ("no-rl-control", "code-rl"):
            reps = ctrl_reps if arm == "no-rl-control" else rl_reps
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
            acc_c = f"{100 * c['correct_called'] / c['called']:.1f}%" if c["called"] else "—"
            acc_u = f"{100 * c['correct_uncalled'] / c['uncalled']:.1f}%" if c["uncalled"] else "—"
            print(f"| {arm} | {len(reps)} | {100 * c['correct'] / n:.2f}% | "
                  f"{c['called']}/{n} ({100 * c['called'] / n:.1f}%) | {c['total_calls']} | {c['returned']} | "
                  f"{acc_c} | {acc_u} | {c['neg_called']}/{c['neg_n']} | {100 * c['neg_correct'] / c['neg_n']:.1f}% |")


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
