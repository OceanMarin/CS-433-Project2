"""Prepare, run, audit, and report W70 (code-only RL before averaging: rl-code-then-soup)."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
from statistics import stdev
import subprocess
import sys

import numpy as np


CAP = 3_000_000_000_000_000_000
BASE_FLOPS = 2_830_116_177_932_451_840
POSITIONS = 192 * 512
UNIT_FLOPS = 1_139_543_640
RATE = UNIT_FLOPS * POSITIONS  # 112,021,697,986,560
PARENT_UPDATES = 457
TAIL_UPDATES = 25
BRANCH_SFT_FLOPS = (PARENT_UPDATES + TAIL_UPDATES) * RATE  # 53,994,458,429,521,920
BRANCH_LINEAGE_FLOPS = BASE_FLOPS + BRANCH_SFT_FLOPS  # 2,884,110,636,361,973,760
SHORT_SOUP_FLOPS = BASE_FLOPS + 2 * BRANCH_SFT_FLOPS  # 2,938,105,094,791,495,680

ARM = "rl-code-then-soup"
BRANCH_MATH_TOKENS = 0
BRANCH_CODE_TOKENS = 19_500_000
TOTAL_RL_TOKENS = 2 * (BRANCH_MATH_TOKENS + BRANCH_CODE_TOKENS)  # 39,000,000
SAVE_EVERY = 100
REPLICATES = (1, 2, 3)

SEED_BLOCKS = {
    1: (53101, 53102),
    2: (53201, 53202),
    3: (53301, 53302),
}

SUBSETS = {
    "math/arithmetic": 200,
    "math/gsm8k_easy": 147,
    "code/python_math": 200,
    "code/mbpp_easy": 91,
}
LABELS = ("Overall", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")
SCOUTING = "SCOUTING ONLY, not submittable"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata(path):
    path = Path(path)
    return path.with_name(path.name.replace("model_", "meta_")).with_suffix(".json")


def rl_ckpt(run_root, tag, step):
    return Path(run_root) / "nanochat/chatrl_checkpoints" / tag / f"model_{step:06d}.pt"


def exact_int(value):
    """Convert an integer or exact-integer float64 ledger value to Python int."""
    if isinstance(value, bool):
        raise TypeError(f"Boolean is not a valid ledger integer: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"Non-integer float ledger value: {value!r}")
        return int(value)
    raise TypeError(f"Unsupported ledger value type: {type(value).__name__}")


def stages(meta):
    return meta["compute_ledger"]["stages"]


def union_stage_records(metas):
    """Union stage records by UID so shared pretraining counts once and distinct branches count separately."""
    unique = {}
    for meta in metas:
        for stage in stages(meta):
            uid = stage["uid"]
            if uid in unique:
                assert unique[uid] == stage, f"Conflicting stage record for uid {uid}"
            else:
                unique[uid] = stage
    return list(unique.values())


def exact_stage_sum(stage_list):
    return sum(exact_int(s["flops"]) for s in stage_list)


def average(paths):
    """Exact FP64 uniform parameter average (copied from W41/W53 soup.py)."""
    import torch

    states = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in paths]
    result = {}
    for state in states[1:]:
        assert state.keys() == states[0].keys()
    for key, first in states[0].items():
        tensors = [state[key] for state in states[1:]]
        assert all(t.shape == first.shape and t.dtype == first.dtype for t in tensors), key
        if first.is_floating_point():
            accumulator = first.to(torch.float64, copy=True)
            for tensor in tensors:
                accumulator.add_(tensor)
            result[key] = accumulator.div_(len(states)).to(first.dtype)
        else:
            assert all(torch.equal(first, tensor) for tensor in tensors), key
            result[key] = first.clone()
    return result


def eval_capture(env, model_spec, stem):
    capture = Path(os.environ["W70_CAPTURE"])
    cmd = [
        sys.executable, str(capture), "--model", model_spec,
        "--output", f"{stem}.json", "--save-outputs", f"{stem}.predictions.jsonl",
        "--diagnostics", f"{stem}.calls.json",
    ]
    subprocess.run(cmd, check=True, env=env)


def publish_checkpoint(weight_path, tag, provenance):
    archive = Path(os.environ["W70_ARCHIVE"]) / tag
    archive.mkdir(parents=True, exist_ok=True)
    meta_path = metadata(weight_path)
    links = [(Path(weight_path), sha(weight_path)), (meta_path, sha(meta_path))]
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


def load_evaluation(stem, model, expected_total, expected_rl, config, index):
    """Verify official evaluation JSON + predictions.jsonl and return per-subset item score arrays."""
    stem = Path(stem)
    report = read(stem.with_suffix(".json"))
    assert (report["model"], report["suite"], report["config"]) == (model, "data/val", config), (
        report["model"], model
    )
    budget = report["budget"]
    assert budget["data_flops"] == 0
    assert budget["within_budget"] and budget["total_flops"] <= CAP
    # Allow float64 ULP drift (<= 4096 FLOPs at ~3e18) between float64 accumulation and exact integer sum.
    assert abs(exact_int(budget["total_flops"]) - exact_int(expected_total)) <= 4096, (
        budget["total_flops"], expected_total
    )
    assert abs(exact_int(budget["rl_flops"]) - exact_int(expected_rl)) <= 4096, (
        budget["rl_flops"], expected_rl
    )
    rows = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert report["summary"]["num_problems"] == len(rows) == sum(SUBSETS.values())
    keys = {(row["family"] + "/" + row["subset"], row["id"]) for row in rows}
    assert len(keys) == len(rows)
    for row in rows:
        assert isinstance(row["correct"], bool)
    item_scores = {(row["family"] + "/" + row["subset"], row["id"]): row["correct"] for row in rows}
    if not index:
        for subset, length in SUBSETS.items():
            index.append(sorted(key for key in keys if key[0] == subset))
            assert len(index[-1]) == length
    assert keys == {key for group in index for key in group}
    result = tuple(np.array([item_scores[key] for key in group], dtype=float) for group in index)
    means = [float(values.mean()) for values in result]
    for subset, accuracy in zip(SUBSETS, means, strict=True):
        assert isclose(report["summary"]["subsets"][subset]["accuracy"], accuracy, rel_tol=0, abs_tol=1e-12)
    assert isclose(report["summary"]["final_score"], np.mean(means), rel_tol=0, abs_tol=1e-12)
    return result, report


def item_intervals(delta):
    """Exact W53/W41 stratified item-level 95% bootstrap CI (20,000 resamples, rng seed 433)."""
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


def audit_branch_rl_dir(rl_dir, expected_parent_stages, expected_parent_str, expected_tag,
                        expected_rl_sources, branch_lineage_flops):
    """Audit every saved RL checkpoint of one branch with exact integer arithmetic (no ULP int() trap)."""
    rows = {}
    prev_flops = 0
    prev_tokens = 0
    for path in sorted(Path(rl_dir).glob("meta_*.json")):
        step = int(path.stem.split("_")[1])
        if step == 0:
            continue
        meta = read(path)
        ledger = meta["compute_ledger"]
        st = ledger["stages"]
        assert st[:-1] == expected_parent_stages, f"Parent stages mismatch at step {step}"
        assert len({s["uid"] for s in st}) == len(st) == 4
        last = st[-1]
        assert last["stage"] == "rl" and last["step"] == step
        assert last["model_tag"] == expected_tag and last["parent"] == expected_parent_str
        assert last["data"] == {"rl": expected_rl_sources}
        math_tok = exact_int(last["math_tokens"])
        code_tok = exact_int(last["code_tokens"])
        assert math_tok == 0, f"Unexpected math tokens at step {step}: {math_tok}"
        assert code_tok > 0, f"Expected positive code tokens at step {step}"
        rl_flops = exact_int(last["flops"])
        rollout_flops = exact_int(last["rollout_flops"])
        assert rl_flops > rollout_flops > 0
        exact_parent = exact_stage_sum(st[:-1])
        assert exact_parent == branch_lineage_flops, (exact_parent, branch_lineage_flops)
        exact_branch_total = exact_parent + rl_flops
        # scripts/chat_rl.py computes ledger["train_flops"] via float64 addition; check float64 equality
        # AND bounded ULP difference instead of exact int(a + b) == int(a) + int(b).
        stored_total_f = float(ledger["train_flops"])
        expected_total_f = float(exact_parent) + float(rl_flops)
        assert stored_total_f == expected_total_f, (step, stored_total_f, expected_total_f)
        assert abs(exact_int(stored_total_f) - exact_branch_total) <= 2048, (step, stored_total_f, exact_branch_total)
        assert exact_branch_total <= CAP and stored_total_f <= CAP
        assert rl_flops > prev_flops and code_tok > prev_tokens, (step, rl_flops, prev_flops, code_tok, prev_tokens)
        prev_flops = rl_flops
        prev_tokens = code_tok
        pt = path.with_name(f"model_{step:06d}.pt")
        assert pt.is_file() and pt.stat().st_size > 0
        rows[step] = {
            "meta": meta,
            "step": step,
            "math_tokens": math_tok,
            "code_tokens": code_tok,
            "rl_flops": rl_flops,
            "rollout_flops": rollout_flops,
            "branch_total_flops": exact_branch_total,
            "stored_train_flops": exact_int(stored_total_f),
            "pt_path": str(pt),
            "meta_path": str(path),
        }
    assert rows, f"No RL checkpoints in {rl_dir}"
    return rows


def prepare(root):
    import torch
    from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.rl import COST_PER_TOKEN, PROBLEM_SOURCES, excluded_problems
    from scripts.evaluate import OFFICIAL_CONFIG
    from scripts.plan_budget import cost as plan_cost, print_report as print_budget_report

    w53 = Path(os.environ["W70_W53"])
    w53_plan = read(w53 / "plan.json")
    design = w53_plan["design"]
    assert OFFICIAL_CONFIG == design["eval_config"]

    with torch.device("meta"):
        model = GPT(GPTConfig(**design["model_config"]))
    unit_flops = model.estimate_flops()
    assert unit_flops == UNIT_FLOPS
    assert unit_flops * POSITIONS == RATE == design["flops_per_update"]

    # Official scripts.plan_budget verification BEFORE submitting.
    d14_spec = {"depth": 14, "aspect_ratio": 64, "head_dim": 128, "max_seq_len": 1024, "window_pattern": "L"}
    rl_plan = {
        "models": {"policy": d14_spec},
        "train": [
            {"model": "policy", "stage": "pretraining", "tokens": 4737 * 524_288},
            {"model": "policy", "stage": "sft", "steps": 2 * (PARENT_UPDATES + TAIL_UPDATES), "batch_size": 96},
            {"model": "policy", "stage": "rl", "math_tokens": 0, "code_tokens": TOTAL_RL_TOKENS},
        ],
    }
    rl_report = plan_cost(rl_plan, budget=CAP)
    planned_rl_flops = round(TOTAL_RL_TOKENS * COST_PER_TOKEN * unit_flops)
    assert isclose(rl_report["rows"][2][3], planned_rl_flops, rel_tol=0, abs_tol=1)
    assert rl_report["total"] <= CAP, f"Planned total {rl_report['total']} exceeds strict CAP {CAP}"
    print("=== Official scripts.plan_budget verification (W70: 2 x 19.5M code RL) ===")
    print_budget_report(rl_plan, rl_report)
    print(
        f"\nStrict planned headroom: {CAP - rl_report['total']:,.0f} FLOPs "
        f"(pre-RL shortened soup = {SHORT_SOUP_FLOPS:,} FLOPs, remaining = {CAP - SHORT_SOUP_FLOPS:,} FLOPs)"
    )

    # Verify RL code data manifests (tinygsm + mbpp).
    rl_fingerprints = fingerprints(("tinygsm", "mbpp"), "rl")
    for source in rl_fingerprints:
        manifest = read_manifest(source, "rl")
        assert manifest["spec"] == PROBLEM_SOURCES[source]
        assert manifest["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))
        assert rl_fingerprints[source] == w53_plan["rl_fingerprints"][source]

    # Verify all 6 read-only W53 SFT branches against ready.json and exact integer ledgers.
    branches = []
    for rep in REPLICATES:
        expected_seeds = SEED_BLOCKS[rep]
        pair_metas = []
        for b_idx, seed in zip((1, 2), expected_seeds, strict=True):
            label = f"r0{rep}-b{b_idx}"
            ready_path = w53 / "branches" / label / "ready.json"
            ready = read(ready_path)
            assert ready["branch"]["replicate"] == rep and ready["branch"]["branch"] == b_idx
            assert ready["branch"]["seed"] == seed
            assert ready["branch"]["lineage_flops"] == BRANCH_LINEAGE_FLOPS
            tail_pt = Path(ready["tail"]["path"])
            tail_meta_path = metadata(tail_pt)
            assert tail_pt.is_file() and tail_meta_path.is_file()
            tail_sha = sha(tail_pt)
            meta_sha = sha(tail_meta_path)
            assert tail_sha == ready["tail"]["sha256"], (label, tail_sha)
            assert meta_sha == ready["tail"]["meta_sha256"], (label, meta_sha)
            tail_meta = read(tail_meta_path)
            assert tail_meta["model_config"] == design["model_config"]
            st = stages(tail_meta)
            assert [s["stage"] for s in st] == ["base_train", "sft", "sft"]
            assert exact_stage_sum(st) == BRANCH_LINEAGE_FLOPS
            pair_metas.append(tail_meta)
            branches.append({
                "slot": len(branches),
                "replicate": rep,
                "branch": b_idx,
                "seed": seed,
                "label": label,
                "w53_ready_path": str(ready_path),
                "w53_tail_dir": str(tail_pt.parent),
                "w53_tail_path": str(tail_pt),
                "w53_tail_sha256": tail_sha,
                "w53_tail_meta_path": str(tail_meta_path),
                "w53_tail_meta_sha256": meta_sha,
                "lineage_flops": BRANCH_LINEAGE_FLOPS,
                "math_tokens": BRANCH_MATH_TOKENS,
                "code_tokens": BRANCH_CODE_TOKENS,
                "output_tag": f"{ARM}-r0{rep}-b{b_idx}",
            })
        merged_sft = union_stage_records(pair_metas)
        assert [s["stage"] for s in merged_sft] == ["base_train", "sft", "sft", "sft", "sft"]
        assert exact_stage_sum(merged_sft) == SHORT_SOUP_FLOPS
        print(f"Verified read-only W53 SFT branches for r0{rep} (seeds {expected_seeds}): union = {SHORT_SOUP_FLOPS:,} FLOPs")

    replicates = [
        {
            "replicate": rep,
            "tag": f"{ARM}-r0{rep}",
            "seeds": list(SEED_BLOCKS[rep]),
            "branch_slots": [2 * (rep - 1), 2 * (rep - 1) + 1],
            "short_soup_flops": SHORT_SOUP_FLOPS,
            "branch_math_tokens": BRANCH_MATH_TOKENS,
            "branch_code_tokens": BRANCH_CODE_TOKENS,
            "total_rl_tokens": TOTAL_RL_TOKENS,
            "planned_rl_flops": planned_rl_flops,
            "planned_total_flops": SHORT_SOUP_FLOPS + planned_rl_flops,
        }
        for rep in REPLICATES
    ]

    plan = {
        "study": "W70",
        "arm": ARM,
        "w53_root": str(w53),
        "design": design,
        "base": w53_plan["base"],
        "base_flops": BASE_FLOPS,
        "unit_flops": unit_flops,
        "rate_flops": RATE,
        "parent_updates": PARENT_UPDATES,
        "tail_updates": TAIL_UPDATES,
        "branch_lineage_flops": BRANCH_LINEAGE_FLOPS,
        "short_soup_flops": SHORT_SOUP_FLOPS,
        "branch_math_tokens": BRANCH_MATH_TOKENS,
        "branch_code_tokens": BRANCH_CODE_TOKENS,
        "total_rl_tokens": TOTAL_RL_TOKENS,
        "save_every": SAVE_EVERY,
        "planned_rl_flops": planned_rl_flops,
        "planned_total_flops": SHORT_SOUP_FLOPS + planned_rl_flops,
        "rl_fingerprints": rl_fingerprints,
        "branches": branches,
        "replicates": replicates,
    }
    write(root / "plan.json", plan)
    print(f"Wrote plan.json: {len(branches)} branch RL slots, {len(replicates)} replicates.")


def run_branch(root, plan, slot):
    spec = plan["branches"][int(slot)]
    label = spec["label"]
    out_tag = spec["output_tag"]
    out = root / "runs" / out_tag
    done_file = out / "done.json"

    # Verify read-only W53 tail checkpoint before doing anything.
    sft_pt = Path(spec["w53_tail_path"])
    sft_meta_path = Path(spec["w53_tail_meta_path"])
    assert sha(sft_pt) == spec["w53_tail_sha256"], f"W53 tail hash mismatch for {label}"
    assert sha(sft_meta_path) == spec["w53_tail_meta_sha256"], f"W53 tail meta hash mismatch for {label}"
    sft_meta = read(sft_meta_path)

    if done_file.exists():
        receipt = read(done_file)
        final_pt = Path(receipt["final"]["pt_path"])
        final_meta = Path(receipt["final"]["meta_path"])
        assert sha(final_pt) == receipt["final"]["sha256"]
        assert sha(final_meta) == receipt["final"]["meta_sha256"]
        print(f"Reusing verified branch RL receipt for {out_tag} (step {receipt['final']['step']}).")
        return

    data = out / "nanochat"
    (data / "chatsft_checkpoints").mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer", "data"):
        link = data / name
        if link.is_symlink() or link.exists():
            assert link.resolve() == (root / "nanochat" / name).resolve()
        else:
            link.symlink_to(root / "nanochat" / name)

    link_tag = f"b{spec['branch']}-tail"
    sft_link = data / "chatsft_checkpoints" / link_tag
    if sft_link.is_symlink() or sft_link.exists():
        assert sft_link.resolve() == Path(spec["w53_tail_dir"]).resolve()
    else:
        sft_link.symlink_to(Path(spec["w53_tail_dir"]))

    # Remove any partial RL checkpoints from a prior failed attempt before launching fresh.
    rl_dir = data / "chatrl_checkpoints" / out_tag
    if rl_dir.exists():
        import shutil
        shutil.rmtree(rl_dir)

    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        NANOCHAT_BASE_DIR=str(data),
        XDG_CACHE_HOME=str(cache_dir),
        TORCHINDUCTOR_CACHE_DIR=str(cache_dir / "inductor"),
        TRITON_CACHE_DIR=str(cache_dir / "triton"),
    )

    cmd = [
        sys.executable, "-m", "scripts.chat_rl",
        "--source", "sft",
        "--model-tag", link_tag,
        "--model-step", "25",
        "--output-tag", out_tag,
        "--math-tokens", str(spec["math_tokens"]),
        "--code-tokens", str(spec["code_tokens"]),
        "--save-every", str(plan["save_every"]),
    ]
    logfile = out / "rl.log"
    with logfile.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    rows = audit_branch_rl_dir(
        rl_dir,
        stages(sft_meta),
        f"sft:{link_tag}:25",
        out_tag,
        plan["rl_fingerprints"],
        spec["lineage_flops"],
    )
    final_step = max(rows)
    final_row = rows[final_step]
    assert final_row["code_tokens"] >= spec["code_tokens"], (final_row["code_tokens"], spec["code_tokens"])
    assert all(
        row["code_tokens"] < spec["code_tokens"]
        for step, row in rows.items()
        if step != final_step
    )

    step_audit = {}
    for step, row in sorted(rows.items()):
        step_audit[str(step)] = {
            "step": step,
            "math_tokens": row["math_tokens"],
            "code_tokens": row["code_tokens"],
            "rl_flops": row["rl_flops"],
            "rollout_flops": row["rollout_flops"],
            "branch_total_flops": row["branch_total_flops"],
            "stored_train_flops": row["stored_train_flops"],
            "pt_path": row["pt_path"],
            "meta_path": row["meta_path"],
            "sha256": sha(row["pt_path"]),
            "meta_sha256": sha(row["meta_path"]),
        }

    receipt = {
        "slot": int(slot),
        "label": label,
        "replicate": spec["replicate"],
        "branch": spec["branch"],
        "seed": spec["seed"],
        "output_tag": out_tag,
        "node": os.environ.get("SLURMD_NODENAME", ""),
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "w53_tail": {
            "path": spec["w53_tail_path"],
            "sha256": spec["w53_tail_sha256"],
            "meta_sha256": spec["w53_tail_meta_sha256"],
        },
        "final_step": final_step,
        "final": step_audit[str(final_step)],
        "steps": step_audit,
    }
    write(done_file, receipt)
    print(
        f"Completed and audited {out_tag}: step {final_step}, "
        f"{final_row['code_tokens']:,} code tokens, RL FLOPs = {final_row['rl_flops']:,}"
    )


def run_soup(root, plan, rep):
    rep = int(rep)
    rep_spec = next(r for r in plan["replicates"] if r["replicate"] == rep)
    tag = rep_spec["tag"]
    done_marker = root / "results" / f"{tag}.done"
    if done_marker.exists():
        print(f"Replicate {tag} already completed.")
        return

    branch_receipts = {}
    branch_rows = {}
    for b_idx in (1, 2):
        b_tag = f"{tag}-b{b_idx}"
        b_done = root / "runs" / b_tag / "done.json"
        assert b_done.is_file(), f"Missing branch receipt {b_done}"
        rec = read(b_done)
        b_spec = next(b for b in plan["branches"] if b["replicate"] == rep and b["branch"] == b_idx)
        sft_meta = read(b_spec["w53_tail_meta_path"])
        assert sha(b_spec["w53_tail_path"]) == b_spec["w53_tail_sha256"]
        assert sha(b_spec["w53_tail_meta_path"]) == b_spec["w53_tail_meta_sha256"]
        rl_dir = root / "runs" / b_tag / "nanochat/chatrl_checkpoints" / b_tag
        rows = audit_branch_rl_dir(
            rl_dir,
            stages(sft_meta),
            f"sft:b{b_idx}-tail:25",
            b_tag,
            plan["rl_fingerprints"],
            b_spec["lineage_flops"],
        )
        # Re-verify every saved checkpoint hash against branch receipt.
        assert sorted(rows) == sorted(int(s) for s in rec["steps"])
        for step, row in rows.items():
            saved = rec["steps"][str(step)]
            assert sha(row["pt_path"]) == saved["sha256"]
            assert sha(row["meta_path"]) == saved["meta_sha256"]
        branch_receipts[b_idx] = rec
        branch_rows[b_idx] = rows

    f1, f2 = max(branch_rows[1]), max(branch_rows[2])
    assert branch_rows[1][f1]["code_tokens"] >= BRANCH_CODE_TOKENS
    assert branch_rows[2][f2]["code_tokens"] >= BRANCH_CODE_TOKENS

    # Audit strict <= 3e18 cap across EVERY saved checkpoint pair (all shared step prefixes + final).
    shared_steps = sorted(set(branch_rows[1]) & set(branch_rows[2]))
    audit_pairs = [(s, s) for s in shared_steps]
    if (f1, f2) not in audit_pairs:
        audit_pairs.append((f1, f2))
    soup_step_audit = []
    for s1, s2 in audit_pairs:
        m1, m2 = branch_rows[1][s1]["meta"], branch_rows[2][s2]["meta"]
        merged = union_stage_records([m1, m2])
        assert len(merged) == 7
        assert [s["stage"] for s in merged] == ["base_train", "sft", "sft", "rl", "sft", "sft", "rl"]
        sft_part = sum(exact_int(s["flops"]) for s in merged if s["stage"] != "rl")
        assert sft_part == SHORT_SOUP_FLOPS
        rl_part = sum(exact_int(s["flops"]) for s in merged if s["stage"] == "rl")
        exact_tot = SHORT_SOUP_FLOPS + rl_part
        assert exact_tot == exact_stage_sum(merged)
        # Float64 accumulation matching compute.train_flops_by_term
        f_pretrain = float(BASE_FLOPS)
        f_sft = sum(float(s["flops"]) for s in merged if s["stage"] == "sft")
        f_rl = sum(float(s["flops"]) for s in merged if s["stage"] == "rl")
        f_tot = f_pretrain + f_sft + f_rl
        assert exact_tot <= CAP and f_tot <= CAP, (
            f"{tag} step pair ({s1}, {s2}) exceeded strict 3e18 cap: exact={exact_tot}, float={f_tot}"
        )
        soup_step_audit.append({
            "b1_step": s1,
            "b2_step": s2,
            "b1_code_tokens": branch_rows[1][s1]["code_tokens"],
            "b2_code_tokens": branch_rows[2][s2]["code_tokens"],
            "total_code_tokens": branch_rows[1][s1]["code_tokens"] + branch_rows[2][s2]["code_tokens"],
            "rl_flops_exact": rl_part,
            "total_flops_exact": exact_tot,
            "total_flops_float": f_tot,
            "within_strict_cap": True,
        })

    out = root / "runs" / tag
    data = out / "nanochat"
    data.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer", "data"):
        link = data / name
        if link.is_symlink() or link.exists():
            assert link.resolve() == (root / "nanochat" / name).resolve()
        else:
            link.symlink_to(root / "nanochat" / name)
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        NANOCHAT_BASE_DIR=str(data),
        XDG_CACHE_HOME=str(cache_dir),
        TORCHINDUCTOR_CACHE_DIR=str(cache_dir / "inductor"),
        TRITON_CACHE_DIR=str(cache_dir / "triton"),
    )

    def build_rl_soup(soup_tag, b1_step, b2_step):
        import torch

        r1, r2 = branch_rows[1][b1_step], branch_rows[2][b2_step]
        p1, p2 = Path(r1["pt_path"]), Path(r2["pt_path"])
        m1, m2 = r1["meta"], r2["meta"]
        merged = union_stage_records([m1, m2])
        assert len(merged) == 7
        assert [s["stage"] for s in merged] == ["base_train", "sft", "sft", "rl", "sft", "sft", "rl"]
        rl_flops = sum(exact_int(s["flops"]) for s in merged if s["stage"] == "rl")
        total = exact_stage_sum(merged)
        assert total == SHORT_SOUP_FLOPS + rl_flops
        if total > CAP:
            raise RuntimeError(f"{soup_tag} exceeded strict 3e18 CAP: {total}")

        target = rl_ckpt(out, soup_tag, 0)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".pt.tmp")
        torch.save(average([p1, p2]), tmp)
        tmp.replace(target)
        policy_sha = sha(target)
        info = {
            "arm": ARM,
            "replicate": rep,
            "kind": "rl_then_soup",
            "seeds": rep_spec["seeds"],
            "status": "within strict cap",
            "train_flops": total,
            "train_flops_exact": total,
            "rl_flops": rl_flops,
            "rl_flops_exact": rl_flops,
            "short_soup_flops": SHORT_SOUP_FLOPS,
            "sha256": policy_sha,
            "ingredients": [
                {
                    "branch": 1,
                    "seed": rep_spec["seeds"][0],
                    "step": b1_step,
                    "path": str(p1),
                    "sha256": sha(p1),
                    "meta_sha256": sha(r1["meta_path"]),
                    "math_tokens": r1["math_tokens"],
                    "code_tokens": r1["code_tokens"],
                    "rl_flops": r1["rl_flops"],
                    "rollout_flops": r1["rollout_flops"],
                    "weight_numerator": 1,
                    "weight_denominator": 2,
                },
                {
                    "branch": 2,
                    "seed": rep_spec["seeds"][1],
                    "step": b2_step,
                    "path": str(p2),
                    "sha256": sha(p2),
                    "meta_sha256": sha(r2["meta_path"]),
                    "math_tokens": r2["math_tokens"],
                    "code_tokens": r2["code_tokens"],
                    "rl_flops": r2["rl_flops"],
                    "rollout_flops": r2["rollout_flops"],
                    "weight_numerator": 1,
                    "weight_denominator": 2,
                },
            ],
            "step_audit": soup_step_audit,
        }
        write(metadata(target), {
            "step": 0,
            "model_config": plan["design"]["model_config"],
            "compute_ledger": {"stages": merged, "train_flops": total},
            "weight_average": info,
        })
        return target, total, rl_flops, info

    def pick_mid(rows, final_s):
        cand = [s for s in rows if s < final_s]
        if not cand:
            return None
        return min(cand, key=lambda s: abs(rows[s]["code_tokens"] - BRANCH_CODE_TOKENS * 0.5))

    # Evaluate midpoint soup (~19.5M total) just like W53 rl-then-soup.
    m1_step, m2_step = pick_mid(branch_rows[1], f1), pick_mid(branch_rows[2], f2)
    if m1_step is not None and m2_step is not None:
        mid_tag = f"{tag}-mid"
        _, mid_total, mid_rl, _ = build_rl_soup(mid_tag, m1_step, m2_step)
        mid_stem = root / "results" / mid_tag
        eval_capture(env, f"rl:{mid_tag}:0", mid_stem)
        load_evaluation(mid_stem, f"rl:{mid_tag}:0", mid_total, mid_rl, plan["design"]["eval_config"], [])

    # Build, verify, evaluate, and publish final soup.
    final_target, final_total, final_rl, final_info = build_rl_soup(tag, f1, f2)
    stem = root / "results" / tag
    eval_capture(env, f"rl:{tag}:0", stem)
    scores, eval_report = load_evaluation(
        stem, f"rl:{tag}:0", final_total, final_rl, plan["design"]["eval_config"], []
    )
    final_info["mid_steps"] = [m1_step, m2_step]
    final_info["eval_score"] = eval_report["summary"]["final_score"]
    final_info["eval_subsets"] = {
        k: eval_report["summary"]["subsets"][k]["accuracy"] for k in SUBSETS
    }
    final_info["predictions_sha256"] = sha(stem.with_suffix(".predictions.jsonl"))
    publish_checkpoint(final_target, tag, final_info)
    write(out / "audit.json", {
        "tag": tag,
        "replicate": rep,
        "seeds": rep_spec["seeds"],
        "policy_sha256": final_info["sha256"],
        "train_flops_exact": final_total,
        "rl_flops_exact": final_rl,
        "eval_total_flops": eval_report["budget"]["total_flops"],
        "overall": float(run_means([scores])[0, 0]),
        "subsets": {k: float(eval_report["summary"]["subsets"][k]["accuracy"]) for k in SUBSETS},
        "branches": final_info["ingredients"],
        "step_audit": soup_step_audit,
        "predictions_sha256": final_info["predictions_sha256"],
    })
    done_marker.touch()
    print(
        f"Completed and published {tag}: overall={eval_report['summary']['final_score']:.4%}, "
        f"exact_flops={final_total:,}, policy_sha={final_info['sha256']}"
    )


def load_w53_arm(w53_root, w53_archive, arm, rep, config, index):
    tag = f"{arm}-r0{rep}"
    stem = w53_root / "results" / tag
    assert (stem.with_suffix(".done")).is_file(), f"Missing W53 result {tag}"
    info = read(w53_archive / tag / "ingredients.json")
    if arm == "no-rl-control":
        expected_total = info["train_flops_exact"]
        expected_rl = 0
        model_spec = f"sft:{tag}:0"
    else:
        expected_total = info["train_flops"]
        expected_rl = info["rl_flops"]
        model_spec = f"rl:{tag}:{info['final_step']}" if info["kind"] == "soup_then_rl" else f"rl:{tag}:0"
    scores, report = load_evaluation(stem, model_spec, expected_total, expected_rl, config, index)
    calls = read(stem.with_suffix(".calls.json"))
    preds = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"scores": scores, "report": report, "info": info, "calls": calls, "preds": preds}


def load_w70_rep(root, archive, rep, config, index):
    tag = f"{ARM}-r0{rep}"
    done = root / "results" / f"{tag}.done"
    if not done.is_file():
        return None
    info = read(archive / tag / "ingredients.json")
    stem = root / "results" / tag
    scores, report = load_evaluation(
        stem, f"rl:{tag}:0", info["train_flops_exact"], info["rl_flops_exact"], config, index
    )
    calls = read(stem.with_suffix(".calls.json"))
    preds = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    mid = None
    mid_stem = root / "results" / f"{tag}-mid"
    if mid_stem.with_suffix(".json").is_file():
        mid_report = read(mid_stem.with_suffix(".json"))
        mid_scores, _ = load_evaluation(
            mid_stem,
            mid_report["model"],
            mid_report["budget"]["total_flops"],
            mid_report["budget"]["rl_flops"],
            config,
            index,
        )
        mid = {"scores": mid_scores, "report": mid_report}
    return {"scores": scores, "report": report, "info": info, "calls": calls, "preds": preds, "mid": mid}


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


def paired_contrast(left_runs, right_runs):
    left_m = run_means(left_runs)
    right_m = run_means(right_runs)
    delta = left_m - right_m
    by_item = [np.mean(a, axis=0) - np.mean(b, axis=0) for a, b in zip(zip(*left_runs), zip(*right_runs), strict=True)]
    ci = item_intervals([x[None, :] for x in by_item])
    n = len(left_runs)
    return {
        "n": n,
        "left_mean": left_m.mean(axis=0),
        "right_mean": right_m.mean(axis=0),
        "left_sd": np.array([100 * stdev(left_m[:, i]) if n >= 2 else float("nan") for i in range(5)]),
        "right_sd": np.array([100 * stdev(right_m[:, i]) if n >= 2 else float("nan") for i in range(5)]),
        "delta_mean": delta.mean(axis=0) * 100,
        "delta_sd": np.array([100 * stdev(delta[:, i]) if n >= 2 else float("nan") for i in range(5)]),
        "per_rep_delta": delta * 100,
        "ci": ci * 100,
    }


def fmt_sd(val):
    return "—" if np.isnan(val) else f"{val:.2f}"


def collect(root, plan):
    w53_root = Path(os.environ["W70_W53"])
    w53_archive = Path(os.environ["W70_W53_ARCHIVE"])
    w70_archive = Path(os.environ["W70_ARCHIVE"])
    config = plan["design"]["eval_config"]
    index = []

    w53_arms = ("no-rl-control", "soup-then-rl-code", "soup-then-rl-mix", "rl-then-soup")
    w53 = {}
    for arm in w53_arms:
        for rep in REPLICATES:
            w53[(arm, rep)] = load_w53_arm(w53_root, w53_archive, arm, rep, config, index)

    w70 = {}
    for rep in REPLICATES:
        res = load_w70_rep(root, w70_archive, rep, config, index)
        if res is not None:
            w70[rep] = res

    done_reps = sorted(w70)
    print("# W70: RL placement with task mix held fixed (`rl-code-then-soup`)\n")
    if done_reps:
        reps_fmt = ", ".join(f"`r0{r}`" for r in done_reps)
        print(
            f"**Status:** {len(done_reps)}/3 replicates completed ({reps_fmt}). "
            f"Sample size is `n = {len(done_reps)}` (target `n = 3`, paired with W53 `r01`–`r03`).\n"
        )
    else:
        print("**Status:** 0/3 replicates completed (target `n = 3`, paired with W53 `r01`–`r03`).\n")

    print("## Design and strict compute ledger\n")
    print(
        f"- **Intervention:** Stock `scripts.chat_rl` with **0 math + 19,500,000 code tokens** per branch "
        f"(`39,000,000` RL tokens total across the two branches, `--save-every {SAVE_EVERY}`) starting from the "
        f"frozen, read-only W53 SFT branch tails (`r01`–`r03`, seeds `53101/53102`, `53201/53202`, `53301/53302`), "
        f"followed by exact FP64 50/50 uniform weight averaging and W53 `w5-capture.py` / `scripts.evaluate` on `data/val` (638 items)."
    )
    print(
        f"- **Pre-RL shortened soup ledger:** `{SHORT_SOUP_FLOPS:,}` FLOPs (`97.937%` of `3e18`; "
        f"W2 base `{BASE_FLOPS:,}` + two `457+25` SFT branches `{2 * BRANCH_SFT_FLOPS:,}`)."
    )
    print(
        f"- **Planned total (`scripts.plan_budget`, 39M code tokens):** `{plan['planned_total_flops']:,}` FLOPs "
        f"(`{100 * plan['planned_total_flops'] / CAP:.3f}%` of `3e18`). Every saved RL step is audited with exact "
        f"integer arithmetic against strict `<= 3,000,000,000,000,000,000` FLOPs (no tolerance).\n"
    )

    print("## Per-replicate results (`rl-code-then-soup`)\n")
    print("| Rep | Seeds | Stage | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | b1 Code RL tok | b2 Code RL tok | Measured ledger (FLOPs) | FLOPs/RL tok | Policy SHA-256 |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for rep in REPLICATES:
        seeds_str = f"{SEED_BLOCKS[rep][0]}/{SEED_BLOCKS[rep][1]}"
        if rep not in w70:
            print(f"| r0{rep} | {seeds_str} | final | Pending | — | — | — | — | — | — | — | — | — |")
            continue
        res = w70[rep]
        info = res["info"]
        means = run_means([res["scores"]])[0]
        b1_tok = int(info["ingredients"][0]["code_tokens"])
        b2_tok = int(info["ingredients"][1]["code_tokens"])
        tot = int(info["train_flops_exact"])
        rl_f = int(info["rl_flops_exact"])
        rate_str = f"{rl_f / (b1_tok + b2_tok):,.0f}"
        print(
            f"| r0{rep} | {seeds_str} | final | "
            + " | ".join(f"{x:.2%}" for x in means)
            + f" | {b1_tok:,} | {b2_tok:,} | {tot:,} | {rate_str} | `{info['sha256']}` |"
        )
        if res["mid"] is not None:
            m_means = run_means([res["mid"]["scores"]])[0]
            m_tot = exact_int(res["mid"]["report"]["budget"]["total_flops"])
            print(
                f"| r0{rep} | {seeds_str} | mid (~19.5M) | "
                + " | ".join(f"{x:.2%}" for x in m_means)
                + f" | — | — | {m_tot:,} | — | — |"
            )

    print("\n## Paired per-replicate table (`r01`–`r03`, overall accuracy)\n")
    print("| Rep | Seeds | `no-rl-control` (W53) | `soup-then-rl-code` (W53) | `rl-code-then-soup` (W70) | Δ Placement (code) | `rl-then-soup` (W53) | Δ Task-mix (before) | `soup-then-rl-mix` (W53) | Δ Placement (mix) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rep in REPLICATES:
        seeds_str = f"{SEED_BLOCKS[rep][0]}/{SEED_BLOCKS[rep][1]}"
        c_ctrl = run_means([w53[("no-rl-control", rep)]["scores"]])[0, 0]
        c_code = run_means([w53[("soup-then-rl-code", rep)]["scores"]])[0, 0]
        c_mix = run_means([w53[("soup-then-rl-mix", rep)]["scores"]])[0, 0]
        c_rts = run_means([w53[("rl-then-soup", rep)]["scores"]])[0, 0]
        d_pmix = 100 * (c_rts - c_mix)
        if rep in w70:
            c_w70 = run_means([w70[rep]["scores"]])[0, 0]
            w70_s = f"{c_w70:.2%}"
            d_pcode = f"{100 * (c_w70 - c_code):+.2f} pp"
            d_tmix = f"{100 * (c_w70 - c_rts):+.2f} pp"
        else:
            w70_s, d_pcode, d_tmix = "Pending", "—", "—"
        print(
            f"| r0{rep} | {seeds_str} | {c_ctrl:.2%} | {c_code:.2%} | {w70_s} | {d_pcode} | "
            f"{c_rts:.2%} | {d_tmix} | {c_mix:.2%} | {d_pmix:+.2f} pp |"
        )

    print("\n## Paired arm comparisons (`n = 3` replicates, `r01`–`r03`)\n")
    print(
        "Paired item-level 95% CIs use 20,000 stratified bootstrap resamples (`np.random.default_rng(433)`) "
        "with equal 1/4 subset weight across the 638 validation items, matching the W53 report exactly. "
        "`Arm SD` and `Δ SD` are sample SDs (`ddof=1`) across the paired replicates. "
        "Note plainly that `n = 3` replicates gives limited replicate-level power; item-level CIs quantify "
        "validation-set sampling uncertainty for these 3 seed pairs, not generalization to new seeds.\n"
    )

    contrasts = []
    if done_reps:
        contrasts.append((
            "Placement effect, code mix fixed (`rl-code-then-soup` − `soup-then-rl-code`)",
            [w70[r]["scores"] for r in done_reps],
            [w53[("soup-then-rl-code", r)]["scores"] for r in done_reps],
            "rl-code-then-soup",
            "soup-then-rl-code",
            done_reps,
        ))
        contrasts.append((
            "Task-mix effect, before averaging (`rl-code-then-soup` − `rl-then-soup`)",
            [w70[r]["scores"] for r in done_reps],
            [w53[("rl-then-soup", r)]["scores"] for r in done_reps],
            "rl-code-then-soup",
            "rl-then-soup",
            done_reps,
        ))
        contrasts.append((
            "Gain over matched shortened SFT soup (`rl-code-then-soup` − `no-rl-control`)",
            [w70[r]["scores"] for r in done_reps],
            [w53[("no-rl-control", r)]["scores"] for r in done_reps],
            "rl-code-then-soup",
            "no-rl-control",
            done_reps,
        ))
    contrasts.append((
        "Placement effect, mixed task mix fixed (`rl-then-soup` − `soup-then-rl-mix`, existing W53)",
        [w53[("rl-then-soup", r)]["scores"] for r in REPLICATES],
        [w53[("soup-then-rl-mix", r)]["scores"] for r in REPLICATES],
        "rl-then-soup",
        "soup-then-rl-mix",
        list(REPLICATES),
    ))
    contrasts.append((
        "Placement effect, mixed task mix fixed (`soup-then-rl-mix` − `rl-then-soup`, existing W53)",
        [w53[("soup-then-rl-mix", r)]["scores"] for r in REPLICATES],
        [w53[("rl-then-soup", r)]["scores"] for r in REPLICATES],
        "soup-then-rl-mix",
        "rl-then-soup",
        list(REPLICATES),
    ))

    for title, left, right, l_name, r_name, reps_used in contrasts:
        c = paired_contrast(left, right)
        reps_str = ",".join(f"r0{r}" for r in reps_used)
        print(f"### {title} (`{reps_str}`, `n = {c['n']}`)\n")
        print(f"| Metric | `{l_name}` mean (SD pp) | `{r_name}` mean (SD pp) | Mean Δ (pp) | Δ SD (pp) | Paired item 95% CI (pp) |")
        print("|---|---:|---:|---:|---:|---|")
        for i, label in enumerate(LABELS):
            print(
                f"| {label} | {c['left_mean'][i]:.2%} ({fmt_sd(c['left_sd'][i])}) | "
                f"{c['right_mean'][i]:.2%} ({fmt_sd(c['right_sd'][i])}) | "
                f"{c['delta_mean'][i]:+.2f} | {fmt_sd(c['delta_sd'][i])} | "
                f"[{c['ci'][i, 0]:+.2f}, {c['ci'][i, 1]:+.2f}] |"
            )
        rep_deltas = ", ".join(f"r0{r}: {c['per_rep_delta'][k, 0]:+.2f} pp" for k, r in enumerate(reps_used))
        print(f"\nPer-replicate overall Δ: {rep_deltas}.\n")

    # Arithmetic calculator diagnostics across all paired arms (r01-r03).
    neg_ids = arithmetic_neg_sub_ids()
    print("## Arithmetic calculator call behaviour (`r01`–`r03`; 200 items/rep, 24 neg-sub items/rep)\n")
    print("| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    diag_arms = [
        ("no-rl-control (W53)", [w53[("no-rl-control", r)] for r in REPLICATES]),
        ("soup-then-rl-code (W53)", [w53[("soup-then-rl-code", r)] for r in REPLICATES]),
        ("soup-then-rl-mix (W53)", [w53[("soup-then-rl-mix", r)] for r in REPLICATES]),
        ("rl-then-soup (W53)", [w53[("rl-then-soup", r)] for r in REPLICATES]),
    ]
    if done_reps:
        diag_arms.append(("rl-code-then-soup (W70)", [w70[r] for r in done_reps]))
    for arm_label, items in diag_arms:
        c = Counter()
        for res in items:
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
        print(
            f"| {arm_label} | {len(items)} | {100 * c['correct'] / n:.2f}% | "
            f"{c['called']}/{n} ({100 * c['called'] / n:.1f}%) | {c['total_calls']} | {c['returned']} | "
            f"{acc_c} | {acc_u} | {c['neg_called']}/{c['neg_n']} | {100 * c['neg_correct'] / c['neg_n']:.1f}% |"
        )

    # Full per-step strict ledger audit across all saved W70 RL checkpoints.
    print("\n## Strict `<= 3e18` ledger audit across all saved W70 RL checkpoints\n")
    print("| Rep | Branch | Step | Code tokens | Branch `C_RL` (FLOPs) | Branch total (FLOPs) | `<= 3e18` |")
    print("|---:|---|---:|---:|---:|---:|---|")
    for rep in REPLICATES:
        for b_idx in (1, 2):
            b_tag = f"{ARM}-r0{rep}-b{b_idx}"
            b_done = root / "runs" / b_tag / "done.json"
            if not b_done.is_file():
                continue
            rec = read(b_done)
            for step_k in sorted(rec["steps"], key=int):
                row = rec["steps"][step_k]
                ok = "OK" if row["branch_total_flops"] <= CAP else "OVER"
                print(
                    f"| r0{rep} | b{b_idx} | {row['step']} | {row['code_tokens']:,} | "
                    f"{row['rl_flops']:,} | {row['branch_total_flops']:,} | {ok} |"
                )

    if done_reps:
        print("\n### Merged soup strict ledger audit (both branches' RL FLOPs counted)\n")
        print("| Rep | Steps `(b1, b2)` | Total code tokens | Combined `C_RL` (FLOPs) | Exact total FLOPs | % of `3e18` | `<= 3e18` |")
        print("|---:|---|---:|---:|---:|---:|---|")
        for rep in done_reps:
            for row in w70[rep]["info"]["step_audit"]:
                tot = row["total_flops_exact"]
                ok = "OK" if tot <= CAP else "OVER"
                print(
                    f"| r0{rep} | ({row['b1_step']}, {row['b2_step']}) | {row['total_code_tokens']:,} | "
                    f"{row['rl_flops_exact']:,} | {tot:,} | {100 * tot / CAP:.3f}% | {ok} |"
                )


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root_path = Path(root_arg)
    if action == "prepare":
        prepare(root_path)
    else:
        plan_data = read(root_path / "plan.json")
        if action == "branch":
            run_branch(root_path, plan_data, int(args[0]))
        elif action == "soup":
            run_soup(root_path, plan_data, int(args[0]))
        elif action == "collect":
            collect(root_path, plan_data)
        else:
            raise ValueError(f"Unknown action: {action}")
