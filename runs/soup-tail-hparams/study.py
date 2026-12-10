"""Run, verify, gate, publish, and collect W57 soup tail-hyperparameter studies."""

import json
import os
from pathlib import Path
from statistics import stdev
import subprocess
import sys

import numpy as np

from combo_reference import SUBSETS, evaluation
from scripts.evaluate import OFFICIAL_CONFIG
from w38_reference import BASE_MIX, CAP, POSITIONS, verify_base, verify_checkpoint
from w41_soup import average, ckpt, fingerprint, metadata, read, sha, stages, union_stage_records, write
from w44_reference import paired, runtime
from w50_reference import BASE_SHA, exact


W38 = Path(os.environ["W57_W38"])
W50 = Path(os.environ["W57_W50"])
ARCHIVE = Path(os.environ["W57_ARCHIVE"])

EARLY = (1, 2, 42)
LATE = (3, 4, 5)
SEEDS = EARLY + LATE
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
BASE_FLOPS = 2_830_116_177_932_451_840
PARENT_FLOPS = 158_622_724_348_968_960
PARENT_TOTAL_FLOPS = BASE_FLOPS + PARENT_FLOPS
RATE = 112_021_697_986_560  # 98,304 * 1,139,543,640 FLOPs per SFT update
CONTROL_FLOPS = PARENT_TOTAL_FLOPS + 75 * RATE  # 2,997,140,529,630,412,800

ARMS = (
    {
        "arm": "lr-high",
        "tails": 3,
        "tail_steps": 25,
        "horizon": 150,
        "init_lr_frac": 0.8,
        "description": "three 25-update tails at init LR frac 0.8 (horizon 150)",
    },
    {
        "arm": "lr-low",
        "tails": 3,
        "tail_steps": 25,
        "horizon": 150,
        "init_lr_frac": 0.2,
        "description": "three 25-update tails at init LR frac 0.2 (horizon 150)",
    },
    {
        "arm": "short5",
        "tails": 5,
        "tail_steps": 15,
        "horizon": 90,
        "init_lr_frac": 0.4,
        "description": "five 15-update tails on horizon 90 at init LR frac 0.4",
    },
    {
        "arm": "long2",
        "tails": 2,
        "tail_steps": 50,
        "horizon": 150,
        "init_lr_frac": 0.4,
        "description": "two 50-update tails on horizon 150 at init LR frac 0.4",
    },
    {
        "arm": "warmdown",
        "tails": 3,
        "tail_steps": 25,
        "horizon": 25,
        "init_lr_frac": 0.4,
        "description": "three 25-update tails on horizon 25 (full warmdown inside tail)",
    },
)
ARM_BY_NAME = {spec["arm"]: spec for spec in ARMS}
LABELS = ("Overall", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")
SUBSET_KEYS = ("math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy")


def parent_dir(seed):
    if seed in EARLY:
        return W38 / "runs" / f"s123-stack512-short-s{seed}"
    return W50 / "runs" / f"control-s123-s{seed}"


def w50_soup_dir(seed):
    return W50 / "runs" / f"soups-s123-s{seed}"


def slot_dir(root, slot):
    return root / "runs" / f"slot-{slot}"


def score(plan, stem, model, flops):
    report, groups = evaluation(
        stem.with_suffix(".json"),
        stem.with_suffix(".predictions.jsonl"),
        plan["eval_config"],
        flops,
    )
    assert (report["suite"], report["model"]) == ("data/val", model), (stem, report["model"], model)
    assert report["budget"]["rl_flops"] == report["budget"]["data_flops"] == 0
    assert {key: sorted(rows) for key, rows in groups.items()} == plan["item_ids"]
    return report, groups


def subset_vector(report):
    subsets = report["summary"]["subsets"]
    return np.array([
        report["summary"]["final_score"],
        *(subsets[key]["accuracy"] for key in SUBSET_KEYS),
    ])


def verify_parent(plan, seed):
    directory = parent_dir(seed)
    assert (directory / "done").is_file(), directory
    assert runtime(directory, "parent") == plan["runtime"], (directory, seed)
    assert f"SFT seed: {seed};" in (directory / "parent.log").read_text(encoding="utf-8")
    spec = {**plan["parent_spec"], "ledger": {"0": PARENT_TOTAL_FLOPS}}
    meta = verify_checkpoint(
        directory, "parent", 1416, plan["base_ledger"], "base:s123:4737", False, plan, spec,
    )
    exact(meta, PARENT_TOTAL_FLOPS)
    return directory, meta


def preflight(root):
    import torch
    from nanochat.gpt import GPT, GPTConfig

    w50_plan = read(W50 / "preflight.json")
    assert w50_plan["eval_config"] == OFFICIAL_CONFIG
    assert {key: len(ids) for key, ids in w50_plan["item_ids"].items()} == SUBSETS
    assert sum(SUBSETS.values()) == 638

    with torch.device("meta"):
        model = GPT(GPTConfig(**w50_plan["model"]))
    flops_per_pos = int(model.estimate_flops())
    assert flops_per_pos == w50_plan["flops_per_position"]
    assert flops_per_pos * POSITIONS == RATE

    plan = {
        "model": w50_plan["model"],
        "pretrain": w50_plan["pretrain"],
        "sft": w50_plan["sft"],
        "tail_data": w50_plan["tail_data"],
        "eval_config": w50_plan["eval_config"],
        "item_ids": w50_plan["item_ids"],
        "runtime": w50_plan["runtime"],
        "flops_per_position": flops_per_pos,
        "parent_spec": w50_plan["arms"]["s123/control"],
    }
    assert plan["runtime"]["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert plan["parent_spec"]["mix"] == BASE_MIX
    assert (
        plan["parent_spec"]["sequence"],
        plan["parent_spec"]["micro"],
        plan["parent_spec"]["batch"],
        plan["parent_spec"]["parent"],
        plan["parent_spec"]["horizon"],
    ) == (512, 12, 192, 1416, 1416)

    plan["base_ledger"] = verify_base(root, plan, "s123")
    base_pt = root / "nanochat/base_checkpoints/s123/model_004737.pt"
    plan["base_input"] = fingerprint(base_pt, {})
    assert plan["base_input"]["sha256"] == BASE_SHA
    assert exact({"compute_ledger": plan["base_ledger"]}, BASE_FLOPS) == BASE_FLOPS

    parents = {}
    for seed in SEEDS:
        directory, _ = verify_parent(plan, seed)
        parent_pt = ckpt(directory, "parent", 1416)
        receipt = directory / "parent/rank-0.json"
        parents[str(seed)] = {
            **fingerprint(parent_pt, {}),
            "directory": str(directory),
            "receipt": str(receipt),
            "receipt_sha256": sha(receipt),
        }
    plan["parents"] = parents

    # Verify early W50 tails3 control scores (matched 48.01% baseline on s1, s2, s42).
    ctrl_runs = []
    for seed in EARLY:
        sdir = w50_soup_dir(seed)
        assert (sdir / "done").is_file(), sdir
        soup_meta = read(metadata(ckpt(sdir, "tails3", 0)))
        exact(soup_meta, CONTROL_FLOPS)
        ctrl_runs.append(score(plan, sdir / "tails3", "sft:tails3:0", CONTROL_FLOPS))
    ctrl_mean = np.mean([r["summary"]["final_score"] for r, _ in ctrl_runs])
    assert abs(ctrl_mean - 0.4801327838827839) < 1e-12, ctrl_mean

    arms = {}
    for spec in ARMS:
        total_tail_updates = spec["tails"] * spec["tail_steps"]
        assert total_tail_updates <= 100
        soup_flops = PARENT_TOTAL_FLOPS + total_tail_updates * RATE
        single_flops = PARENT_TOTAL_FLOPS + spec["tail_steps"] * RATE
        assert soup_flops <= CAP and single_flops <= CAP
        assert 0 < spec["tail_steps"] <= spec["horizon"]
        arms[spec["arm"]] = {
            **spec,
            "total_tail_updates": total_tail_updates,
            "soup_flops": soup_flops,
            "single_flops": single_flops,
        }
    plan["arms"] = arms

    slots = []
    for phase, seed_list in (("screen", EARLY), ("extend", LATE)):
        for spec in ARMS:
            for seed in seed_list:
                slot = len(slots)
                slots.append({
                    "slot": slot,
                    "phase": phase,
                    "arm": spec["arm"],
                    "seed": seed,
                    "tag": f"{spec['arm']}-s{seed}",
                })
    plan["slots"] = slots
    return plan


def verify_tail_checkpoint(out, tag, arm_spec, order_seed, parent_meta, plan):
    steps = arm_spec["tail_steps"]
    path = ckpt(out, tag, steps)
    meta = read(metadata(path))
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    assert meta["model_config"] == plan["model"]
    assert ledger["stages"][:-1] == parent_meta["compute_ledger"]["stages"]
    assert stage["step"] == meta["step"] == steps
    assert (stage["stage"], stage["model_tag"], stage["parent"], stage["mixture"]) == (
        "sft", tag, "sft:parent:1416", TAIL_MIX,
    )
    assert stage["data"]["sft"] == plan["tail_data"]
    assert stage["tokens"] == steps * POSITIONS
    assert stage["flops"] == float(steps * RATE)
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (192, 32, 512)
    args = meta["user_config"]
    assert (
        args["num_iterations"],
        args["load_optimizer"],
        args["stop_after"],
        args["warmup_ratio"],
        args["warmdown_ratio"],
        args["final_lr_frac"],
    ) == (arm_spec["horizon"], 0, steps, 0.0, 0.5, 0.0)
    assert args["init_lr_frac"] == arm_spec["init_lr_frac"]
    assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    exact(meta, arm_spec["single_flops"])
    assert runtime(out, tag) == plan["runtime"]
    assert f"SFT seed: {order_seed};" in (out / f"{tag}.log").read_text(encoding="utf-8")
    return path, meta


def publish(target, tag, provenance):
    destination = ARCHIVE / tag
    destination.mkdir(parents=True, exist_ok=True)
    record = read(metadata(target))["weight_average"]
    record = {**record, **provenance}
    receipt = destination / "ingredients.json"
    links = [target, metadata(target)]
    hashes = []
    for source in links:
        dest_link = destination / source.name
        pending_link = dest_link.with_suffix(dest_link.suffix + ".tmp")
        pending_link.unlink(missing_ok=True)
        pending_link.hardlink_to(source)
        pending_link.replace(dest_link)
        assert not dest_link.is_symlink() and dest_link.samefile(source)
        hashes.append((dest_link.name, sha(dest_link)))
    write(receipt, record)
    hashes.append((receipt.name, sha(receipt)))
    lines = "".join(f"{digest}  {name}\n" for name, digest in hashes)
    pending = destination / "SHA256SUMS.tmp"
    pending.write_text(lines, encoding="utf-8")
    pending.replace(destination / "SHA256SUMS")


def run_slot(root, plan, slot_idx):
    import torch

    slot_info = plan["slots"][slot_idx]
    arm_name = slot_info["arm"]
    seed = slot_info["seed"]
    soup_tag = slot_info["tag"]
    arm_spec = plan["arms"][arm_name]
    done_marker = root / "results" / f"{soup_tag}.done"
    if done_marker.exists():
        print(f"Slot {slot_idx} ({soup_tag}) already done.")
        return

    parent_info = plan["parents"][str(seed)]
    parent_pt = Path(parent_info["path"])
    assert sha(parent_pt) == parent_info["sha256"]
    assert sha(metadata(parent_pt)) == parent_info["meta_sha256"]
    assert sha(Path(parent_info["receipt"])) == parent_info["receipt_sha256"]
    parent_dir_path, parent_meta = verify_parent(plan, seed)

    out = slot_dir(root, slot_idx)
    nano = out / "nanochat"
    (nano / "chatsft_checkpoints").mkdir(parents=True, exist_ok=True)
    for item in ("tokenizer", "data", "base_checkpoints"):
        link = nano / item
        if not link.is_symlink():
            link.symlink_to(root / "nanochat" / item)
    parent_link = nano / "chatsft_checkpoints" / "parent"
    if not parent_link.is_symlink():
        parent_link.symlink_to(parent_dir_path / "nanochat/chatsft_checkpoints/parent")

    env = dict(
        os.environ,
        NANOCHAT_BASE_DIR=str(nano),
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    torchrun_bin = str(Path(sys.executable).with_name("torchrun"))
    shared = root / "shared"

    ingredients = []
    metas = []
    order_seeds = []
    for offset in range(arm_spec["tails"]):
        tag = f"tail{offset}"
        order_seed = seed + 1000 * offset
        receipt_dir = out / tag
        receipt_dir.mkdir(exist_ok=True)
        path = ckpt(out, tag, arm_spec["tail_steps"])
        if not path.exists() or not metadata(path).exists():
            cmd = [
                torchrun_bin, "--standalone", "--nproc_per_node=1", "--",
                str(shared / "adapter.py"), "deterministic",
                str(shared / "trainer.py"), "--",
                str(shared / "order-trainer.py"),
                "--seed", str(order_seed),
                "--load-optimizer", "0",
                "--val-every", "-1",
                "--run", "dummy",
                "--source", "sft",
                "--model-tag", "parent",
                "--model-step", "1416",
                "--output-tag", tag,
                "--max-seq-len", "192",
                "--device-batch-size", "32",
                "--batch-size", "512",
                "--mixture", TAIL_MIX,
                "--num-iterations", str(arm_spec["horizon"]),
                "--stop-after", str(arm_spec["tail_steps"]),
                "--save-every", str(arm_spec["tail_steps"]),
                "--init-lr-frac", str(arm_spec["init_lr_frac"]),
                "--embedding-lr", "0.3",
                "--unembedding-lr", "0.008",
                "--matrix-lr", "0.02",
            ]
            print(f"[{soup_tag}] Training {tag} (order_seed={order_seed})...", flush=True)
            with (out / f"{tag}.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    cmd,
                    check=True,
                    env={**env, "W27_RECEIPT_DIR": str(receipt_dir)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        t_path, t_meta = verify_tail_checkpoint(out, tag, arm_spec, order_seed, parent_meta, plan)
        ingredients.append(t_path)
        metas.append(t_meta)
        order_seeds.append(order_seed)

    # Evaluate first individual tail as a diagnostic reference (e.g., long2 single-50 vs 2x50 soup).
    single_stem = root / "results" / f"{soup_tag}-single"
    if not single_stem.with_suffix(".json").exists():
        subprocess.run(
            [
                sys.executable, str(shared / "w5-capture.py"),
                "--model", f"sft:tail0:{arm_spec['tail_steps']}",
                "--output", f"{single_stem}.json",
                "--save-outputs", f"{single_stem}.predictions.jsonl",
                "--diagnostics", f"{single_stem}.calls.json",
            ],
            check=True,
            env=env,
        )
    score(plan, single_stem, f"sft:tail0:{arm_spec['tail_steps']}", arm_spec["single_flops"])

    # Uniform float64 soup across all k tails.
    ledger = union_stage_records(metas, False)
    assert len(ledger) == 2 + arm_spec["tails"]
    soup_flops = arm_spec["soup_flops"]
    target = ckpt(out, soup_tag, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "step": 0,
        "model_config": plan["model"],
        "compute_ledger": {"stages": ledger, "train_flops": soup_flops},
    }
    exact(meta, soup_flops)
    tmp_pt = target.with_suffix(".pt.tmp")
    torch.save(average(ingredients), tmp_pt)
    tmp_pt.replace(target)
    meta["weight_average"] = {
        "recipe": arm_name,
        "status": "within strict cap",
        "sha256": sha(target),
        "train_flops_exact": soup_flops,
        "ancestry": [plan["base_input"], parent_info],
        "ingredients": [
            {
                **fingerprint(path, {}),
                "order_seed": oseed,
                "strict_receipt": str(out / f"tail{idx}/rank-0.json"),
                "strict_receipt_sha256": sha(out / f"tail{idx}/rank-0.json"),
                "weight_numerator": 1,
                "weight_denominator": arm_spec["tails"],
            }
            for idx, (path, oseed) in enumerate(zip(ingredients, order_seeds, strict=True))
        ],
    }
    write(metadata(target), meta)

    soup_stem = root / "results" / soup_tag
    if not soup_stem.with_suffix(".json").exists():
        subprocess.run(
            [
                sys.executable, str(shared / "w5-capture.py"),
                "--model", f"sft:{soup_tag}:0",
                "--output", f"{soup_stem}.json",
                "--save-outputs", f"{soup_stem}.predictions.jsonl",
                "--diagnostics", f"{soup_stem}.calls.json",
            ],
            check=True,
            env=env,
        )
    report, _ = score(plan, soup_stem, f"sft:{soup_tag}:0", soup_flops)
    publish(
        target,
        soup_tag,
        {
            "arm": arm_name,
            "seed": seed,
            "slot": slot_idx,
            "arm_spec": arm_spec,
            "eval_summary": report["summary"],
        },
    )
    done_marker.write_text(f"{report['summary']['final_score']:.6f}\n", encoding="utf-8")
    print(f"[{soup_tag}] Done: overall={report['summary']['final_score']:.2%}, "
          f"python_math={report['summary']['subsets']['code/python_math']['accuracy']:.2%}", flush=True)


def run_gate(root, plan):
    ctrl_runs = [score(plan, w50_soup_dir(seed) / "tails3", "sft:tails3:0", CONTROL_FLOPS) for seed in EARLY]
    ctrl_vec = np.mean([subset_vector(r) for r, _ in ctrl_runs], axis=0)
    ctrl_subsets = dict(zip(SUBSET_KEYS, ctrl_vec[1:], strict=True))
    weak_subsets = [key for key, val in ctrl_subsets.items() if val < 0.55]

    decisions = {}
    eligible_slots = []
    for spec in ARMS:
        arm = spec["arm"]
        arm_plan = plan["arms"][arm]
        runs = []
        for seed in EARLY:
            tag = f"{arm}-s{seed}"
            assert (root / "results" / f"{tag}.done").is_file(), f"Missing screen result {tag}"
            runs.append(score(plan, root / "results" / tag, f"sft:{tag}:0", arm_plan["soup_flops"]))
        arm_vec = np.mean([subset_vector(r) for r, _ in runs], axis=0)
        arm_subsets = dict(zip(SUBSET_KEYS, arm_vec[1:], strict=True))
        overall_delta_pp = float(100.0 * (arm_vec[0] - ctrl_vec[0]))
        subset_deltas_pp = {key: float(100.0 * (arm_subsets[key] - ctrl_subsets[key])) for key in SUBSET_KEYS}
        weak_gains_pp = {key: subset_deltas_pp[key] for key in weak_subsets}
        pass_overall = overall_delta_pp >= 0.5 - 1e-12
        pass_weak = (overall_delta_pp >= -1e-12) and any(g >= 3.0 - 1e-12 for g in weak_gains_pp.values())
        passed = bool(pass_overall or pass_weak)
        extend_slots = [s["slot"] for s in plan["slots"] if s["phase"] == "extend" and s["arm"] == arm]
        if passed:
            eligible_slots.extend(extend_slots)
        pm_flags = [
            f"s{seed}"
            for seed, (rep, _) in zip(EARLY, runs, strict=True)
            if rep["summary"]["subsets"]["code/python_math"]["accuracy"] < 0.55
        ]
        decisions[arm] = {
            "passed": passed,
            "pass_overall": pass_overall,
            "pass_weak": pass_weak,
            "mean_overall": float(arm_vec[0]),
            "control_overall": float(ctrl_vec[0]),
            "overall_delta_pp": overall_delta_pp,
            "subset_means": {key: float(val) for key, val in arm_subsets.items()},
            "subset_deltas_pp": subset_deltas_pp,
            "weak_subsets": weak_subsets,
            "python_math_lt55": pm_flags,
            "extend_slots": extend_slots,
        }
    write(root / "gate.json", decisions)
    print(",".join(map(str, sorted(eligible_slots))))


def fmt_ci(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def fmt_abs_ci(bounds):
    return f"[{bounds[0]:.2f}%, {bounds[1]:.2f}%]"


def seed_t_ci(vals_pct):
    n = len(vals_pct)
    mean = float(np.mean(vals_pct))
    crit = {3: 4.3026527297, 6: 2.5705818356}[n]
    rad = crit * float(np.std(vals_pct, ddof=1)) / np.sqrt(n)
    return mean, (mean - rad, mean + rad)


def render_panel(title, seeds, arm_runs, ctrl_runs, single_runs, arm_specs, flagged_soups):
    print(f"## {title}\n")
    ctrl_available = len(ctrl_runs) == len(seeds)
    if ctrl_available:
        ctrl_vecs = np.array([subset_vector(r) * 100.0 for r, _ in ctrl_runs])
        ctrl_mean_pct, ctrl_ci = seed_t_ci(ctrl_vecs[:, 0])
        ctrl_sub = ctrl_vecs[:, 1:].mean(axis=0)
        ctrl_sd = float(ctrl_vecs[:, 0].std(ddof=1))
        print(
            f"Matched W50 `tails3` control (seeds {', '.join(map(str, seeds))}): "
            f"**{ctrl_mean_pct:.2f}%** (seed 95% CI {fmt_abs_ci(ctrl_ci)}, SD {ctrl_sd:.2f} pp; "
            f"Arithmetic {ctrl_sub[0]:.2f}%, GSM8K Easy {ctrl_sub[1]:.2f}%, "
            f"Python Math {ctrl_sub[2]:.2f}%, MBPP Easy {ctrl_sub[3]:.2f}%).\n"
        )
    else:
        print(f"Matched W50 `tails3` control for seeds {', '.join(map(str, seeds))}: pending W50 late soup array.\n")

    print("| Arm | Tail recipe | Overall | Seed 95% CI | SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Per-seed overall (%) | Δ vs tails3 (pp) | Paired item 95% CI | Paired seed 95% CI | Single-tail mean | Soup − single (pp) | PM < 55% |")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|")
    if ctrl_available:
        per_seed = ", ".join(f"{v:.2f}" for v in ctrl_vecs[:, 0])
        subs = " | ".join(f"{v:.2f}%" for v in ctrl_sub)
        print(f"| control (`tails3`) | 3 × 25 @ h150, lr0.4 | {ctrl_mean_pct:.2f}% | {fmt_abs_ci(ctrl_ci)} | {ctrl_sd:.2f} | {subs} | {per_seed} | — | — | — | — | — | 0/{len(seeds)} |")

    for spec in arm_specs:
        arm = spec["arm"]
        runs = arm_runs.get(arm, [])
        if len(runs) != len(seeds):
            continue
        vecs = np.array([subset_vector(r) * 100.0 for r, _ in runs])
        mean_pct, ci = seed_t_ci(vecs[:, 0])
        sd = float(vecs[:, 0].std(ddof=1))
        subs = " | ".join(f"{v:.2f}%" for v in vecs[:, 1:].mean(axis=0))
        per_seed = ", ".join(f"{v:.2f}" for v in vecs[:, 0])
        if ctrl_available:
            delta, item_ci, seed_ci = paired(runs, ctrl_runs, SUBSETS)
            comp = f"{delta:+.2f} | {fmt_ci(item_ci)} | {fmt_ci(seed_ci)}"
        else:
            comp = "— | — | —"
        sruns = single_runs.get(arm, [])
        if len(sruns) == len(seeds):
            s_mean = float(np.mean([r["summary"]["final_score"] * 100.0 for r, _ in sruns]))
            s_delta, _, _ = paired(runs, sruns, SUBSETS)
            single_col = f"{s_mean:.2f}% | {s_delta:+.2f}"
        else:
            single_col = "— | —"
        pm_flag_count = sum(1 for r, _ in runs if r["summary"]["subsets"]["code/python_math"]["accuracy"] < 0.55)
        recipe_desc = f"{spec['tails']} × {spec['tail_steps']} @ h{spec['horizon']}, lr{spec['init_lr_frac']}"
        print(f"| `{arm}` | {recipe_desc} | {mean_pct:.2f}% | {fmt_abs_ci(ci)} | {sd:.2f} | {subs} | {per_seed} | {comp} | {single_col} | {pm_flag_count}/{len(seeds)} |")
    print()


def collect(root, plan):
    gate_file = root / "gate.json"
    decisions = read(gate_file) if gate_file.exists() else {}

    soup_scores = {}
    single_scores = {}
    pending = []
    flagged_soups = []

    for slot_info in plan["slots"]:
        arm, seed, phase = slot_info["arm"], slot_info["seed"], slot_info["phase"]
        tag = slot_info["tag"]
        spec = plan["arms"][arm]
        if phase == "extend" and arm in decisions and not decisions[arm]["passed"]:
            continue
        if (root / "results" / f"{tag}.done").is_file():
            rep, groups = score(plan, root / "results" / tag, f"sft:{tag}:0", spec["soup_flops"])
            soup_scores[arm, seed] = (rep, groups)
            pm = rep["summary"]["subsets"]["code/python_math"]["accuracy"]
            if pm < 0.55:
                flagged_soups.append((tag, pm, rep["summary"]["final_score"]))
            single_stem = root / "results" / f"{tag}-single"
            if single_stem.with_suffix(".json").is_file():
                single_scores[arm, seed] = score(
                    plan, single_stem, f"sft:tail0:{spec['tail_steps']}", spec["single_flops"],
                )
        else:
            pending.append(tag)

    w50_ctrl = {}
    for seed in SEEDS:
        sdir = w50_soup_dir(seed)
        if (sdir / "done").is_file():
            w50_ctrl[seed] = score(plan, sdir / "tails3", "sft:tails3:0", CONTROL_FLOPS)

    print("# W57 tail hyperparameters under the soup regime\n")
    print("Pending — " + (", ".join(pending) if pending else "none") + ".\n")

    screen_arms = {spec["arm"]: [soup_scores[spec["arm"], s] for s in EARLY if (spec["arm"], s) in soup_scores] for spec in ARMS}
    screen_singles = {spec["arm"]: [single_scores[spec["arm"], s] for s in EARLY if (spec["arm"], s) in single_scores] for spec in ARMS}
    ctrl_early = [w50_ctrl[s] for s in EARLY if s in w50_ctrl]
    render_panel("Screening panel (parents s1, s2, s42)", EARLY, screen_arms, ctrl_early, screen_singles, ARMS, flagged_soups)

    print("## Dependent gate decisions\n")
    if decisions:
        print("| Arm | Screen overall | Control | Δ overall (pp) | GSM8K Easy Δ (pp) | MBPP Easy Δ (pp) | Gate outcome | PM < 55% |")
        print("|---|---:|---:|---:|---:|---:|---|---|")
        for spec in ARMS:
            arm = spec["arm"]
            d = decisions[arm]
            outcome = "PASS (overall)" if d["pass_overall"] else ("PASS (weak subset)" if d["pass_weak"] else "SCREENED OUT")
            flags = ", ".join(d["python_math_lt55"]) or "none"
            print(
                f"| `{arm}` | {100*d['mean_overall']:.2f}% | {100*d['control_overall']:.2f}% | "
                f"{d['overall_delta_pp']:+.2f} | {d['subset_deltas_pp']['math/gsm8k_easy']:+.2f} | "
                f"{d['subset_deltas_pp']['code/mbpp_easy']:+.2f} | {outcome} | {flags} |"
            )
    else:
        print("Gate pending completion of the 15 screening tasks.")
    print()

    extended_specs = [spec for spec in ARMS if decisions.get(spec["arm"], {}).get("passed")]
    if extended_specs:
        late_arms = {spec["arm"]: [soup_scores[spec["arm"], s] for s in LATE if (spec["arm"], s) in soup_scores] for spec in extended_specs}
        late_singles = {spec["arm"]: [single_scores[spec["arm"], s] for s in LATE if (spec["arm"], s) in single_scores] for spec in extended_specs}
        ctrl_late = [w50_ctrl[s] for s in LATE if s in w50_ctrl]
        render_panel("Extension panel (parents s3, s4, s5)", LATE, late_arms, ctrl_late, late_singles, extended_specs, flagged_soups)

        all_arms = {spec["arm"]: [soup_scores[spec["arm"], s] for s in SEEDS if (spec["arm"], s) in soup_scores] for spec in extended_specs}
        all_singles = {spec["arm"]: [single_scores[spec["arm"], s] for s in SEEDS if (spec["arm"], s) in single_scores] for spec in extended_specs}
        ctrl_all = [w50_ctrl[s] for s in SEEDS if s in w50_ctrl]
        render_panel("Full six-parent panel (s1, s2, s42, s3, s4, s5)", SEEDS, all_arms, ctrl_all, all_singles, extended_specs, flagged_soups)

    print("## Per-soup official scores\n")
    print("| Soup | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Single tail0 overall | Python Math < 55% |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for slot_info in plan["slots"]:
        arm, seed, phase = slot_info["arm"], slot_info["seed"], slot_info["phase"]
        tag = slot_info["tag"]
        if phase == "extend" and arm in decisions and not decisions[arm]["passed"]:
            continue
        if (arm, seed) not in soup_scores:
            print(f"| `{tag}` | Pending | — | — | — | — | — | — |")
            continue
        rep, _ = soup_scores[arm, seed]
        v = subset_vector(rep) * 100.0
        s_str = f"{single_scores[arm, seed][0]['summary']['final_score']*100:.2f}%" if (arm, seed) in single_scores else "—"
        pm_flag = "FLAG (<55%)" if v[3] < 55.0 else "ok"
        print(f"| `{tag}` | {v[0]:.2f}% | {v[1]:.2f}% | {v[2]:.2f}% | {v[3]:.2f}% | {v[4]:.2f}% | {s_str} | {pm_flag} |")
    print()

    print("## Python Math < 55% flags\n")
    if flagged_soups:
        for tag, pm, ov in flagged_soups:
            print(f"- FLAG: `{tag}` Python Math = {100*pm:.2f}% (overall {100*ov:.2f}%)")
    else:
        print("No completed soup has Python Math < 55%.")
    print()

    print("## Exact checkpoint ledgers\n")
    print(f"- Frozen base `s123` (step 4,737): {BASE_FLOPS:,} FLOPs.")
    print(f"- Frozen parent `stack512-short` (1,416 updates): {PARENT_FLOPS:,} FLOPs (cumulative {PARENT_TOTAL_FLOPS:,} FLOPs).")
    print(f"- Rate per SFT update (192 × 512 = 98,304 positions): {RATE:,} FLOPs.")
    for spec in ARMS:
        s = plan["arms"][spec["arm"]]
        print(f"- `{spec['arm']}` ({s['total_tail_updates']} tail updates): soup = {s['soup_flops']:,} FLOPs; single tail0 = {s['single_flops']:,} FLOPs.")
    print()

    print("## Published SHA-256 receipts\n")
    receipts = sorted(ARCHIVE.glob("*/SHA256SUMS"))
    if receipts:
        for receipt in receipts:
            for line in receipt.read_text(encoding="utf-8").splitlines():
                digest, name = line.split()
                print(f"- `{digest}` `{receipt.parent / name}`")
    else:
        print("None yet.")
    print()

    jobs_file = root / "jobs.psv"
    if jobs_file.exists() and jobs_file.read_text(encoding="utf-8").strip():
        print("## Kuma accounting\n\n```text")
        print(jobs_file.read_text(encoding="utf-8").rstrip())
        print("```")


def main():
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "preflight":
        print(json.dumps(preflight(root), indent=2))
        return
    plan = read(root / "plan.json")
    if action == "run":
        run_slot(root, plan, int(args[0]))
    elif action == "gate":
        run_gate(root, plan)
    elif action == "collect":
        collect(root, plan)
    else:
        raise ValueError(f"Unknown action: {action}")


if __name__ == "__main__":
    main()
