"""Preflight, verify, publish, and collect W48 SFT combination study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from combo_reference import SUBSETS, evaluation, read, run_stats
from nanochat.tokenizer import get_tokenizer
from tasks import registry
from tasks.eval_suite import load_suite
from w38_reference import BASE_MIX, CAP, POSITIONS, TAIL_MIX, verify_base, verify_checkpoint, weights


ORIGINAL = (1, 2, 42)
NEW = (3, 4, 5)
SEEDS = ORIGINAL + NEW
STEPS = (25, 50, 75, 100)
ARMS = ("stacked", "stack512-short", "combo-nogsm", "combo-all")
COMBO_NOGSM_MIX = f"{BASE_MIX},magicoder:5"
COMBO_ALL_MIX = "gsm8k:24,mbpp:16,tinygsm:2,metamathqa:0.513,magicoder:5"
GPU = "NVIDIA L40S, 46068 MiB, 560.35.03"
RUNTIME_KEYS = (
    "mode", "rank", "local_rank", "world_size", "gpu", "gpu_bytes", "capability",
    "python", "torch", "torch_git", "cuda", "packages", "compute_dtype",
)
ENV_KEYS = (
    "CUBLAS_WORKSPACE_CONFIG", "CUDA_DEVICE_ORDER", "PYTHONHASHSEED",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
)
CONTRASTS = (
    ("combo-all", "stacked"),
    ("combo-all", "stack512-short"),
    ("combo-all", "combo-nogsm"),
    ("combo-nogsm", "stacked"),
    ("combo-nogsm", "stack512-short"),
    ("stack512-short", "stacked"),
)


def label_for(arm, seed):
    return f"{arm}-s{seed}"


def runtime(directory, stage):
    info = read(directory / stage / "rank-0.json")
    assert info["mode"] == "deterministic" and info["world_size"] == 1, directory
    return {
        **{key: info[key] for key in RUNTIME_KEYS},
        "environment": {key: info["environment"][key] for key in ENV_KEYS},
    }


def checkpoint_dir(directory):
    return directory / "nanochat/chatsft_checkpoints/tail"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def combo_all_capacity(root, plan):
    """Audit exact token and target counts for combo-all under 512-pos complete-row selection."""
    selection = read(root / "selection/512.json")
    tokenizer = get_tokenizer()
    end = tokenizer.encode_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()
    meta_indices = selection["metamathqa"]
    meta_keep = int(0.513 * len(meta_indices))
    train_meta, _ = registry.build_task("metamathqa")
    meta_tokens = meta_targets = 0
    for idx in meta_indices[:meta_keep]:
        ids, mask = tokenizer.render_conversation(train_meta[idx], max_tokens=514)
        assert len(ids) <= 513 and ids[-1] == end and ids[0] == bos and bos not in ids[1:] and any(mask)
        meta_tokens += len(ids)
        meta_targets += sum(mask)
    census = plan["source_census"]
    magicoder = plan["magicoder"]
    pool_tokens = {
        "gsm8k": 24 * census["gsm8k"]["by_sequence"]["512"]["tokens"],
        "mbpp": 16 * census["mbpp"]["by_sequence"]["512"]["tokens"],
        "tinygsm": 2 * census["tinygsm"]["by_sequence"]["512"]["tokens"],
        "metamathqa": meta_tokens,
        "magicoder": 5 * magicoder["whole_ids"],
    }
    pool_targets = {
        "gsm8k": 24 * census["gsm8k"]["by_sequence"]["512"]["targets"],
        "mbpp": 16 * census["mbpp"]["by_sequence"]["512"]["targets"],
        "tinygsm": 2 * census["tinygsm"]["by_sequence"]["512"]["targets"],
        "metamathqa": meta_targets,
        "magicoder": 5 * magicoder["whole_targets"],
    }
    # Loader looks 100 conversations ahead and prefetches one microbatch (12 rows).
    upper = (1416 * 192 + 12 + 100) * 513
    assert sum(pool_tokens.values()) > upper, (pool_tokens, upper)
    return {"pool_tokens": pool_tokens, "pool_targets": pool_targets, "required_upper_tokens": upper}


def lineage(root, plan, label):
    info = plan["lineages"][label]
    arm, seed = info["arm"], info["seed"]
    ckpt_path = Path(info["ckpt_dir"]) if info["ckpt_dir"] else root / "runs" / label
    eval25_path = Path(info["eval25_dir"]) if info["eval25_dir"] else root / "runs" / label
    if not info["ckpt_dir"]:
        assert (ckpt_path / "gpu.txt").read_text().strip() == GPU, ckpt_path
    for stage in ("parent", "tail"):
        assert runtime(ckpt_path, stage) == plan["runtime"], (ckpt_path, stage)
        assert f"SFT seed: {seed};" in (ckpt_path / f"{stage}.log").read_text(encoding="utf-8"), (ckpt_path, stage)
    base_ledger = verify_base(root, plan, "w2")
    settings = plan["arms"][arm]
    uses_magicoder = arm in ("combo-nogsm", "combo-all")
    recipe = {
        **plan,
        "sft": {**plan["sft"], "magicoder": plan["magicoder"]["fingerprint"]} if uses_magicoder else plan["sft"],
    }
    parent = verify_checkpoint(ckpt_path, "parent", 1416, base_ledger, "base:w2:4737", False, recipe, settings)
    parent_targets = parent["consumed_assistant_targets"]
    assert bool(parent_targets.get("magicoder")) == uses_magicoder, ckpt_path
    checkpoints = {}
    for step in STEPS:
        meta = verify_checkpoint(
            ckpt_path, "tail", step, parent["compute_ledger"], "sft:parent:1416", True, recipe, settings,
        )
        assert "magicoder" not in meta["consumed_assistant_targets"], (ckpt_path, step)
        assert (checkpoint_dir(ckpt_path) / f"model_{step:06}.pt").stat().st_size > 0, (ckpt_path, step)
        checkpoints[step] = meta
    return ckpt_path, eval25_path, checkpoints


def score(ckpt_path, eval25_path, plan, step, meta):
    eval_dir = eval25_path if step == 25 else ckpt_path
    stem = eval_dir / f"tail-{step}"
    report, groups = evaluation(
        stem.with_suffix(".json"),
        stem.with_suffix(".predictions.jsonl"),
        plan["eval_config"],
        meta["compute_ledger"]["train_flops"],
    )
    assert report["suite"] == "data/val" and report["model"] == f"sft:tail:{step}", stem
    assert report["budget"]["rl_flops"] == report["budget"]["data_flops"] == 0, stem
    assert {key: sorted(rows) for key, rows in groups.items()} == plan["item_ids"], stem
    return report, groups


def preflight(root, control, magicoder, w42, w44):
    plan = read(control / "preflight.json")
    w37 = read(magicoder / "preflight.json")
    plan["magicoder"] = w37["magicoder"]
    items = load_suite("data/val")
    plan["item_ids"] = {
        key: sorted(row["id"] for row in items if f'{row["family"]}/{row["subset"]}' == key)
        for key in SUBSETS
    }
    assert len(items) == len({row["id"] for row in items}) == 638
    assert {key: len(ids) for key, ids in plan["item_ids"].items()} == SUBSETS

    selection = read(root / "selection/512.json")
    assert len(selection.pop("magicoder")) == plan["magicoder"]["whole_rows"]
    assert selection == read(control / "selection/512.json")
    assert w37["dose_arms"]["low"]["mix"] == COMBO_NOGSM_MIX

    base_ledger = verify_base(root, plan, "w2")
    assert base_ledger == verify_base(control, plan, "w2")
    base_flops = int(base_ledger["train_flops"])

    stacked_spec = plan["arms"]["w2/stacked"]
    short_spec = plan["arms"]["w2/stack512-short"]
    assert tuple(stacked_spec[k] for k in ("sequence", "micro", "batch", "parent", "horizon", "tail", "mix")) == (
        256, 24, 384, 1416, 1416, 100, BASE_MIX
    )
    assert tuple(short_spec[k] for k in ("sequence", "micro", "batch", "parent", "horizon", "tail", "mix")) == (
        512, 12, 192, 1416, 1416, 100, BASE_MIX
    )
    for spec in (stacked_spec, short_spec):
        for step in (0, *STEPS):
            expected = base_flops + (1416 + step) * POSITIONS * plan["flops_per_position"]
            if step != 25:
                assert spec["ledger"][str(step)] == expected
            assert expected <= CAP
            spec["ledger"][str(step)] = expected

    plan["arms"] = {
        "stacked": stacked_spec,
        "stack512-short": short_spec,
        "combo-nogsm": {**short_spec, "mix": COMBO_NOGSM_MIX},
        "combo-all": {**short_spec, "mix": COMBO_ALL_MIX},
    }
    plan["combo_all_capacity"] = combo_all_capacity(root, plan)

    def verify_log(log_path, marker):
        lines = log_path.read_text(encoding="utf-8").splitlines()
        assert GPU in lines and any(line.startswith(marker) for line in lines), log_path

    plan["lineages"] = {}
    for index, seed in enumerate(ORIGINAL):
        # stacked s1, s2, s42: W38 (5244026_0..2) + W42 tail-25 (5251137_0,2,4)
        t_job = f"5244026_{index}"
        e_job = f"5251137_{2 * index}"
        ckpt_dir = control / "runs" / f"w2-stacked-s{seed}"
        eval25_dir = w42 / "runs" / f"stacked-s{seed}"
        verify_log(control / "logs" / f"w2-{t_job}.log", f"W38 supplement w2 stacked seed={seed} ")
        verify_log(w42 / "logs" / f"reuse-{e_job}.log", f"W42 reuse arm=stacked seed={seed} ")
        plan["lineages"][label_for("stacked", seed)] = {
            "arm": "stacked", "seed": seed, "reused": True, "source": "W38+W42",
            "train_job": t_job, "eval25_job": e_job,
            "ckpt_dir": str(ckpt_dir), "eval25_dir": str(eval25_dir),
            "source_archive_prefix": f"/scratch/bche/results/checkpoints/sft/stack512-confirm/stacked-s{seed}",
        }
        # stack512-short s1, s2, s42: W38 (5244026_3..5) + W44 tail-25 (5251235_0,2,4)
        t_job = f"5244026_{3 + index}"
        e_job = f"5251235_{2 * index}"
        ckpt_dir = control / "runs" / f"w2-stack512-short-s{seed}"
        eval25_dir = w44 / "runs" / f"control-w2-s{seed}"
        verify_log(control / "logs" / f"w2-{t_job}.log", f"W38 supplement w2 stack512-short seed={seed} ")
        verify_log(w44 / "logs" / f"reuse-{e_job}.log", f"W44 reuse base=w2 arm=control seed={seed} ")
        plan["lineages"][label_for("stack512-short", seed)] = {
            "arm": "stack512-short", "seed": seed, "reused": True, "source": "W38+W44",
            "train_job": t_job, "eval25_job": e_job,
            "ckpt_dir": str(ckpt_dir), "eval25_dir": str(eval25_dir),
            "source_archive_prefix": f"/scratch/bche/results/checkpoints/sft/magicoder-confirm/control-w2-s{seed}",
        }
        # combo-nogsm s1, s2, s42: W37 (5244068_0..2) + W44 tail-25 (5251235_1,3,5)
        t_job = f"5244068_{index}"
        e_job = f"5251235_{2 * index + 1}"
        ckpt_dir = magicoder / "runs" / f"low-s{seed}"
        eval25_dir = w44 / "runs" / f"low-w2-s{seed}"
        verify_log(magicoder / "logs" / f"{t_job}.log", f"W37 Magicoder 512 low seed={seed} ")
        verify_log(w44 / "logs" / f"reuse-{e_job}.log", f"W44 reuse base=w2 arm=low seed={seed} ")
        plan["lineages"][label_for("combo-nogsm", seed)] = {
            "arm": "combo-nogsm", "seed": seed, "reused": True, "source": "W37+W44",
            "train_job": t_job, "eval25_job": e_job,
            "ckpt_dir": str(ckpt_dir), "eval25_dir": str(eval25_dir),
            "source_archive_prefix": f"/scratch/bche/results/checkpoints/sft/magicoder-confirm/low-w2-s{seed}",
        }

    for index, seed in enumerate(NEW):
        # stacked s3, s4, s5: W42 (5251135_0,2,4)
        t_job = f"5251135_{2 * index}"
        ckpt_dir = w42 / "runs" / f"stacked-s{seed}"
        verify_log(w42 / "logs" / f"fresh-{t_job}.log", f"W42 fresh arm=stacked seed={seed} ")
        plan["lineages"][label_for("stacked", seed)] = {
            "arm": "stacked", "seed": seed, "reused": True, "source": "W42",
            "train_job": t_job, "eval25_job": t_job,
            "ckpt_dir": str(ckpt_dir), "eval25_dir": str(ckpt_dir),
            "source_archive_prefix": f"/scratch/bche/results/checkpoints/sft/stack512-confirm/stacked-s{seed}",
        }
        # stack512-short s3, s4, s5: W44 (5251233_0,2,4)
        t_job = f"5251233_{2 * index}"
        ckpt_dir = w44 / "runs" / f"control-w2-s{seed}"
        verify_log(w44 / "logs" / f"fresh-{t_job}.log", f"W44 fresh base=w2 arm=control seed={seed} ")
        plan["lineages"][label_for("stack512-short", seed)] = {
            "arm": "stack512-short", "seed": seed, "reused": True, "source": "W44",
            "train_job": t_job, "eval25_job": t_job,
            "ckpt_dir": str(ckpt_dir), "eval25_dir": str(ckpt_dir),
            "source_archive_prefix": f"/scratch/bche/results/checkpoints/sft/magicoder-confirm/control-w2-s{seed}",
        }
        # combo-nogsm s3, s4, s5: W44 (5251233_1,3,5)
        t_job = f"5251233_{2 * index + 1}"
        ckpt_dir = w44 / "runs" / f"low-w2-s{seed}"
        verify_log(w44 / "logs" / f"fresh-{t_job}.log", f"W44 fresh base=w2 arm=low seed={seed} ")
        plan["lineages"][label_for("combo-nogsm", seed)] = {
            "arm": "combo-nogsm", "seed": seed, "reused": True, "source": "W44",
            "train_job": t_job, "eval25_job": t_job,
            "ckpt_dir": str(ckpt_dir), "eval25_dir": str(ckpt_dir),
            "source_archive_prefix": f"/scratch/bche/results/checkpoints/sft/magicoder-confirm/low-w2-s{seed}",
        }

    for seed in SEEDS:
        plan["lineages"][label_for("combo-all", seed)] = {
            "arm": "combo-all", "seed": seed, "reused": False, "source": "W48",
            "train_job": "", "eval25_job": "",
            "ckpt_dir": "", "eval25_dir": "",
            "source_archive_prefix": "",
        }

    plan["runtime"] = runtime(Path(plan["lineages"]["stack512-short-s1"]["ckpt_dir"]), "parent")
    assert plan["runtime"]["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"

    for label, info in plan["lineages"].items():
        if info["reused"]:
            ckpt_path, eval25_path, checkpoints = lineage(root, plan, label)
            assert (ckpt_path / "done").is_file() and (eval25_path / "done").is_file(), label
            for step in STEPS:
                score(ckpt_path, eval25_path, plan, step, checkpoints[step])
    return plan


def link_and_hash_step(source_ckpt_dir, destination, step, expected_archive_prefix=None):
    destination.mkdir(parents=True, exist_ok=True)
    hashes = []
    for name in (f"model_{step:06}.pt", f"meta_{step:06}.json"):
        target = destination / name
        original = source_ckpt_dir / name
        if not target.exists():
            target.hardlink_to(original)
        assert not target.is_symlink() and target.samefile(original), target
        digest = sha256_file(target)
        hashes.append(f"{digest}  {name}\n")
    if expected_archive_prefix:
        src_sums = Path(f"{expected_archive_prefix}-t{step}/SHA256SUMS").read_text(encoding="utf-8").splitlines()
        assert src_sums == [line.rstrip("\n") for line in hashes], (destination, step)
    receipt = destination / "SHA256SUMS"
    temp = receipt.with_suffix(".tmp")
    temp.write_text("".join(hashes), encoding="utf-8")
    temp.replace(receipt)


def archive_checkpoints(root, plan, label, archive):
    ckpt_path, eval25_path, checkpoints = lineage(root, plan, label)
    for step, meta in checkpoints.items():
        score(ckpt_path, eval25_path, plan, step, meta)
    src_dir = checkpoint_dir(ckpt_path)
    prefix = plan["lineages"][label]["source_archive_prefix"] or None
    for step in STEPS:
        link_and_hash_step(src_dir, archive / f"{label}-t{step}", step, prefix)


def archive_reused(root, plan, archive):
    jobs = []
    for label, info in plan["lineages"].items():
        if not info["reused"]:
            continue
        ckpt_path, _, _ = lineage(root, plan, label)
        src_dir = checkpoint_dir(ckpt_path)
        prefix = info["source_archive_prefix"]
        for step in STEPS:
            jobs.append((src_dir, archive / f"{label}-t{step}", step, prefix))
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(link_and_hash_step, *job) for job in jobs]
        for fut in futures:
            fut.result()


def paired(treatment, control, subsets):
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    seed_scores = np.zeros(len(treatment))
    weight = 100 / len(subsets)
    for subset in subsets:
        ids = sorted(treatment[0][1][subset])
        values = np.asarray([[a[1][subset][key] - b[1][subset][key] for key in ids]
                             for a, b in zip(treatment, control)])
        seed_scores += weight * values.mean(axis=1)
        support, frequency = np.unique(values.mean(axis=0), return_counts=True)
        draws += weight * (rng.multinomial(len(ids), frequency / len(ids), len(draws)) @ support) / len(ids)
    mean = float(seed_scores.mean())
    critical = {3: 4.3026527297, 6: 2.5705818356}[len(seed_scores)]
    radius = critical * seed_scores.std(ddof=1) / np.sqrt(len(seed_scores))
    return mean, np.quantile(draws, [0.025, 0.975]), (mean - radius, mean + radius)


def interval(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def render_panel(panel, title, seeds):
    print(f"\n## {title}\n")
    print("| Tail | Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Seed SD (pp) | Seeds (ordered) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    scores = {}
    for step in STEPS:
        runs_by_arm = {}
        for arm in ARMS:
            if all((arm, seed, step) in panel for seed in seeds):
                runs = [panel[arm, seed, step] for seed in seeds]
                runs_by_arm[arm] = runs
                stats = run_stats(runs)
                scores[step, arm] = stats
                subsets = " | ".join(f"{stats['means'][key]:.2f}%" for key in SUBSETS)
                per_seed = ", ".join(f"{value:.2f}" for value in stats["seed_scores_pct"])
                print(f"| {step} | {arm} | {stats['mean_pct']:.2f}% | {subsets} | {stats['seed_sd_pp']:.2f} | {per_seed} |")
        if len(runs_by_arm) == len(ARMS):
            pass
    print("\n| Tail | Contrast | Overall Δ (pp) | Item 95% CI | Seed 95% CI | Arith Δ | GSM8K Δ | PyMath Δ | MBPP Δ |")
    print("|---:|---|---:|---|---|---:|---:|---:|---:|")
    for step in STEPS:
        for left, right in CONTRASTS:
            if not (all((left, s, step) in panel for s in seeds) and all((right, s, step) in panel for s in seeds)):
                continue
            runs_l = [panel[left, s, step] for s in seeds]
            runs_r = [panel[right, s, step] for s in seeds]
            ov = paired(runs_l, runs_r, SUBSETS)
            sl = scores[step, left]["means"]
            sr = scores[step, right]["means"]
            sub_deltas = " | ".join(f"{sl[k] - sr[k]:+.2f}" for k in SUBSETS)
            print(f"| {step} | {left} vs {right} | {ov[0]:+.2f} | {interval(ov[1])} | {interval(ov[2])} | {sub_deltas} |")
    print("\nValidation-selected peaks among measured checkpoints:")
    for arm in ARMS:
        if all((step, arm) in scores for step in STEPS):
            peak = max(STEPS, key=lambda step: scores[step, arm]["mean_pct"])
            print(f"- {arm}: **{scores[peak, arm]['mean_pct']:.2f}% at tail {peak}**.")
        else:
            print(f"- {arm}: pending full sweep.")


def collect(root, plan, archive):
    panel, hashes, pending = {}, [], []
    for label, info in plan["lineages"].items():
        arm, seed = info["arm"], info["seed"]
        ckpt_path = Path(info["ckpt_dir"]) if info["ckpt_dir"] else root / "runs" / label
        eval25_path = Path(info["eval25_dir"]) if info["eval25_dir"] else root / "runs" / label
        if not ((ckpt_path / "done").is_file() and (eval25_path / "done").is_file()):
            pending.append(label)
            continue
        ckpt_path, eval25_path, checkpoints = lineage(root, plan, label)
        src_dir = checkpoint_dir(ckpt_path)
        for step, meta in checkpoints.items():
            panel[arm, seed, step] = score(ckpt_path, eval25_path, plan, step, meta)
            destination = archive / f"{label}-t{step}"
            receipts = (destination / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            assert len(receipts) == 2, destination
            for receipt, name in zip(receipts, (f"model_{step:06}.pt", f"meta_{step:06}.json")):
                checksum, recorded_name = receipt.split()
                target = destination / name
                assert recorded_name == name and len(bytes.fromhex(checksum)) == 32, destination
                assert not target.is_symlink() and target.samefile(src_dir / name), target
                if name.startswith("model_"):
                    hashes.append((checksum, target))
    print("# W48 SFT combination study\n")
    print("Pre-queued combination of stack512-short, Magicoder 5 passes, and parent-gsm24 on W2 d14 (strict deterministic SFT). "
          "Interpret together with pending single-factor confirmations (W42, W44, W46).\n")
    print("Pending lineages — " + (", ".join(pending) if pending else "none") + ".\n")
    print("## Reuse and lineage provenance\n")
    print("| Label | Arm | Seed | Source | Train job | Tail-25 eval job | Checkpoint source |")
    print("|---|---|---:|---|---|---|---|")
    for label, info in plan["lineages"].items():
        t_job = info["train_job"] or "pending/new"
        e_job = info["eval25_job"] or "pending/new"
        src_dir = info["ckpt_dir"] or str(root / "runs" / label)
        print(f"| `{label}` | `{info['arm']}` | {info['seed']} | {info['source']} | `{t_job}` | `{e_job}` | `{src_dir}` |")
    render_panel(panel, "Six-seed W2 panel (1, 2, 42, 3, 4, 5)", SEEDS)
    render_panel(panel, "Original W2 seeds (1, 2, 42)", ORIGINAL)
    render_panel(panel, "Prospective W2 seeds (3, 4, 5)", NEW)
    print("\n## Exact FLOPs on each lineage (strict cap <= 3e18)\n")
    print("| Arm | Pretraining | Through parent | Through tail 25 | Through tail 50 | Through tail 75 | Through tail 100 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        spec = plan["arms"][arm]
        flops = [spec["base_flops"], *(spec["ledger"][str(step)] for step in (0, *STEPS))]
        assert max(flops) <= CAP
        print(f"| `{arm}` | " + " | ".join(f"{value:,}" for value in flops) + " |")
    print("\n## Published model checkpoint SHA-256\n")
    for checksum, target in hashes:
        print(f"- `{checksum}` `{target}`")
    print("\n## Kuma receipts\n\n```text")
    jobs_file = root / "jobs.psv"
    print(jobs_file.read_text(encoding="utf-8").rstrip() if jobs_file.is_file() else "(none yet)")
    print("```")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "parameters", "verify", "archive", "archive-reused", "collect"))
    parser.add_argument("root", type=Path)
    parser.add_argument("args", nargs="*")
    options = parser.parse_args()
    root, action, args = options.root, options.action, options.args
    if action == "preflight":
        print(json.dumps(preflight(root, *map(Path, args)), indent=2))
        return
    plan = read(root / "preflight.json")
    if action == "parameters":
        seed = SEEDS[int(args[0])]
        print("combo-all", seed, plan["arms"]["combo-all"]["mix"])
    elif action == "verify":
        lineage(root, plan, args[0])
    elif action == "archive":
        archive_checkpoints(root, plan, args[0], Path(args[1]))
    elif action == "archive-reused":
        archive_reused(root, plan, Path(args[0]))
    else:
        collect(root, plan, Path(args[0]))


if __name__ == "__main__":
    main()
