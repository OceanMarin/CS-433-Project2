"""Check frozen lineages, publish scored weights, and render the paired W44 study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from combo_reference import SUBSETS, evaluation, read, run_stats
from tasks.eval_suite import load_suite
from w38_reference import BASE_MIX, CAP, POSITIONS, verify_base, verify_checkpoint


ARMS = ("control", "low")
ORIGINAL = (1, 2, 42)
NEW = (3, 4, 5)
STEPS = (25, 50, 75, 100)
GPU = "NVIDIA L40S, 46068 MiB, 560.35.03"
RUNTIME_KEYS = ("mode", "rank", "local_rank", "world_size", "gpu", "gpu_bytes", "capability",
                "python", "torch", "torch_git", "cuda", "packages", "compute_dtype")
ENV_KEYS = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_DEVICE_ORDER", "PYTHONHASHSEED",
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
FRESH = [("w2", arm, seed) for seed in NEW for arm in ARMS] + [("s123", "low", seed) for seed in ORIGINAL]
REUSED = [("w2", arm, seed) for seed in ORIGINAL for arm in ARMS] + [("s123", "control", seed) for seed in ORIGINAL]


def label_for(base, arm, seed):
    return f"{arm}-{base}-s{seed}"


def runtime(directory, stage):
    info = read(directory / stage / "rank-0.json")
    assert info["mode"] == "deterministic" and info["world_size"] == 1, directory
    return {**{key: info[key] for key in RUNTIME_KEYS},
            "environment": {key: info["environment"][key] for key in ENV_KEYS}}


def checkpoint_dir(directory):
    return directory / "nanochat/chatsft_checkpoints/tail"


def lineage(root, plan, label):
    info = plan["lineages"][label]
    base, arm, seed = (info[key] for key in ("base", "arm", "seed"))
    path = Path(info["origin"]) if info["origin"] else root / "runs" / label
    for stage in ("parent", "tail"):
        assert runtime(path, stage) == plan["runtime"], (path, stage)
        assert f"SFT seed: {seed};" in (path / f"{stage}.log").read_text(), (path, stage)
    base_ledger = verify_base(root, plan, base)
    settings = plan["arms"][f"{base}/{arm}"]
    recipe = plan if arm == "control" else {
        **plan, "sft": {**plan["sft"], "magicoder": plan["magicoder"]["fingerprint"]},
    }
    parent = verify_checkpoint(path, "parent", 1416, base_ledger, f"base:{base}:4737", False, recipe, settings)
    parent_targets = parent["consumed_assistant_targets"]
    assert bool(parent_targets.get("magicoder")) == (arm == "low"), path
    checkpoints = {}
    for step in STEPS:
        meta = verify_checkpoint(path, "tail", step, parent["compute_ledger"], "sft:parent:1416",
                                 True, recipe, settings)
        assert "magicoder" not in meta["consumed_assistant_targets"], (path, step)
        assert (checkpoint_dir(path) / f"model_{step:06}.pt").stat().st_size > 0, (path, step)
        checkpoints[step] = meta
    return path, checkpoints


def score(path, plan, step, meta):
    stem = path / f"tail-{step}"
    report, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                plan["eval_config"], meta["compute_ledger"]["train_flops"])
    assert report["suite"] == "data/val" and report["model"] == f"sft:tail:{step}", stem
    assert report["budget"]["rl_flops"] == report["budget"]["data_flops"] == 0, stem
    assert {key: sorted(rows) for key, rows in groups.items()} == plan["item_ids"], stem
    return report, groups


def preflight(root, control, magicoder):
    plan = read(control / "preflight.json")
    w37 = read(magicoder / "preflight.json")
    plan["magicoder"] = w37["magicoder"]
    items = load_suite("data/val")
    plan["item_ids"] = {key: sorted(row["id"] for row in items if f'{row["family"]}/{row["subset"]}' == key)
                        for key in SUBSETS}
    assert len(items) == len({row["id"] for row in items}) == 638
    assert {key: len(ids) for key, ids in plan["item_ids"].items()} == SUBSETS
    selection = read(root / "selection/512.json")
    assert len(selection.pop("magicoder")) == plan["magicoder"]["whole_rows"]
    assert selection == read(control / "selection/512.json")
    assert w37["dose_arms"]["low"]["mix"] == f"{BASE_MIX},magicoder:5"
    plan["lineages"] = {}
    for base in ("w2", "s123"):
        base_flops = int(verify_base(root, plan, base)["train_flops"])
        assert verify_base(root, plan, base) == verify_base(control, plan, base)
        settings = plan["arms"][f"{base}/stack512-short"]
        assert tuple(settings[key] for key in ("sequence", "micro", "batch", "parent", "horizon", "tail", "mix")) == (
            512, 12, 192, 1416, 1416, 100, BASE_MIX)
        for step in (0, *STEPS):
            expected = base_flops + (1416 + step) * POSITIONS * plan["flops_per_position"]
            if step != 25:
                assert settings["ledger"][str(step)] == expected
            assert expected <= CAP
            settings["ledger"][str(step)] = expected
        plan["arms"][f"{base}/control"] = settings
        plan["arms"][f"{base}/low"] = {**settings, "mix": w37["dose_arms"]["low"]["mix"]}
    for base, arm, seed in FRESH + REUSED:
        origin = ""
        job = ""
        if (base, arm, seed) in REUSED:
            index = ORIGINAL.index(seed)
            if arm == "control":
                source_job, offset = {"w2": ("5244026", 3), "s123": ("5244028", 9)}[base]
                assert (control / f"{base}.job-id").read_text().strip() == source_job
                job = f"{source_job}_{offset + index}"
                origin = control / "runs" / f"{base}-stack512-short-s{seed}"
                log = control / "logs" / f"{base}-{job}.log"
                marker = f"W38 supplement {base} stack512-short seed={seed} "
            else:
                source_job = (magicoder / "job-id").read_text().strip()
                assert source_job == "5244068"
                job = f"{source_job}_{index}"
                origin = magicoder / "runs" / f"low-s{seed}"
                log = magicoder / "logs" / f"{job}.log"
                marker = f"W37 Magicoder 512 low seed={seed} "
            assert (origin / "done").is_file()
            lines = log.read_text().splitlines()
            assert GPU in lines and any(line.startswith(marker) for line in lines), log
        plan["lineages"][label_for(base, arm, seed)] = {"base": base, "arm": arm, "seed": seed,
                                                       "origin": str(origin), "source_job": job}
    plan["runtime"] = runtime(Path(plan["lineages"]["control-w2-s1"]["origin"]), "parent")
    assert plan["runtime"]["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    for base, arm, seed in REUSED:
        directory, checkpoints = lineage(root, plan, label_for(base, arm, seed))
        for step in (50, 75, 100):
            score(directory, plan, step, checkpoints[step])
    return plan


def artifact_paths(root, plan, label):
    source, checkpoints = lineage(root, plan, label)
    out = root / "runs" / label
    scores = {step: score(out if step == 25 else source, plan, step, meta)
              for step, meta in checkpoints.items()}
    return checkpoint_dir(source), scores


def archive_checkpoints(root, plan, label, archive):
    source, _ = artifact_paths(root, plan, label)
    for step in STEPS:
        destination = archive / f"{label}-t{step}"
        destination.mkdir(parents=True, exist_ok=True)
        hashes = []
        for name in (f"model_{step:06}.pt", f"meta_{step:06}.json"):
            target = destination / name
            original = source / name
            if not target.exists():
                target.hardlink_to(original)
            assert not target.is_symlink() and target.samefile(original), target
            digest = hashlib.sha256()
            with target.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            hashes.append(f"{digest.hexdigest()}  {name}\n")
        receipt = destination / "SHA256SUMS"
        temp = receipt.with_suffix(".tmp")
        temp.write_text("".join(hashes), encoding="utf-8")
        temp.replace(receipt)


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
        # The same sampled item IDs are used across arms and seeds in each subset.
        support, frequency = np.unique(values.mean(axis=0), return_counts=True)
        draws += weight * (rng.multinomial(len(ids), frequency / len(ids), len(draws)) @ support) / len(ids)
    mean = seed_scores.mean()
    critical = {3: 4.3026527297, 6: 2.5705818356}[len(seed_scores)]
    radius = critical * seed_scores.std(ddof=1) / np.sqrt(len(seed_scores))
    return mean, np.quantile(draws, [0.025, 0.975]), (mean - radius, mean + radius)


def interval(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def render_panel(panel, title, base, seeds):
    print(f"\n## {title}\n")
    print("| Tail | Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Scores in seed order (%) |")
    print("|---:|---|---:|---:|---:|---:|---:|---|")
    contrasts, scores = {}, {}
    mbpp = "code/mbpp_easy"
    non_arithmetic = [key for key in SUBSETS if key != "math/arithmetic"]
    assert len(non_arithmetic) == 3
    for step in STEPS:
        if any((label_for(base, arm, seed), step) not in panel for arm in ARMS for seed in seeds):
            continue
        runs = {arm: [panel[label_for(base, arm, seed), step] for seed in seeds] for arm in ARMS}
        scores[step] = {arm: run_stats(runs[arm]) for arm in ARMS}
        for arm, stats in scores[step].items():
            subsets = " | ".join(f"{stats['means'][key]:.2f}%" for key in SUBSETS)
            per_seed = ", ".join(f"{value:.2f}" for value in stats["seed_scores_pct"])
            print(f"| {step} | {arm} | {stats['mean_pct']:.2f}% | {subsets} | {per_seed} |")
        full = paired(runs["low"], runs["control"], SUBSETS)
        without = paired(runs["low"], runs["control"], non_arithmetic)
        mbpp_delta = scores[step]["low"]["means"][mbpp] - scores[step]["control"]["means"][mbpp]
        contrasts[step] = (full, without, mbpp_delta)
    print("\n| Tail | Overall Δ (pp) | Item 95% CI | Seed 95% CI | Non-Arithmetic Δ (pp) | Item 95% CI | Seed 95% CI | MBPP Δ (pp) |")
    print("|---:|---:|---|---|---:|---|---|---:|")
    for step, (all_tasks, without, mbpp_delta) in contrasts.items():
        print(f"| {step} | {all_tasks[0]:+.2f} | {interval(all_tasks[1])} | {interval(all_tasks[2])} | "
              f"{without[0]:+.2f} | {interval(without[1])} | {interval(without[2])} | {mbpp_delta:+.2f} |")
    if len(scores) == len(STEPS):
        for arm in ARMS:
            peak = max(STEPS, key=lambda step: scores[step][arm]["mean_pct"])
            print(f"\nValidation-selected {arm} peak among these checkpoints: "
                  f"**{scores[peak][arm]['mean_pct']:.2f}% at tail {peak}**.")
    return contrasts


def collect(root, plan, archive):
    panel, hashes, pending = {}, [], []
    for label, info in plan["lineages"].items():
        if not (root / "runs" / label / "done").is_file():
            pending.append(label)
            if info["origin"]:
                path, checkpoints = lineage(root, plan, label)
                for step in (50, 75, 100):
                    panel[label, step] = score(path, plan, step, checkpoints[step])
            continue
        source, scores = artifact_paths(root, plan, label)
        for step, result in scores.items():
            panel[label, step] = result
            destination = archive / f"{label}-t{step}"
            receipts = (destination / "SHA256SUMS").read_text().splitlines()
            assert len(receipts) == 2, destination
            for receipt, name in zip(receipts, (f"model_{step:06}.pt", f"meta_{step:06}.json")):
                checksum, recorded_name = receipt.split()
                target = destination / name
                assert recorded_name == name and len(bytes.fromhex(checksum)) == 32, destination
                assert not target.is_symlink() and target.samefile(source / name), target
                hashes.append((checksum, target))
    print("# W44 Magicoder confirmation\n")
    print("Win criterion at tail 75: W2 six-seed paired item 95% interval above zero, positive s123 "
          "overall change, and MBPP Easy improvement on both bases.\n")
    print("Pending lineages or checkpoint publication — " + (", ".join(pending) if pending else "none") + ".")
    w2 = render_panel(panel, "W2 primary panel, seeds 1, 2, 42, 3, 4, 5", "w2", ORIGINAL + NEW)
    render_panel(panel, "W2 original seeds 1, 2, 42", "w2", ORIGINAL)
    render_panel(panel, "W2 prospective seeds 3, 4, 5", "w2", NEW)
    s123 = render_panel(panel, "Seed-123 base, SFT seeds 1, 2, 42", "s123", ORIGINAL)
    print("\n## Prespecified decision\n")
    if 75 in w2 and 75 in s123:
        qualifies = w2[75][0][1][0] > 0 and s123[75][0][0] > 0 and w2[75][2] > 0 and s123[75][2] > 0
        print("Magicoder clears the win criterion." if qualifies else "Magicoder falls short of the win criterion.")
    else:
        print("Pending the full tail-75 panels.")
    print("\n## Exact FLOPs on each lineage\n")
    print("| Base | Pretraining | Through parent | Through tail 25 | Through tail 50 | Through tail 75 | Through tail 100 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for base in ("w2", "s123"):
        spec = plan["arms"][f"{base}/control"]
        flops = [spec["base_flops"], *(spec["ledger"][str(step)] for step in (0, *STEPS))]
        print(f"| {base} | " + " | ".join(f"{value:,}" for value in flops) + " |")
    print("\n## Checkpoint SHA-256\n")
    for checksum, target in hashes:
        print(f"- `{checksum}` `{target}`")
    print("\n## Kuma receipts\n\n```text")
    print((root / "jobs.psv").read_text().rstrip())
    print("```")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "parameters", "verify", "archive", "collect"))
    parser.add_argument("root", type=Path)
    parser.add_argument("args", nargs="*")
    options = parser.parse_args()
    root, action, args = options.root, options.action, options.args
    if action == "preflight":
        print(json.dumps(preflight(root, *map(Path, args)), indent=2))
        return
    plan = read(root / "preflight.json")
    if action == "parameters":
        mode, task = args
        base, arm, seed = {"fresh": FRESH, "reuse": REUSED}[mode][int(task)]
        info = plan["lineages"][label_for(base, arm, seed)]
        print(base, arm, seed, plan["arms"][f"{base}/{arm}"]["mix"], info["origin"] or "fresh")
    elif action == "verify":
        lineage(root, plan, args[0])
    elif action == "archive":
        archive_checkpoints(root, plan, args[0], Path(args[1]))
    else:
        collect(root, plan, Path(args[0]))


if __name__ == "__main__":
    main()
