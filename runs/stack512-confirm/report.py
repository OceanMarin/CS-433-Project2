"""Verify matched W38 artifacts, publish W42 checkpoints, and collect paired results."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from combo_reference import SUBSETS, evaluation, read, run_stats
from tasks.eval_suite import load_suite
from w38_reference import CAP, POSITIONS, verify_base, verify_checkpoint


ARMS = ("stacked", "stack512")
REUSED = (1, 2, 42)
FRESH = (3, 4, 5)
STEPS = (25, 50, 75, 100)
GPU = "NVIDIA L40S, 46068 MiB, 560.35.03"
RUNTIME = (
    "mode", "rank", "local_rank", "world_size", "gpu", "gpu_bytes", "capability",
    "python", "torch", "torch_git", "cuda", "packages", "compute_dtype",
)
RUNTIME_ENV = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_DEVICE_ORDER", "PYTHONHASHSEED",
               "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def runtime(directory, stage):
    receipt = read(directory / stage / "rank-0.json")
    assert receipt["mode"] == "deterministic" and receipt["world_size"] == 1, directory
    settings = {key: receipt[key] for key in RUNTIME}
    settings["environment"] = {key: receipt["environment"][key] for key in RUNTIME_ENV}
    return settings


def historical(plan, base, arm, seed):
    return Path(plan["sources"][arm]) / "runs" / f"{base}-{arm}-s{seed}"


def lineage(root, plan, base, arm, seed):
    if seed in REUSED:
        directory = historical(plan, base, arm, seed)
    else:
        assert base == "w2"
        directory = root / "runs" / f"{arm}-s{seed}"
        assert (directory / "gpu.txt").read_text().strip() == GPU, directory
    for stage in ("parent", "tail"):
        assert runtime(directory, stage) == plan["runtime"], (directory, stage)
        log = (directory / f"{stage}.log").read_text(encoding="utf-8")
        assert f"SFT seed: {seed};" in log, (directory, stage, seed)
    settings = plan["arms"][f"{base}/{arm}"]
    base_ledger = verify_base(root, plan, base)
    parent = verify_checkpoint(directory, "parent", 1416, base_ledger, f"base:{base}:4737",
                               False, plan, settings)
    steps = {}
    for step in STEPS:
        steps[step] = verify_checkpoint(directory, "tail", step, parent["compute_ledger"],
                                        "sft:parent:1416", True, plan, settings)
        assert (directory / f"nanochat/chatsft_checkpoints/tail/model_{step:06}.pt").stat().st_size > 0
    return directory, steps


def result(directory, step, plan, checkpoint):
    stem = directory / f"tail-{step}"
    report, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                plan["eval_config"], checkpoint["compute_ledger"]["train_flops"])
    assert report["suite"] == "data/val" and report["model"] == f"sft:tail:{step}", stem
    assert report["budget"]["rl_flops"] == report["budget"]["data_flops"] == 0, stem
    for subset, rows in groups.items():
        assert set(rows) == set(plan["item_ids"][subset]), (stem, subset)
    return report, groups


def preflight(root, original, supplement):
    plan = read(supplement / "preflight.json")
    plan["sources"] = {"stacked": str(supplement), "stack512": str(original)}
    items = load_suite("data/val")
    plan["item_ids"] = {key: sorted(row["id"] for row in items
                                  if f'{row["family"]}/{row["subset"]}' == key) for key in SUBSETS}
    assert len(items) == len({item["id"] for item in items}) == sum(SUBSETS.values())
    assert all(len(plan["item_ids"][key]) == count for key, count in SUBSETS.items())
    plan["runtime"] = runtime(historical(plan, "w2", "stacked", 1), "parent")
    assert plan["runtime"]["gpu"] == "NVIDIA L40S"
    assert plan["runtime"]["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    expected = {"stacked": (256, 24, 384, 1416), "stack512": (512, 12, 192, 2220)}
    source_jobs = {"stacked": {"w2": 5244026, "s123": 5244028},
                   "stack512": {"w2": 5243628, "s123": 5243628}}
    offsets = {"stacked": {"w2": 0, "s123": 6}, "stack512": {"w2": 3, "s123": 18}}
    plan["historical_jobs"] = {}
    for base in ("w2", "s123"):
        base_flops = int(verify_base(root, plan, base)["train_flops"])
        for arm in ARMS:
            settings = plan["arms"][f"{base}/{arm}"]
            assert tuple(settings[key] for key in ("sequence", "micro", "batch", "horizon")) == expected[arm]
            assert settings["sequence"] * settings["batch"] == POSITIONS
            assert settings["sequence"] * settings["micro"] == 6144
            assert (settings["parent"], settings["tail"]) == (1416, 100)
            settings["ledger"]["25"] = base_flops + (1416 + 25) * POSITIONS * plan["flops_per_position"]
            assert max(settings["ledger"].values()) <= CAP
            for index, seed in enumerate(REUSED):
                directory, checkpoints = lineage(root, plan, base, arm, seed)
                assert (directory / "done").is_file()
                mode = "supplement" if arm == "stacked" else "fixed"
                task = offsets[arm][base] + index
                job = f"{source_jobs[arm][base]}_{task}"
                prefix = base if arm == "stacked" else mode
                job_log = Path(plan["sources"][arm]) / "logs" / f"{prefix}-{job}.log"
                log = job_log.read_text(encoding="utf-8")
                assert GPU in log.splitlines(), job_log
                assert f"W38 {mode} {base} {arm} seed={seed} " in log, job_log
                plan["historical_jobs"][f"{base}/{arm}/s{seed}"] = job
                for step in (50, 75, 100):
                    result(directory, step, plan, checkpoints[step])
    return plan


def local_results(root, plan, arm, seed):
    source, checkpoints = lineage(root, plan, "w2", arm, seed)
    out = root / "runs" / f"{arm}-s{seed}"
    runs = {step: result(out if step == 25 else source, step, plan, meta)
            for step, meta in checkpoints.items()}
    return source, runs


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def archive_checkpoints(root, plan, arm, seed, archive):
    source, _ = local_results(root, plan, arm, seed)
    for step in STEPS:
        destination = archive / f"{arm}-s{seed}-t{step}"
        destination.mkdir(parents=True, exist_ok=True)
        entries = []
        for name in (f"model_{step:06}.pt", f"meta_{step:06}.json"):
            original = source / "nanochat/chatsft_checkpoints/tail" / name
            target = destination / name
            if not target.exists():
                target.hardlink_to(original)
            assert not target.is_symlink() and original.samefile(target), target
            entries.append(f"{digest(target)}  {name}\n")
        temporary = destination / "SHA256SUMS.tmp"
        temporary.write_text("".join(entries), encoding="utf-8")
        temporary.replace(destination / "SHA256SUMS")


def paired(blocks):
    # Each block receives equal weight. The one-block case is the W42 or W38 seed interval.
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    per_seed = [np.zeros(len(left)) for left, _ in blocks]
    for subset, count in SUBSETS.items():
        by_block = []
        for index, (left, right) in enumerate(blocks):
            ids = sorted(left[0][1][subset])
            values = np.asarray([[a[1][subset][key] - b[1][subset][key] for key in ids]
                                 for a, b in zip(left, right)])
            per_seed[index] += 25 * values.mean(axis=1)
            by_block.append(values.mean(axis=0))
        # Multinomial counts equal independent item draws within each subset.
        support, frequency = np.unique(np.mean(by_block, axis=0), return_counts=True)
        draws += 25 * (rng.multinomial(count, frequency / count, len(draws)) @ support) / count
    mean = float(np.mean([scores.mean() for scores in per_seed]))
    seed_ci = None
    if len(blocks) == 1:
        scores = per_seed[0]
        critical = {3: 4.3026527297, 6: 2.5705818356}[len(scores)]
        radius = critical * scores.std(ddof=1) / np.sqrt(len(scores))
        seed_ci = (mean - radius, mean + radius)
    return mean, np.quantile(draws, [0.025, 0.975]), seed_ci


def ci(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def show_panel(panel, title, seeds):
    print(f"\n## {title}\n")
    print("| Tail | Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Seed SD (pp) | Seeds (ordered) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    print_pairs = []
    for step in STEPS:
        if any((arm, seed, step) not in panel for arm in ARMS for seed in seeds):
            continue
        block = tuple([panel[arm, seed, step] for seed in seeds] for arm in reversed(ARMS))
        for arm, runs in zip(reversed(ARMS), block):
            stats = run_stats(runs)
            subsets = " | ".join(f"{stats['means'][key]:.2f}%" for key in SUBSETS)
            scores = ", ".join(f"{value:.2f}" for value in stats["seed_scores_pct"])
            print(f"| {step} | {arm} | {stats['mean_pct']:.2f}% | {subsets} | {stats['seed_sd_pp']:.2f} | {scores} |")
        print_pairs.append((step, paired([block])))
    print("\n| Tail | Stack512 − stacked (pp) | Paired item 95% CI | Paired seed 95% CI |")
    print("|---:|---:|---|---|")
    for step, (mean, items, seed_ci) in print_pairs:
        print(f"| {step} | {mean:+.2f} | {ci(items)} | {ci(seed_ci)} |")
    return dict(print_pairs)


def collect(root, plan, archive):
    print("# W42 stack512 confirmation results\n")
    panel = {}
    pending = []
    archived = []
    for arm in ARMS:
        for seed in REUSED + FRESH:
            out = root / "runs" / f"{arm}-s{seed}"
            if not (out / "done").is_file():
                pending.append(out.name)
                if seed in REUSED:
                    source, steps = lineage(root, plan, "w2", arm, seed)
                    for step in (50, 75, 100):
                        panel[arm, seed, step] = result(source, step, plan, steps[step])
                continue
            source, runs = local_results(root, plan, arm, seed)
            for step, run in runs.items():
                panel[arm, seed, step] = run
                destination = archive / f"{arm}-s{seed}-t{step}"
                target = destination / f"model_{step:06}.pt"
                assert (source / "nanochat/chatsft_checkpoints/tail" / target.name).samefile(target)
                digest_line = (destination / "SHA256SUMS").read_text().splitlines()[0]
                checksum, name = digest_line.split()
                assert len(checksum) == 64 and name == target.name
                archived.append((target, checksum))
    print("Pending lineages or checkpoint publication — " + (", ".join(pending) if pending else "none") + ".")
    full = show_panel(panel, "Six W2 SFT seeds (1, 2, 42, 3, 4, 5)", REUSED + FRESH)
    show_panel(panel, "Original W38 W2 seed panel (1, 2, 42)", REUSED)
    print("\n## Tail-75 pooled W38 and W42 evidence\n")
    pooled = None
    if 75 in full:
        on_w2 = tuple([panel[arm, seed, 75] for seed in REUSED + FRESH] for arm in reversed(ARMS))
        on_s123 = []
        for arm in reversed(ARMS):
            runs = []
            for seed in REUSED:
                path, steps = lineage(root, plan, "s123", arm, seed)
                runs.append(result(path, 75, plan, steps[75]))
            on_s123.append(runs)
        s123_mean, s123_items, s123_seeds = paired([on_s123])
        pooled, pooled_items, _ = paired([on_w2, on_s123])
        print(f"W38 seed-123 repeat: **{s123_mean:+.2f} pp**, item 95% CI {ci(s123_items)}, "
              f"seed 95% CI {ci(s123_seeds)}.")
        print(f"Equal-base pooled effect: **{pooled:+.2f} pp**, paired item 95% CI {ci(pooled_items)}. "
              "W38's W2 lineages enter through W42 once. The interval conditions on the two available bases.")
    else:
        print("Pending the six W2 pairs.")
    print("\n## Recipe decision\n")
    if 25 not in full or 75 not in full:
        print("Pending both prespecified six-seed endpoints.")
    else:
        primary, replication = full[25], full[75]
        passes = (primary[1][0] > 0 or replication[1][0] > 0
                  or (primary[0] > 0 and replication[0] > 0 and pooled > 0))
        print("Adopt stack512 under the prespecified gate." if passes else
              "Retain stacked under the prespecified gate.")
    print("\n## Validation-selected peaks\n")
    for arm in ARMS:
        if all((arm, seed, step) in panel for seed in REUSED + FRESH for step in STEPS):
            scores = {step: run_stats([panel[arm, seed, step] for seed in REUSED + FRESH])
                      for step in STEPS}
            peak = max(STEPS, key=lambda step: scores[step]["mean_pct"])
            print(f"- {arm}: tail {peak}, {scores[peak]['mean_pct']:.2f}%.")
        else:
            print(f"- {arm}: pending the full sweep.")
    print("\n## Published checkpoint model SHA-256\n")
    for path, checksum in archived:
        print(f"- `{checksum}` `{path}`")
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
        seeds = {"reuse": REUSED, "fresh": FRESH}[mode]
        seed_index, arm_index = divmod(int(task), len(ARMS))
        seed, arm = seeds[seed_index], ARMS[arm_index]
        settings = plan["arms"][f"w2/{arm}"]
        fields = ("sequence", "micro", "batch", "horizon")
        print(arm, seed, *(settings[field] for field in fields), historical(plan, "w2", arm, seed))
    elif action == "collect":
        collect(root, plan, Path(args[0]))
    elif action == "verify":
        lineage(root, plan, "w2", args[0], int(args[1]))
    else:
        archive_checkpoints(root, plan, args[0], int(args[1]), Path(args[2]))


if __name__ == "__main__":
    main()
