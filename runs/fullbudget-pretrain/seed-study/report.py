"""Verify W2b receipts and compare fixed evaluations on matched items and SFT seeds."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

SUBSETS = ("arithmetic", "gsm8k_easy", "python_math", "mbpp_easy")
LABELS = ("Official", "Arithmetic", "GSM8K easy", "Python math", "MBPP easy")
GROUPS = ("fineweb-d12", "mixed-d12", "mixed-d14")
SEEDS = (1, 2, 42)
EXPECTED_COUNTS = (200, 147, 200, 91)
T_975_DF2 = 4.302652729696142


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_run(folder, name, predictions):
    evaluation = read(folder / f"{name}.json")
    records = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    items = {(row["subset"], row["id"]): row["correct"] for row in records}
    assert len(records) == len(items) == evaluation["summary"]["num_problems"] == 638
    assert all(type(correct) is bool for correct in items.values())
    assert evaluation["suite"] == "data/val" and evaluation["budget"]["total_flops"] <= 3e18
    return evaluation, items


def paired_intervals(a, b, rng):
    # Each entry is a (seed, item) matrix. Item draws are shared across seeds and bases.
    draws, per_seed = [], []
    for first, second in zip(a, b):
        delta = first.astype(float) - second
        per_seed.append(delta.mean(axis=1))
        average = delta.mean(axis=0)
        draws.append(average[rng.integers(0, len(average), size=(20_000, len(average)))].mean(axis=1))
    draws.insert(0, np.mean(draws, axis=0))
    per_seed.insert(0, np.mean(per_seed, axis=0))
    center = np.mean(per_seed, axis=1)
    radius = T_975_DF2 * np.std(per_seed, axis=1, ddof=1) / np.sqrt(len(SEEDS))
    return center, np.quantile(draws, [0.025, 0.975], axis=1).T, np.stack((center-radius, center+radius), axis=1)


def main(root, full, control, control_base):
    job = (root / "job-id").read_text().strip()
    with (root / "job-receipts.psv").open() as stream:
        receipts = {row["JobID"]: row for row in csv.DictReader(stream, delimiter="|")}
    for index in range(5):
        row = receipts[f"{job}_{index}"]
        assert (row["State"], row["ExitCode"]) == ("COMPLETED", "0:0")
        assert "gres/gpu:nvidia_l40s=1" in row["AllocTRES"]

    control_parent = read(control_base / "meta_006977.json")
    original = {depth: read(full / f"d{depth}/verified.json") for depth in (12, 14)}
    runs = {group: {} for group in GROUPS}
    for seed in SEEDS:
        results = control / "nanochat/results"
        name = "seed-42-step-871" if seed == 42 else f"seed-{seed}"
        runs["fineweb-d12"][seed] = get_run(results, name, results / f"{name}_outputs.jsonl")
        for depth in (12, 14):
            if seed == 42:
                results = full / f"d{depth}"
                runs[f"mixed-d{depth}"][seed] = get_run(results, "evaluation", results / "predictions.jsonl")
                continue
            arm = f"d{depth}-seed-{seed}"
            nanochat = root / arm / "nanochat"
            results = nanochat / "results"
            evaluation, items = get_run(results, arm, results / f"{arm}_outputs.jsonl")
            runs[f"mixed-d{depth}"][seed] = (evaluation, items)
            ckpt = nanochat / f"chatsft_checkpoints/{arm}"
            meta = read(max(ckpt.glob("meta_*.json")))
            reference = original[depth]["sft_metadata"]
            control_config = read(control / f"nanochat/chatsft_checkpoints/seed-{seed}/meta_000871.json")["user_config"]
            expected = dict(control_config, model_tag=f"d{depth}", model_step=reference["user_config"]["model_step"],
                            output_tag=arm)
            assert meta["user_config"] == expected
            assert (meta["step"], meta["device_batch_size"], meta["batch_size"], meta["total_batch_size"]) == (
                871, 32, 512, 98_304)
            assert meta["compute_ledger"]["stages"][0] == original[depth]["base_metadata"]["compute_ledger"]["stages"][0]
            sft = meta["compute_ledger"]["stages"][1]
            control_sft = reference["compute_ledger"]["stages"][1]
            assert all(sft[key] == control_sft[key] for key in ("stage", "tokens", "flops", "data", "mixture"))
            assert meta["compute_ledger"]["train_flops"] == evaluation["budget"]["total_flops"]
            assert (ckpt / "model_000871.pt").stat().st_size > 0

    reference, reference_items = runs["fineweb-d12"][42]
    ids = [sorted(key for key in reference_items if key[0] == subset) for subset in SUBSETS]
    assert tuple(map(len, ids)) == EXPECTED_COUNTS
    matrices, lines = {}, [
        "## Follow-up W2b · matched SFT seeds and held-out BPB", "",
        "| Base | SFT seed | Official | Arithmetic | GSM8K easy | Python math | MBPP easy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, seeds in runs.items():
        matrices[group] = [np.array([[seeds[seed][1][key] for key in subset] for seed in SEEDS]) for subset in ids]
        scores = []
        for index, seed in enumerate(SEEDS):
            evaluation, items = seeds[seed]
            assert items.keys() == reference_items.keys() and evaluation["config"] == reference["config"]
            subset_scores = [matrix[index].mean() for matrix in matrices[group]]
            score = float(np.mean(subset_scores))
            assert np.isclose(score, evaluation["summary"]["final_score"])
            scores.append([score, *subset_scores])
            lines.append(f"| {group} | {seed} | " + " | ".join(f"{x:.4%}" for x in scores[-1]) + " |")
        lines.append(f"| **{group}** | **Mean** | " + " | ".join(f"**{x:.4%}**" for x in np.mean(scores, axis=0)) + " |")

    lines += [
        "", "All four new runs used the control's byte-identical adapted trainer and reached update 871.",
        "The d12 runs used 2.896976335106212e18 FLOPs each and the d14 runs used 2.9276870768787456e18 FLOPs each.",
        f"Array `{job}` tasks 0–3 ran d12 seeds 1 and 2, then d14 seeds 1 and 2 in array index order. "
        "Task 4 ran the BPB evaluation. Each used one L40S. Seed 42 uses the original evaluations.", "",
        "| Comparison | Metric | Mean delta (pp) | Paired-item 95% interval (pp) | Paired-SFT-seed 95% interval (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    rng = np.random.default_rng(42)
    for a, b in (("mixed-d12", "fineweb-d12"), ("mixed-d14", "mixed-d12"), ("mixed-d14", "fineweb-d12")):
        delta, item_ci, seed_ci = paired_intervals(matrices[a], matrices[b], rng)
        for metric, gap, items, seeds in zip(LABELS, delta, item_ci, seed_ci):
            lines.append(f"| {a} − {b} | {metric} | {100*gap:+.3f} | "
                         f"[{100*items[0]:+.3f}, {100*items[1]:+.3f}] | [{100*seeds[0]:+.3f}, {100*seeds[1]:+.3f}] |")

    control_ratio = control_parent["user_config"]["warmdown_ratio"]
    mixed_ratio = original[12]["base_metadata"]["user_config"]["warmdown_ratio"]
    lines += [
        "", "The paired-item interval uses 20,000 bootstrap samples of item IDs within each subset, "
        "holding the three SFT seeds fixed. The paired-SFT-seed interval uses a Student t interval on "
        "the three seed-matched differences with the 638 items fixed. Both estimates condition on the "
        "one pretrained base per group, and the three-seed intervals depend on the normal approximation for seed differences.", "",
        f"The two d12 bases have equal depth, batch size, steps and pretraining FLOPs. "
        f"Their mixture and warmdown both differ. FineWeb uses warmdown {control_ratio}, "
        f"and mixed d12 uses {mixed_ratio}. This comparison estimates the combined pretraining-recipe difference. "
        "The two mixed bases use the same source mixture and warmdown ratio at approximately equal pretraining FLOPs. "
        "Their comparison measures the depth and token-allocation tradeoff at that compute budget.", "",
        "| Held-out source | Scored text positions | Target bytes | FineWeb d12 BPB | Mixed d12 BPB | Mixed d14 BPB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    bpb = read(root / "heldout-bpb.json")
    for source, stats in bpb["sources"].items():
        assert stats["document_count"] == 2000 and stats["target_bytes"] > 0
        scores = " | ".join(f"{stats['bpb'][group]:.6f}" for group in GROUPS)
        lines.append(f"| {source} | {stats['text_target_positions']:,} | {stats['target_bytes']:,} | {scores} |")
    lines += [
        "", "Each source uses its canonical pretraining validation split, in stored document order. "
        "The recipe prepends BOS to each document and scores contiguous 1,024-target windows from one pass, dropping the short tail. "
        "For each source all models share the same windows, tokenizer and byte denominator. "
        "The course BPB routine excludes zero-byte special tokens.",
        "", "The [BPB receipt](seed-study/evidence/heldout-bpb.json) records window SHA-256 and token counts. "
        "The [Slurm receipt](seed-study/evidence/job-receipts.psv) and per-run evaluations and analysis are in "
        "`seed-study/evidence/` locally and `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/seed-study/` on Kuma.",
    ]
    (root / "RESULTS-W2b.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
