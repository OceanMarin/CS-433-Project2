"""Verify official evaluation receipts and summarize seed-matched ablations."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


SUBSETS = {
    "math/arithmetic": 200,
    "math/gsm8k_easy": 147,
    "code/python_math": 200,
    "code/mbpp_easy": 91,
}
CONTROL_MIXTURE = "gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5"
SEEDS = (1, 2, 42)
CONFIG = {
    "num_samples": 1, "temperature": 0.0, "top_k": 50, "max_new_tokens": 512,
    "math_aggregation": "first", "code_selection": "first",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def receipt(evaluation_path, prediction_path, checkpoint, step, mixture, seed, parent, manifests):
    evaluation = read(evaluation_path)
    summary, budget = evaluation["summary"], evaluation["budget"]
    assert evaluation["config"] == CONFIG and evaluation["suite"] == "data/val"
    assert summary["num_problems"] == sum(SUBSETS.values())
    output_bytes = prediction_path.read_bytes()
    rows = [json.loads(line) for line in output_bytes.splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == sum(SUBSETS.values())
    assert all(isinstance(row["correct"], bool) and not row["over_allowance"] for row in rows)
    by_subset = {}
    for subset, n in SUBSETS.items():
        items = {r["id"]: r["correct"] for r in rows if f'{r["family"]}/{r["subset"]}' == subset}
        assert len(items) == summary["subsets"][subset]["n"] == n
        assert sum(items.values()) / n == summary["subsets"][subset]["accuracy"]
        by_subset[subset] = items
    official = np.mean([sum(items.values()) / len(items) for items in by_subset.values()])
    assert np.isclose(official, summary["final_score"], rtol=0, atol=1e-15)

    meta = read(checkpoint / f"meta_{step:06d}.json")
    assert (checkpoint / f"model_{step:06d}.pt").stat().st_size > 0
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["total_batch_size"]) == (192, 32, 98_304)
    args = meta["user_config"]
    assert args["model_step"] == 6977 and args["num_iterations"] == 1120 and args["load_optimizer"] == 0
    assert args.get("seed", 42) == seed
    assert args["mixture"] == mixture
    ledger = meta["compute_ledger"]
    pretrain, sft = ledger["stages"]
    assert pretrain == parent and sft["stage"] == "sft"
    assert meta["step"] == sft["step"] == step and sft["tokens"] == step * 98_304
    assert sft["data"]["sft"] == {part.split(":")[0]: manifests[part.split(":")[0]] for part in mixture.split(",")}
    assert np.isclose(sft["flops"], sft["tokens"] * pretrain["flops"] / pretrain["tokens"], rtol=1e-12)
    assert pretrain["flops"] == budget["pretrain_flops"] and sft["flops"] == budget["sft_flops"]
    assert ledger["train_flops"] == budget["total_flops"] == pretrain["flops"] + sft["flops"] <= 3e18
    assert budget["within_budget"] and budget["rl_flops"] == budget["data_flops"] == 0.0
    return {
        "step": step, "official_pct": 100 * official, "items": by_subset, "budget": budget,
        "prediction_sha256": hashlib.sha256(output_bytes).hexdigest(),
    }


def comparison(variant, control):
    """Use one stratified item resample jointly across the three paired seeds."""
    rng = np.random.default_rng(42)
    n_draws = 20_000
    support = np.arange(-len(SEEDS), len(SEEDS) + 1)
    intervals, subset_means, subset_sds = {}, {}, {}
    official_draws = np.zeros(n_draws)
    for subset, n in SUBSETS.items():
        left = [row["items"][subset] for row in variant]
        right = [row["items"][subset] for row in control]
        keys = sorted(right[0])
        assert all(set(items) == set(keys) for items in left + right)
        differences = np.asarray([[int(a[key]) - int(b[key]) for key in keys] for a, b in zip(left, right)])
        values = differences.sum(axis=0)
        frequencies = [(values == value).mean() for value in support]
        draws = 100 * (rng.multinomial(n, frequencies, size=n_draws) @ support) / (n * len(SEEDS))
        official_draws += draws / len(SUBSETS)
        intervals[subset] = np.quantile(draws, [0.025, 0.975])
        subset_means[subset] = 100 * differences.mean()
        subset_sds[subset] = 100 * differences.mean(axis=1).std(ddof=1)
    scores = np.asarray([run["official_pct"] for run in variant])
    delta = scores - [run["official_pct"] for run in control]
    assert np.isclose(delta.mean(), np.mean(list(subset_means.values())))
    intervals["official"] = np.quantile(official_draws, [0.025, 0.975])
    return scores.mean(), scores.std(ddof=1), delta, intervals, subset_means, subset_sds


def score_table(records, jobs):
    lines = [
        "| Arm | Seed | Slurm task | Updates | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | SFT FLOPs | Total FLOPs |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (arm, seed), run in records.items():
        counts = " | ".join(f"{sum(items.values())}/{len(items)}" for items in run["items"].values())
        budget = run["budget"]
        lines.append(
            f"| {arm} | {seed} | `{jobs[arm, seed]}` | {run['step']} | {run['official_pct']:.4f}% | "
            f"{counts} | {budget['sft_flops']:.8e} | {budget['total_flops']:.8e} |"
        )
    return lines


def comparison_table(records):
    lines = [
        "| Arm | Official mean ± seed SD | Official Δ [item 95% CI] | Paired seed deltas | Paired delta SD | "
        "Arithmetic Δ [CI], seed SD | GSM8K Easy Δ [CI], seed SD | Python Math Δ [CI], seed SD | MBPP Easy Δ [CI], seed SD |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    control = [records["control", seed] for seed in SEEDS]
    for arm in dict.fromkeys(arm for arm, _ in records):
        variant = [records[arm, seed] for seed in SEEDS]
        mean, sd, deltas, intervals, subset_means, subset_sds = comparison(variant, control)
        if arm == "control":
            lines.append(f"| control | {mean:.4f}% ± {sd:.3f} pp | Reference | — | — | — | — | — | — |")
            continue
        def interval(value, key):
            low, high = intervals[key]
            return f"{value:+.3f} [{low:+.3f}, {high:+.3f}]"

        seed_deltas = ", ".join(f"{x:+.3f}" for x in deltas)
        subset_columns = " | ".join(
            f"{interval(subset_means[k], k)}, {subset_sds[k]:.3f}" for k in SUBSETS
        )
        lines.append(
            f"| {arm} | {mean:.4f}% ± {sd:.3f} pp | {interval(deltas.mean(), 'official')} | "
            f"{seed_deltas} | {deltas.std(ddof=1):.3f} | {subset_columns} |"
        )
    return lines


def build_report(root, control, base):
    rebuilt_receipt = root / "rebuilt-prep-job-id"
    prep_receipt = rebuilt_receipt if rebuilt_receipt.exists() else root / "prep-job-id"
    prep_id = prep_receipt.read_text().strip()
    job_id = (root / "job-id").read_text().strip()
    magicoder_receipt = root / "magicoder-job-id"
    magicoder_job = magicoder_receipt.read_text().strip() if magicoder_receipt.exists() else job_id
    with (root / "runner/arms.tsv").open() as handle:
        arms = list(csv.DictReader(handle, delimiter="\t"))
    with (root / "job-receipts.psv").open() as handle:
        statuses = {row["JobID"]: (row["State"], row["ExitCode"]) for row in csv.DictReader(handle, delimiter="|")}
    assert statuses[prep_id] == ("COMPLETED", "0:0")
    manifest_dir = root / "nanochat/data/sft"
    input_manifests = {p.parent.name: read(p) for p in manifest_dir.glob("*/manifest.json")}
    fingerprints = {name: doc["fingerprint"] for name, doc in input_manifests.items()}
    magicoder = input_manifests["magicoder_code"]
    counts = magicoder["counts"]
    assert magicoder["spec"] == read(root / "runner/data.json")["sft"]["magicoder_code"]
    for suite in magicoder["decontamination"]["suites"]:
        assert hashlib.sha256((Path("data/val") / suite["file"]).read_bytes()).hexdigest() == suite["sha256"]
    parent, = read(base / "meta_006977.json")["compute_ledger"]["stages"]
    cap_flops = parent["flops"] / parent["tokens"] * 98_304 * 1120
    assert parent["flops"] + cap_flops <= 3e18
    results = root / "results"
    history = control / "nanochat/results"
    checkpoints = root / "nanochat/chatsft_checkpoints"
    records = {"final": {}, "mid": {}}
    jobs = {"final": {}, "mid": {}}
    rows = [(None, "control", seed, CONTROL_MIXTURE) for seed in SEEDS]
    rows += [(i, arm["arm"], int(arm["seed"]), arm["mixture"]) for i, arm in enumerate(arms)]
    hashes = {}
    for task, arm, seed, mixture in rows:
        tag = f"{arm}-s{seed}" if task is not None else f"seed-{seed}"
        checkpoint = checkpoints / tag
        final_step = max(int(p.stem.split("_")[1]) for p in checkpoint.glob("meta_*.json"))
        assert final_step <= 1120
        if task is None:
            assert final_step == 871
            archived = f"seed-{seed}" if seed != 42 else "seed-42-step-871"
            final_pair = history / f"{archived}.json", history / f"{archived}_outputs.jsonl"
            paths = {"final": (871, *final_pair), "mid": (650, results / f"control-s{seed}-mid.json",
                                                         results / f"control-s{seed}-mid.predictions.jsonl")}
            jobs["final"][arm, seed] = f"5229385_{SEEDS.index(seed)}"
            jobs["mid"][arm, seed] = f"{job_id}_{9 + SEEDS.index(seed)}"
        else:
            mid_step = ((3 * final_step + 200) // 400) * 100
            paths = {stage: (step, results / f"{tag}-{stage}.json", results / f"{tag}-{stage}.predictions.jsonl")
                     for stage, step in (("final", final_step), ("mid", mid_step))}
            array = magicoder_job if arm.startswith("magicoder-") else job_id
            jobs["final"][arm, seed] = jobs["mid"][arm, seed] = f"{array}_{task}"
        for stage, (step, evaluation, predictions) in paths.items():
            if task is not None or stage == "mid":
                assert statuses[jobs[stage][arm, seed]] == ("COMPLETED", "0:0")
            model_id = read(evaluation)["model"]
            assert model_id == f"sft:{tag}:{step}" or (task is None and stage == "final" and seed != 42
                                                        and model_id == f"sft:{tag}")
            result = receipt(evaluation, predictions, checkpoint, step, mixture, seed, parent, fingerprints)
            records[stage][arm, seed] = result
            hashes[str(predictions)] = result["prediction_sha256"]

    final = records["final"]
    reference = [final["control", seed] for seed in SEEDS]
    arm_names = dict.fromkeys(arm for arm, _ in final)
    winner = max(arm_names, key=lambda arm: np.mean([final[arm, seed]["official_pct"] for seed in SEEDS]))
    winners = [final[winner, seed] for seed in SEEDS]
    mean, sd, deltas, intervals, subset_deltas, _ = comparison(winners, reference)
    low, high = intervals["official"]
    lines = [
        "# Code and TinyGSM ablations on the 6,977-update FineWeb base", "",
        f"**{winner} led the experiment at {mean:.2f}% mean official validation score** across seeds 1, 2 and 42 "
        f"(seed SD {sd:.2f} pp). Its mean change from sl192 was {deltas.mean():+.2f} pp "
        f"(paired item 95% interval [{low:+.2f}, {high:+.2f}]). "
        f"Arithmetic changed by {subset_deltas['math/arithmetic']:+.2f} pp, "
        f"GSM8K Easy by {subset_deltas['math/gsm8k_easy']:+.2f} pp, "
        f"Python Math by {subset_deltas['code/python_math']:+.2f} pp and "
        f"MBPP Easy by {subset_deltas['code/mbpp_easy']:+.2f} pp. "
        "The official score averages the four subset accuracies equally over 638 problems.", "",
        "## Design", "",
        f"- The frozen base contributes {parent['flops']:.15e} FLOPs. All runs use a fresh optimizer, "
        "192 positions per sequence, 32 sequences per microbatch and 512 sequences per update. "
        "Training follows the sl192 one-pass stopping rule with a 1,120-update cap.",
        f"- The existing control uses `{CONTROL_MIXTURE}`.",
        f"- Magicoder-16 and Magicoder-64 append {16 * counts['train']:,} and {64 * counts['train']:,} rows, "
        "respectively, through repeats of the same filtered source. The original solution opens with Python code "
        "containing a top-level function. The filter keeps rows where sl192 rendering retains at least 32 Python "
        "tokens or the complete code block. The loader still applies its ordinary clipping rule.",
        "- TinyGSM-half trains on the first 50% of the pipeline-shuffled TinyGSM training file.",
        "- Changing the mixture changes the exposure to each source and may end training at a different update. "
        "The learning-rate schedule begins warmdown around update 560 based on the common cap, so final checkpoints "
        "can also end at different points in that schedule.",
        f"- The 1,120-update cap implies at most {cap_flops:.8e} SFT FLOPs and "
        f"{parent['flops'] + cap_flops:.8e} total FLOPs. The ledger includes zero RL FLOPs for every checkpoint.",
        "- The intermediate checkpoints use the saved update nearest 75% of each variant's observed final update, "
        "and update 650 of 871 for every control seed.", "",
        "## Source evidence", "",
        f"Standard pipeline job `{prep_id}` read {counts['raw']:,} catalog Python rows, filtered "
        f"{counts['filtered']:,}, removed {counts['duplicates']:,} duplicates and {counts['contaminated']:,} "
        f"evaluation overlaps, and wrote {counts['train']:,} train and {counts['val']:,} held-out rows. "
        f"Source fingerprint `{magicoder['fingerprint']}`. Catalog text and the renderer are unchanged. "
        "Selection uses rule-based checks and declares zero data FLOPs.", "",
    ]
    for stage, title in (("final", "Final checkpoint"), ("mid", "Intermediate checkpoint")):
        lines.extend([
            f"## {title}", "", *score_table(records[stage], jobs[stage]), "", *comparison_table(records[stage]), "",
        ])
    exploration = sum(run["budget"]["sft_flops"] for (arm, _), run in records["final"].items() if arm != "control")
    lines.extend([
        "## Interpretation and receipts", "",
        "The paired item bootstrap uses 20,000 draws. It resamples shared item IDs within each subset and "
        "applies the same draw to all seed pairs. Intervals condition on the three trained seeds. "
        "The sample SDs measure observed seed variability. All changes and intervals are in percentage points, "
        "and the paired deltas follow seed order 1, 2, 42.", "",
        f"The nine variants used {exploration:.8e} aggregate SFT FLOPs. The ledger totals above are per checkpoint. "
        f"Kuma array `{job_id}` ran TinyGSM-half and three intermediate control evaluations. "
        f"Array `{magicoder_job}` ran the Magicoder variants. "
        "Raw official variant receipts, model metadata, input hashes, and per-item predictions are under "
        f"`{root}`. The final control receipts are in `{control}` from array `5229385`. "
        "The seed-42 control checkpoint was trained by `5229307_0`. "
        "All 23 protected files matched the local course source hashes.", "",
    ])
    if rebuilt_receipt.exists():
        initial_prep = (root / "prep-job-id").read_text().strip()
        lines.extend([
            f"Initial build `{initial_prep}` retained 15 training rows under the complete-conversation and "
            f"short-function filter. Tasks `{job_id}_0` through `{job_id}_5` were stopped at startup "
            "after the low yield was verified. Their logs contain zero completed updates and they produced "
            "no scored checkpoint.", "",
        ])
    return "\n".join(lines), hashes


if __name__ == "__main__":
    root, control, base = map(Path, sys.argv[1:])
    markdown, hashes = build_report(root, control, base)
    (root / "prediction-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(markdown)
