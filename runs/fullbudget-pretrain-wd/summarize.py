"""Verify and compare the three matched d12 controls."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

from report import EXPECTED_COUNTS, LABELS, SEEDS, SUBSETS, get_run, paired_intervals, read

OLD = "FineWeb wd0.65"
NEW = "FineWeb wd0.25"
MIXED = "Mixed wd0.25"


def verify_jobs(root):
    pre_job = (root / "pretrain-job-id").read_text().strip()
    eval_job = (root / "eval-job-id").read_text().strip()
    with (root / "job-receipts.psv").open() as stream:
        rows = {row["JobID"]: row for row in csv.DictReader(stream, delimiter="|")}
    ids = [pre_job, *(f"{eval_job}_{index}" for index in range(4))]
    for job, count in zip(ids, (4, 1, 1, 1, 1)):
        row = rows[job]
        assert (row["State"], row["ExitCode"]) == ("COMPLETED", "0:0")
        assert f"gres/gpu:nvidia_l40s={count}" in row["AllocTRES"]
    return [(job, rows[job]["Elapsed"]) for job in ids]


def load_runs(root, full, control):
    new_base = read(root / "base-verified.json")
    old_base = read(control / "nanochat/base_checkpoints/pre6977_sft417/meta_006977.json")
    mixed = read(full / "d12/verified.json")
    runs = {group: {} for group in (OLD, NEW, MIXED)}
    for seed in SEEDS:
        arm = f"seed-{seed}"
        old_results = control / "nanochat/results"
        old_name = arm if seed != 42 else "seed-42-step-871"
        runs[OLD][seed] = get_run(old_results, old_name, old_results / f"{old_name}_outputs.jsonl")
        if seed == 42:
            runs[MIXED][seed] = get_run(full / "d12", "evaluation", full / "d12/predictions.jsonl")
        else:
            name = f"d12-seed-{seed}"
            results = full / f"seed-study/{name}/nanochat/results"
            runs[MIXED][seed] = get_run(results, name, results / f"{name}_outputs.jsonl")

        nanochat = root / arm / "nanochat"
        results = nanochat / "results"
        evaluation, items = get_run(results, arm, results / f"{arm}_outputs.jsonl")
        runs[NEW][seed] = evaluation, items

        checkpoint = nanochat / f"chatsft_checkpoints/{arm}"
        meta = read(max(checkpoint.glob("meta_*.json")))
        ref_sft = mixed["sft_metadata"]
        ref_args = read(control / "nanochat/chatsft_checkpoints/seed-1/meta_000871.json")["user_config"]
        expected_args = dict(ref_args, model_tag="d12", output_tag=arm, seed=seed)
        assert meta["user_config"] == expected_args
        assert (meta["step"], meta["device_batch_size"], meta["batch_size"], meta["total_batch_size"]) == (
            871, 32, 512, 98_304)
        assert (checkpoint / "model_000871.pt").stat().st_size > 0
        base, sft = meta["compute_ledger"]["stages"]
        assert base == new_base["compute_ledger"]["stages"][0]
        assert base["uid"] != old_base["compute_ledger"]["stages"][0]["uid"]
        reference_stage = ref_sft["compute_ledger"]["stages"][1]
        assert all(sft[key] == reference_stage[key] for key in ("stage", "step", "tokens", "flops", "data", "mixture"))
        budget = evaluation["budget"]
        assert meta["compute_ledger"]["train_flops"] == budget["total_flops"]
        assert budget["pretrain_flops"] == base["flops"] and budget["sft_flops"] == sft["flops"]
        assert budget["rl_flops"] == 0
    return runs


def score_tables(runs):
    evaluation, reference_items = runs[OLD][42]
    ids = [sorted(key for key in reference_items if key[0] == subset) for subset in SUBSETS]
    assert tuple(map(len, ids)) == EXPECTED_COUNTS
    matrices, means = {}, {}
    lines = ["## Official public validation", "",
             "| Base | SFT seed | Official | Arithmetic | GSM8K easy | Python math | MBPP easy |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group, samples in runs.items():
        matrices[group] = [np.array([[samples[seed][1][key] for key in keys] for seed in SEEDS]) for keys in ids]
        scores = []
        for index, seed in enumerate(SEEDS):
            result, items = samples[seed]
            assert items.keys() == reference_items.keys() and result["config"] == evaluation["config"]
            subsets = [matrix[index].mean() for matrix in matrices[group]]
            score = np.mean(subsets)
            assert np.isclose(score, result["summary"]["final_score"])
            scores.append([score, *subsets])
            lines.append(f"| {group} | {seed} | " + " | ".join(f"{value:.4%}" for value in scores[-1]) + " |")
        means[group] = np.mean(scores, axis=0)
        lines.append(f"| **{group}** | **Mean** | " + " | ".join(f"**{value:.4%}**" for value in means[group]) + " |")

    lines += ["", "| Comparison | Metric | Mean delta (pp) | Paired-item 95% interval (pp) | Paired-SFT-seed 95% interval (pp) |",
              "|---|---|---:|---:|---:|"]
    rng = np.random.default_rng(42)
    contrasts = {}
    for a, b in ((NEW, OLD), (MIXED, NEW), (MIXED, OLD)):
        delta, item_ci, seed_ci = paired_intervals(matrices[a], matrices[b], rng)
        contrasts[f"{a} − {b}"] = {"official_delta_pp": 100 * delta[0],
                                   "item_ci_pp": (100 * item_ci[0]).tolist(),
                                   "seed_ci_pp": (100 * seed_ci[0]).tolist()}
        for metric, gap, items, seeds in zip(LABELS, delta, item_ci, seed_ci):
            lines.append(f"| {a} − {b} | {metric} | {100*gap:+.3f} | "
                         f"[{100*items[0]:+.3f}, {100*items[1]:+.3f}] | [{100*seeds[0]:+.3f}, {100*seeds[1]:+.3f}] |")
    return lines, {key: float(value[0]) for key, value in means.items()}, contrasts


def bpb_table(root, full):
    ref = read(full / "seed-study/heldout-bpb.json")
    new = read(root / "heldout-bpb.json")
    assert new["sequence_length"] == ref["sequence_length"] == 1024
    assert new["sources"].keys() == ref["sources"].keys()
    lines = ["## Held-out BPB", "",
             "| Source | Scored text positions | Target bytes | FineWeb wd0.65 | FineWeb wd0.25 | Mixed wd0.25 |",
             "|---|---:|---:|---:|---:|---:|"]
    rows = {}
    for source, row in ref["sources"].items():
        actual = new["sources"][source]
        assert {key: value for key, value in row.items() if key != "bpb"} == {
            key: value for key, value in actual.items() if key != "bpb"}
        scores = [row["bpb"]["fineweb-d12"], actual["bpb"]["fineweb-wd025"], row["bpb"]["mixed-d12"]]
        rows[source] = dict(zip((OLD, NEW, MIXED), scores))
        lines.append(f"| {source} | {row['text_target_positions']:,} | {row['target_bytes']:,} | "
                     + " | ".join(f"{value:.6f}" for value in scores) + " |")
    return lines, rows


def main(root, full, control):
    jobs = verify_jobs(root)
    runs = load_runs(root, full, control)
    scores, means, contrasts = score_tables(runs)
    bpb, losses = bpb_table(root, full)
    warmdown = contrasts[f"{NEW} − {OLD}"]["official_delta_pp"]
    mixture = contrasts[f"{MIXED} − {NEW}"]["official_delta_pp"]
    total = runs[NEW][42][0]["budget"]["total_flops"]
    text = [
        "# W2c · matched-warmdown FineWeb control", "",
        f"The new FineWeb d12 base averaged **{means[NEW]:.4%}** across sl192 seeds 1, 2 and 42. "
        f"Reducing warmdown from 0.65 to 0.25 changed the FineWeb score by **{warmdown:+.3f} pp**. "
        f"At warmdown 0.25, switching from FineWeb to the 20/40/40 mixture changed the score by **{mixture:+.3f} pp**.", "",
        *scores, "",
        "The paired-item interval resamples IDs within each subset for 20,000 draws with SFT seeds held fixed. "
        "The paired-SFT-seed interval uses Student t with two degrees of freedom on the three matched seed differences, "
        "with validation items held fixed. Both describe variation conditional on one pretrained base per recipe.", "",
        "The three bases have the same architecture, initialization seed, tokenizer, 6,977 updates, 512×1,024 batch "
        "and pretraining FLOPs. The new FineWeb run matches every saved training argument of the mixed run except the mixture. "
        "The FineWeb warmdown comparison changes the warmdown ratio and saves intermediate checkpoints in the new run. "
        "The warmdown and matched-mixture deltas add to the original combined delta for these checkpoints.", "",
        *bpb, "",
        "The new base used the W2b scorer and its three pretraining validation splits. All three source receipts match W2b's "
        "ordered window SHA-256, position counts, target-byte denominators and source fingerprints.", "",
        "## Execution and artifacts", "",
        f"All three new SFT runs executed 871 sl192 updates and each used **{total:.16g}** total training FLOPs. "
        "The pretraining run retained seven checkpoints and 28 optimizer shards.", "",
        "| Stage | Slurm task | Elapsed |", "|---|---|---:|",
    ]
    for stage, (job, elapsed) in zip(("Pretraining", "SFT seed 1", "SFT seed 2", "SFT seed 42", "Held-out BPB"), jobs):
        text.append(f"| {stage} | `{job}` | {elapsed} |")
    text += ["", f"Kuma artifacts are under `{root}`. The base is `nanochat/base_checkpoints/d12/model_006977.pt`. "
             "Final SFT checkpoints are `seed-{1,2,42}/nanochat/chatsft_checkpoints/seed-{1,2,42}/model_000871.pt` "
             "with matching seed numbers in both path components. The worktree preserves [Slurm receipts](evidence/job-receipts.psv), "
             "[base metadata](evidence/base-verified.json), [BPB windows and scores](evidence/heldout-bpb.json), "
             "and the three new evaluations, predictions and analyses under `evidence/`."]
    (root / "RESULTS.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (root / "summary.json").write_text(json.dumps({"means": means, "contrasts": contrasts, "bpb": losses}, indent=2) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
