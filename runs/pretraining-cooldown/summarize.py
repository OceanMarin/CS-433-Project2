"""Compare the four schedule-by-mixture cells with paired resampling."""

import math
from pathlib import Path
import sys

import numpy as np

from verify import ARMS, PHASES, predictions, read, write


CELLS = [(arm, ratio) for arm in ARMS for ratio in ("0.65", "0.25")]
CONTRASTS = {
    "FineWeb cooldown effect": np.array([-1, 1, 0, 0]),
    "20/40/40 cooldown effect": np.array([0, 0, -1, 1]),
    "Mixture × cooldown interaction": np.array([1, -1, -1, 1]),
}
DRAWS = 20_000
SEED = 42


def official_bootstrap(rows, rng):
    reference = rows[0]
    assert all(row.keys() == reference.keys() for row in rows)
    groups = {}
    for key in sorted(reference):
        groups.setdefault(key[:2], []).append([row[key] for row in rows])
    assert sorted(map(len, groups.values())) == [91, 147, 200, 200]
    observed = np.zeros(len(rows))
    draws = np.zeros((DRAWS, len(rows)))
    for group in groups.values():
        data = np.asarray(group)
        patterns, counts = np.unique(data, axis=0, return_counts=True)
        # Resample the full outcome vector for each item, preserving pairing across all cells.
        weights = rng.multinomial(len(data), counts / len(data), size=DRAWS) / len(data)
        draws += (weights @ patterns) / len(groups)
        observed += data.mean(axis=0) / len(groups)
    return observed, draws


def bpb_bootstrap(bpb, rng):
    reference = bpb[0]
    paired_fields = ("fineweb_fingerprint", "world_size", "device_batch_size", "seq_len", "eval_token_positions",
                     "bytes_by_global_batch", "ordered_token_digests_by_rank")
    assert all(all(cell[field] == reference[field] for field in paired_fields) for cell in bpb)
    assert reference["eval_token_positions"] == 10_485_760
    # The replay can cycle documents. Contiguous blocks describe variation across this stream.
    nats = np.array([cell["nats_by_global_batch"] for cell in bpb]).reshape(len(bpb), 10, 8).sum(axis=2)
    bits_denominator = math.log(2) * np.array(reference["bytes_by_global_batch"]).reshape(10, 8).sum(axis=1)
    assert np.isfinite(nats).all() and (bits_denominator > 0).all()
    observed = nats.sum(axis=1) / bits_denominator.sum()
    weights = rng.multinomial(10, np.full(10, 0.1), size=DRAWS)
    draws = (weights @ nats.T) / (weights @ bits_denominator)[:, None]
    return observed, draws


def contrasts(observed, draws):
    return {name: {"delta": float(observed @ coeffs),
                   "ci95": np.quantile(draws @ coeffs, [0.025, 0.975]).tolist()}
            for name, coeffs in CONTRASTS.items()}


def early_trajectory(root):
    trajectories = {}
    for arm in ARMS:
        values = {}
        for ratio in ("0.65", "0.25"):
            path = root / arm / f"pre-cooldown-bpb-{ratio}.txt"
            points = {int(line.split()[1]): float(line.split()[-1])
                      for line in path.read_text(encoding="utf-8").splitlines()}
            assert sorted(points) == [0, 250, 500, 750]
            values[ratio] = points
        maximum_delta = max(abs(values["0.25"][step] - values["0.65"][step]) for step in values["0.65"])
        trajectories[arm] = {"own_mixture_bpb": values, "max_absolute_delta": maximum_delta}
    return trajectories


def summarize(root, historical):
    rng = np.random.default_rng(SEED)
    cells = {f"{arm}/{ratio}": {} for arm, ratio in CELLS}
    effects = {}
    sample_digests = None
    for phase in PHASES:
        bpb, rows = [], []
        for arm, ratio in CELLS:
            source = root / arm if ratio == "0.25" else historical / ARMS[arm]
            evaluation = read(source / f"{phase}.evaluation.json")
            ledger = read(source / f"{phase}.ledger.json")
            rows.append(predictions(source / f"{phase}.predictions.jsonl"))
            loss = read(root / arm / f"{phase}.bpb-{ratio}.json")
            if sample_digests is None:
                sample_digests = loss["ordered_token_digests_by_rank"]
            assert loss["ordered_token_digests_by_rank"] == sample_digests
            bpb.append(loss)
            if phase == "base" and ratio == "0.65":
                archived = read(source / "fineweb-bpb.json")["fineweb_heldout_bpb"]
                assert math.isclose(loss["fineweb_heldout_bpb"], archived, rel_tol=0, abs_tol=2e-6)
            cells[f"{arm}/{ratio}"][phase] = {"official": evaluation["summary"], "budget": evaluation["budget"],
                                              "ledger": ledger, "fineweb_bpb": loss["fineweb_heldout_bpb"]}
        official, official_draws = official_bootstrap(rows, rng)
        loss, loss_draws = bpb_bootstrap(bpb, rng)
        for index, (arm, ratio) in enumerate(CELLS):
            cell = cells[f"{arm}/{ratio}"][phase]
            assert math.isclose(official[index], cell["official"]["final_score"], abs_tol=1e-12)
            assert math.isclose(loss[index], cell["fineweb_bpb"], abs_tol=1e-12)
        effects[phase] = {"official": contrasts(official, official_draws), "fineweb_bpb": contrasts(loss, loss_draws)}
    report = {"draws": DRAWS, "seed": SEED, "cells": cells, "effects": effects,
              "before_either_cooldown": early_trajectory(root)}
    write(root / "comparison.json", report)
    return report


def render(root, report):
    jobs = (root / "train-job-id").read_text().strip()
    eval_id = root / "evaluation-job-id"
    eval_job = eval_id.read_text().strip() if eval_id.exists() else None
    receipts = {}
    for line in (root / "job-receipts.psv").read_text().splitlines()[1:]:
        job, _, state, status, _, _, elapsed, node, _ = line.split("|")
        receipts[job] = (state, status, elapsed, node)
    lines = ["# CS-433 pretraining cooldown results", "",
             "The 0.25 cooldown was compared with the historical 0.65 cooldown within each mixture.",
             "Each row uses one training seed and four L40S GPUs. The official score is the mean of the four subset accuracies.", "",
             "| Training mixture | Cooldown ratio | Official base | Official fixed SFT | FineWeb BPB base | FineWeb BPB SFT | Training job |",
             "|---|---:|---:|---:|---:|---:|---|"]
    control_jobs = {"fineweb": "5184157_147, base evaluation 5221211_2", "20-40-40": "5221211_1"}
    for arm, ratio in CELLS:
        cell = report["cells"][f"{arm}/{ratio}"]
        base, sft = cell["base"], cell["sft"]
        job = control_jobs[arm] if ratio == "0.65" else f"{jobs}_{list(ARMS).index(arm)}"
        lines.append(f"| {arm} | {ratio} | {base['official']['final_score']:.4%} | {sft['official']['final_score']:.4%} | "
                     f"{base['fineweb_bpb']:.6f} | {sft['fineweb_bpb']:.6f} | `{job}` |")
    lines += ["", "| Contrast | Official base (pp) | Official fixed SFT (pp) | FineWeb BPB base | FineWeb BPB SFT |",
              "|---|---:|---:|---:|---:|"]
    for name in CONTRASTS:
        values = []
        for metric, scale, precision in (("official", 100, 3), ("fineweb_bpb", 1, 6)):
            for phase in PHASES:
                effect = report["effects"][phase][metric][name]
                delta, low, high = (number * scale for number in (effect["delta"], *effect["ci95"]))
                values.append(f"{delta:+.{precision}f} [{low:+.{precision}f}, {high:+.{precision}f}]")
        lines.append(f"| {name} | {' | '.join(values)} |")
    first = report["cells"]["fineweb/0.25"]["sft"]["ledger"]
    base, sft = first["stages"]
    for cell in report["cells"].values():
        ledger = cell["sft"]["ledger"]
        assert [stage["flops"] for stage in ledger["stages"]] == [base["flops"], sft["flops"]]
    lines += ["", "Every cooldown effect is 0.25 minus 0.65. The interaction subtracts the FineWeb cooldown effect from the 20/40/40 cooldown effect. Lower BPB is better.", "",
              "The official 95% percentile intervals use 20,000 paired resamples within the four public-validation subsets. All four checkpoints share each item draw. "
              "The BPB intervals use paired resamples of ten contiguous eight-batch blocks from the identical 10,485,760-position stream. "
              "They describe sensitivity to the measured stream, which can revisit documents. Training-seed uncertainty remains unmeasured.", "",
              "The historical and new trajectories were also compared at updates 0, 250, 500 and 750, before either cooldown. "
              f"The largest absolute separation in own-mixture BPB was {report['before_either_cooldown']['fineweb']['max_absolute_delta']:.6f} "
              f"on FineWeb and {report['before_either_cooldown']['20-40-40']['max_absolute_delta']:.6f} on 20/40/40. "
              "The paired intervals condition on the realized checkpoints and do not capture this run-to-run variation.", "",
              f"Each model ledger records {base['flops']:.16g} FLOPs for {base['step']:,} pretraining updates and "
              f"{sft['flops']:.16g} FLOPs for {sft['step']} SFT updates, totaling {first['train_flops']:.16g} FLOPs. "
              f"The two new trainings account for {2 * first['train_flops']:.16g} FLOPs. The training ledger excludes evaluation.", "",
              "| New job | Stage | State | Exit | Elapsed | Node |", "|---|---|---|---|---|---|"]
    new_jobs = [(jobs, "Train and evaluate")]
    if eval_job is not None:
        new_jobs.append((eval_job, "Resume evaluation"))
    for identifier, label in new_jobs:
        for task in range(len(ARMS)):
            job = f"{identifier}_{task}"
            lines.append(f"| `{job}` | {label} | {' | '.join(receipts[job])} |")
    if eval_job is not None:
        lines += ["", "The training array saved both base and SFT checkpoints and verified the complete base official evaluations. "
                  "Its first FineWeb BPB passes stopped on a tensor-shape error. The recovery array reused the checkpoint and base evaluation artifacts "
                  "and ran the remaining evaluations after flattening the loss and byte-mask tensors consistently."]
    lines += ["", "The two new base and SFT checkpoints and their four optimizer shards per stage are under the arm directories in scratch. "
              "`checkpoints.sha256` verifies their contents. `comparison.json` retains all four official subset summaries, training ledgers and paired estimates.", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    root, historical = map(Path, sys.argv[1:])
    render(root, summarize(root, historical))
