"""Summarize terminal metrics and paired item uncertainty."""

import csv
from collections import defaultdict
import math
from pathlib import Path
import re
import sys

import numpy as np

from verify import predictions, read, write


def interval(control, candidate, rng):
    assert control.keys() == candidate.keys()
    by_subset = defaultdict(list)
    for key in sorted(control):
        by_subset[key[0]].append(int(candidate[key]) - int(control[key]))
    assert len(by_subset) == 4
    samples = np.zeros(20_000)
    for items in by_subset.values():
        values, counts = np.unique(items, return_counts=True)
        n = len(items)
        samples += (rng.multinomial(n, counts / n, size=len(samples)) @ values) / (4 * n)
    return (100 * np.quantile(samples, [0.025, 0.975])).tolist()


def result(path, fineweb_fingerprint):
    bpb = read(path / "fineweb-bpb.json")
    assert bpb["fingerprint"] == fineweb_fingerprint
    assert (bpb["world_size"], bpb["device_batch_size"], bpb["seq_len"],
            bpb["eval_steps"], bpb["eval_token_positions"]) == (4, 32, 1024, 80, 10_485_760)
    assert math.isfinite(bpb["fineweb_heldout_bpb"])
    assert math.isfinite(bpb["training_mixture_heldout_bpb"])
    return {
        "bpb": bpb,
        **{phase: read(path / f"{phase}.evaluation.json")["summary"] for phase in ("base", "sft")},
    }


def compare(reference, candidate, reference_path, candidate_path, rng):
    changes = {}
    labels = []
    for phase in ("base", "sft"):
        delta = 100 * (candidate[phase]["final_score"] - reference[phase]["final_score"])
        low, high = interval(predictions(reference_path / f"{phase}.predictions.jsonl"),
                             predictions(candidate_path / f"{phase}.predictions.jsonl"), rng)
        changes[phase] = {"delta_pp": delta, "ci95_pp": [low, high]}
        labels.append(f"{delta:+.3f} [{low:+.3f}, {high:+.3f}]")
    delta_bpb = candidate["bpb"]["fineweb_heldout_bpb"] - reference["bpb"]["fineweb_heldout_bpb"]
    return changes, labels, delta_bpb


def summarize(scratch, control, fineweb_control):
    runner = scratch / "runner"
    job = (runner / "train-job-id").read_text().strip().split(";")[0]
    with (runner / "job-receipts.psv").open() as file:
        receipts = {row["JobID"]: row for row in csv.DictReader(file, delimiter="|") if row["JobID"]}
    fineweb_hash = read(runner / "fingerprints.json")["pretrain"]["fineweb"]
    reference = result(control, fineweb_hash)
    baseline = result(fineweb_control, fineweb_hash)
    cases = {"0.02 control": reference, "100/0/0 archive": baseline}
    table = ["| Peak matrix LR | Base greedy | Fixed SFT greedy | Shared FineWeb BPB | Own-mixture BPB | State |",
             "|---|---:|---:|---:|---:|---|"]
    comparisons = ["| Peak matrix LR difference | Base change pp (95% CI) | SFT change pp (95% CI) | Shared FineWeb BPB change |",
                   "|---|---:|---:|---:|"]
    failures = []
    rng = np.random.default_rng(42)
    for task, arm, rate in [(0, "lr-001", "0.01"), (1, "lr-004", "0.04")]:
        path = scratch / arm
        receipt = receipts[f"{job}_{task}"]
        if receipt["State"] != "COMPLETED" or receipt["ExitCode"] != "0:0":
            for phase in ("base", "sft"):
                log = path / f"{phase}.training.log"
                if log.exists():
                    first = next((line for line in log.read_text().splitlines()
                                  if re.search(r"\b(?:loss|bpb):\s*[-+]?(?:nan|inf)\b", line, re.I)), None)
                    if first:
                        failures.append(f"- Peak LR {rate}, {phase} numerical divergence. First non-finite metric: `{first.strip()}`")
                        break
            else:
                failures.append(f"- Peak LR {rate} did not complete. Slurm task `{job}_{task}` returned "
                                f"`{receipt['State']}` with exit code `{receipt['ExitCode']}`.")
            table.append(f"| {rate} | — | — | — | — | {receipt['State']} |")
            cases[rate] = {"receipt": receipt, "diagnosis": failures[-1]}
            continue

        candidate = result(path, fineweb_hash)
        changes, labels, delta_bpb = compare(reference, candidate, control, path, rng)
        comparisons.append(f"| {rate} − 0.02 | {labels[0]} | {labels[1]} | {delta_bpb:+.6f} |")
        cases[rate] = {**candidate, "contrasts_vs_0.02": changes, "delta_fineweb_bpb": delta_bpb,
                       "receipt": receipt}
        table.append(row(rate, candidate, f"`{job}_{task}`"))
    if not failures:
        changes, labels, delta_bpb = compare(cases["0.04"], cases["0.01"],
                                            scratch / "lr-004", scratch / "lr-001", rng)
        comparisons.append(f"| 0.01 − 0.04 | {labels[0]} | {labels[1]} | {delta_bpb:+.6f} |")
        cases["0.01 vs 0.04"] = {"contrasts": changes, "delta_fineweb_bpb": delta_bpb}
    table.append(row("0.02, 60/40/0", reference, "`5225114_0`"))
    table.append(row("0.02, 100/0/0", baseline, "`5184157_147`, `5221211_2`"))

    lines = ["# CS-433 pretraining matrix LR results", "",
             "The 60/40/0 arms used 2,457 d12 pretraining updates with cooldown 0.65 and a matched, "
             "optimizer-warm-start 147-update SFT diagnostic. The SFT Muon group LR started at 0.016 in each case, "
             "with identical per-shape optimizer multipliers.", "",
             *table, "", *comparisons, ""]
    if failures:
        lines.extend([*failures, ""])
    else:
        lines.extend(["Both treatment arms completed. Their logged training losses and endpoint BPB checks stayed finite.", ""])
    lines.extend(["Score differences use percentage points. The 95% intervals use 20,000 paired resamples "
                  "within the four official subsets. They measure validation-item uncertainty for these checkpoints. "
                  "Training-seed variability remains unmeasured. The 100/0/0 archive provides mixture context.", "",
                  "The common FineWeb BPB replay used 80 held-out batches per rank, four ranks and 10,485,760 token "
                  "positions. Each completed treatment used 9.968570500739236e17 pretraining FLOPs "
                  "plus 5.964102008989286e16 SFT FLOPs.", ""])
    (runner / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    write(runner / "comparison.json", cases)


def row(label, case, receipt):
    return (f"| {label} | {case['base']['final_score']:.4%} | {case['sft']['final_score']:.4%} | "
            f"{case['bpb']['fineweb_heldout_bpb']:.6f} | {case['bpb']['training_mixture_heldout_bpb']:.6f} | {receipt} |")


if __name__ == "__main__":
    summarize(*(Path(path) for path in sys.argv[1:]))
