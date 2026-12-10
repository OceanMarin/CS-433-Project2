"""Freeze the specific checkpoints and their evaluator receipts before launching."""

import csv
import json
from pathlib import Path
import sys

scratch = Path("/scratch/bche")
shared = scratch / "results/checkpoints/sft"
early = scratch / "cs433-sft-parent-d14b-w28b"
early25 = scratch / "cs433-rl-in-budget-w25b-stacked-b3686a9d"
fresh = scratch / "cs433-reliability-gate-stacked-157b9025"
w37 = scratch / "cs433-mbpp-lift-w37-stacked/tail-control"


def model(root, tag, step):
    return root / "nanochat/chatsft_checkpoints" / tag / f"model_{step:06}.pt"


def official(directory, name):
    reference = directory / (name + ".predictions.jsonl")
    assert reference.is_file(), reference
    return str(reference)


def entries(catalog):
    for seed in (1, 2, 42, 3, 4, 5):
        for arm in ("stacked", "control"):
            tag = f"{arm}-s{seed}"
            is_early = seed in (1, 2, 42)
            work = early if is_early else fresh
            parent = model(work, f"{arm}-parent-s{seed}", 1416)
            parent_ref = "-" if is_early else official(work / "sft-only/results", tag + "-parent")
            yield (f"w34-{tag}-parent", parent, parent_ref, "-")
            if is_early:
                tail = model(early25, f"{arm}-tail-s{seed}", 25)
                tail_ref = official(early25 / "results", tag + "-start")
            else:
                tail = model(fresh, tag, 25)
                tail_ref = official(fresh / "sft-only/results", tag + "-tail25")
            checksum = catalog.get(str(tail), "-")
            if arm == "stacked":

                staged = shared / "reliability-gate/w2-stacked" / f"{tag}-t25" / tail.name
                if staged.is_file():
                    checksum = catalog.get(str(staged), checksum)
                    tail = staged
            yield (f"w34-{tag}-t25", tail, tail_ref, checksum)
    for seed in (1, 2):
        work = w37 / f"s{seed}"
        yield (f"w37-stacked-s{seed}-t75", model(work, f"t-s{seed}", 75),
               official(work / "results", f"t-s{seed}-75"), "-")


with open(sys.argv[1], encoding="utf-8", newline="") as handle:
    catalog = {}
    for row in csv.DictReader(handle):
        for key in ("kuma_sft_weights", "run_directory_weights"):
            catalog[row[key]] = row["weights_sha256"]
for name, weights, reference, checksum in entries(catalog):
    assert weights.is_file(), weights
    assert weights.with_name(weights.name.replace("model_", "meta_").replace(".pt", ".json")).is_file(), weights
    if reference != "-":
        receipt = json.loads(Path(reference.replace(".predictions.jsonl", ".json")).read_text())
        assert receipt["model"].startswith("sft:") and receipt["suite"] == "data/val", reference
        assert receipt["budget"]["rl_flops"] == 0 and receipt["summary"]["num_problems"] == 638, reference
        assert receipt["config"] == {"num_samples": 1, "temperature": 0.0, "top_k": 50, "max_new_tokens": 512,
                                     "math_aggregation": "first", "code_selection": "first"}, reference
    print(name, weights, reference, checksum, sep="\t")
