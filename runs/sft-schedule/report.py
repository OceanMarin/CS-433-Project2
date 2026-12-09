"""Verify official validation receipts and summarize the SFT schedule comparisons."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev, variance
import sys


CONTROL = Path("/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9/nanochat")
BASE = "pre6977_sft417"
SEEDS = (1, 2, 42)
PER_TOKEN = 773_851_824
POSITIONS = 98_304
BUDGET = 3e18


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_arms(root):
    with (root / "runner/arms.tsv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def preflight(root, arms):
    from nanochat.datapipe import fingerprints
    from tasks.registry import mixture_sources

    meta = read(root / f"nanochat/base_checkpoints/{BASE}/meta_006977.json")
    parent, = meta["compute_ledger"]["stages"]
    assert parent["step"] == 6977 and parent["init_from"] is None
    assert parent["mixture"] == {"fineweb": 1.0}
    assert parent["flops"] == meta["compute_ledger"]["train_flops"] == parent["tokens"] * PER_TOKEN
    original = read(CONTROL / "chatsft_checkpoints/seed-1/meta_000871.json")["compute_ledger"]["stages"]
    assert original[0] == parent
    frozen = original[1]["data"]["sft"]
    caps = {}
    for arm in arms:
        assert fingerprints(mixture_sources(arm["mixture"]), "sft") == frozen
        cost = int(arm["iterations"]) * POSITIONS * PER_TOKEN
        assert parent["flops"] + cost <= BUDGET
        caps[arm["arm"]] = {"sft": cost, "total": parent["flops"] + cost}
    write(root / "preflight.json", {"parent": parent, "sft_fingerprints": frozen, "caps": caps})


def collect(root, arms):
    sys.path.insert(0, str(root))
    from ablation_report import SUBSETS, paired_seeds, predictions

    preflight_receipt = read(root / "preflight.json")
    parent = preflight_receipt["parent"]
    expected_config = read(CONTROL / "results/seed-1.json")["config"]
    control_outputs = {1: "seed-1", 2: "seed-2", 42: "seed-42-step-871"}
    reference = predictions(CONTROL / "results/seed-1_outputs.jsonl")
    array = (root / "job-id").read_text(encoding="utf-8").strip()
    results = root / "results"
    runs = {}
    for arm_index, arm in enumerate(arms):
        name = arm["arm"]
        runs[name] = {}
        for seed_index, seed in enumerate(SEEDS):
            tag = f"{name}-s{seed}"
            job = (results / f"{tag}.job").read_text(encoding="utf-8").strip()
            assert job == f"{array}_{arm_index * len(SEEDS) + seed_index}"
            if name != "control":
                log = (root / f"logs/{job}.out").read_text(encoding="utf-8", errors="replace")
                assert f"Training mixture seed {seed};" in log
            model = f"seed-{seed}" if name == "control" else tag
            checkpoints = root / f"nanochat/chatsft_checkpoints/{model}"
            final = max(int(path.stem.split("_")[1]) for path in checkpoints.glob("meta_*.json"))
            scores = []
            for path in results.glob(f"{tag}-*.json"):
                step = int(path.stem.split("-")[-1])
                meta = read(checkpoints / f"meta_{step:06d}.json")
                settings = meta["user_config"]
                assert meta["step"] == step and step * 4 >= 3 * final
                if name == "control":
                    assert settings.get("seed", 42) == seed
                assert (settings["source"], settings["model_tag"], settings["model_step"]) == ("base", BASE, 6977)
                assert settings["load_optimizer"] == 0 and settings["mixture"] == arm["mixture"]
                assert settings["num_iterations"] == int(arm["iterations"])
                assert settings["init_lr_frac"] == float(arm["init_lr_frac"])
                assert settings["warmdown_ratio"] == float(arm["warmdown_ratio"])
                assert settings["warmup_ratio"] == settings["final_lr_frac"] == 0
                assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (192, 32, 512)
                assert meta["total_batch_size"] == POSITIONS and meta["model_config"]["sequence_len"] == 1024
                base, sft = meta["compute_ledger"]["stages"]
                assert base == parent and sft["stage"] == "sft" and sft["step"] == step
                assert sft["tokens"] == step * POSITIONS and sft["flops"] == step * POSITIONS * PER_TOKEN
                assert sft["data"]["sft"] == preflight_receipt["sft_fingerprints"]

                evaluation = read(path)
                assert evaluation["model"] == f"sft:{model}:{step}"
                assert evaluation["suite"] == "data/val" and evaluation["config"] == expected_config
                budget = evaluation["budget"]
                assert budget["pretrain_flops"] == parent["flops"] and budget["sft_flops"] == sft["flops"]
                assert budget["total_flops"] == meta["compute_ledger"]["train_flops"] <= BUDGET
                assert budget["within_budget"] and budget["rl_flops"] == 0
                outcome = predictions(path.with_name(f"{path.stem}.predictions.jsonl"))
                assert outcome.keys() == reference.keys()
                summary = evaluation["summary"]
                counts = {subset: sum(item["correct"] for item in outcome.values()
                                      if f'{item["family"]}/{item["subset"]}' == subset) for subset in SUBSETS}
                accuracy = {key: counts[key] / size for key, size in SUBSETS.items()}
                score = summary["final_score"]
                assert summary["num_problems"] == 638 and math.isclose(score, mean(accuracy.values()))
                assert all(summary["subsets"][key] == {"n": size, "accuracy": accuracy[key]}
                           for key, size in SUBSETS.items())
                if name == "control" and step == final:
                    archived = predictions(CONTROL / f"results/{control_outputs[seed]}_outputs.jsonl")
                    assert all(item["correct"] == archived[key]["correct"] for key, item in outcome.items())
                scores.append({"step": step, "score": 100 * score, "counts": counts, "budget": budget,
                               "outcome": outcome})
            scores.sort(key=lambda row: row["step"])
            assert len(scores) >= 3 and scores[-1]["step"] == final
            runs[name][seed] = {"job": job, "late": scores}

    def finals(name):
        return [runs[name][seed]["late"][-1] for seed in SEEDS]

    def comparison(name, control):
        left, right = finals(name), finals(control)
        gaps = [a["score"] - b["score"] for a, b in zip(left, right)]
        delta, low, high = paired_seeds([row["outcome"] for row in left], [row["outcome"] for row in right])
        return f"{delta:+.2f} [{low:+.2f}, {high:+.2f}]", stdev(gaps)

    title = "# SFT schedule on the full-budget FineWeb base"
    best = max(runs, key=lambda name: mean(row["score"] for row in finals(name)))
    best_avg = mean(row["score"] for row in finals(best))
    best_point, best_name, best_seed, best_step = max(
        (row["score"], name, seed, row["step"])
        for name, seeds in runs.items() for seed, run in seeds.items() for row in run["late"]
    )
    late_variances = {
        name: mean(variance(row["score"] for row in run["late"]) for run in seeds.values())
        for name, seeds in runs.items()
    }
    most_stable = min(late_variances, key=late_variances.get)
    best_tag = f"seed-{best_seed}" if best_name == "control" else f"{best_name}-s{best_seed}"
    best_checkpoint = root / f"nanochat/chatsft_checkpoints/{best_tag}/model_{best_step:06d}.pt"
    lines = [
        title, "",
        f"**{best}** had the highest final seed mean, **{best_avg:.2f}%**, across seeds 1, 2 and 42. "
        f"The highest individual score was **{best_point:.2f}%** for **{best_name}**, seed {best_seed}, step {best_step}. "
        "Each score uses all 638 official validation items with equal weight for the four subsets.", "",
        f"**{most_stable}** had the lowest average within-seed variance over the saved checkpoints in the final "
        f"quarter, **{late_variances[most_stable]:.2f} pp²**. The highest-mean recipe had "
        f"**{late_variances[best]:.2f} pp²**. The highest-scoring checkpoint is `{best_checkpoint}`.", "",
        "| Recipe | Matched control | Final mean | Seed SD (pp) | Δ vs matched (pp, 95% item CI) | "
        "Paired seed Δ SD (pp) | Δ vs 1× (pp, 95% item CI) | Mean late-checkpoint variance (pp²) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        name, control = arm["arm"], arm["control"]
        scores = [row["score"] for row in finals(name)]
        if control == "-":
            matched, spread, baseline = "—", "—", "—"
        else:
            matched, delta_sd = comparison(name, control)
            spread = f"{delta_sd:.2f}"
            baseline = comparison(name, "control")[0]
        lines.append(f"| {name} | {control} | {mean(scores):.2f}% | {stdev(scores):.2f} | {matched} | "
                     f"{spread} | {baseline} | {late_variances[name]:.2f} |")
    lines += [
        "", "The paired item bootstrap uses 20,000 stratified draws. Each draw resamples the same IDs across "
        "all six compared checkpoints and keeps the three observed seed pairs fixed. Seed SD and paired "
        "delta SD describe the observed spread across three runs.", "",
        "## Final and late checkpoints", "",
        "| Recipe | Seed | Slurm task | Step | Fraction | Official | Arithmetic /200 | GSM8K Easy /147 | "
        "Python Math /200 | MBPP Easy /91 | SFT FLOPs | Total FLOPs |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in runs:
        for seed, run in runs[name].items():
            final = run["late"][-1]["step"]
            for row in run["late"]:
                step, budget = row["step"], row["budget"]
                counts = " | ".join(str(row["counts"][key]) for key in SUBSETS)
                mark = "**" if step == final else ""
                lines.append(f"| {name} | {seed} | `{run['job']}` | {mark}{step}{mark} | {step / final:.1%} | "
                             f"{mark}{row['score']:.4f}%{mark} | {counts} | {budget['sft_flops']:.10e} | "
                             f"{budget['total_flops']:.10e} |")
    lines += ["", "## Checkpoint variation in the final quarter", "",
              "| Recipe | Seed | Score variance (pp²) | Range (pp) | Adjacent changes (pp) | Change variance (pp²) |",
              "|---|---:|---:|---:|---|---:|"]
    for name in runs:
        for seed, run in runs[name].items():
            scores = [row["score"] for row in run["late"]]
            changes = [b - a for a, b in zip(scores, scores[1:])]
            change_text = ", ".join(f"{change:+.2f}" for change in changes)
            lines.append(f"| {name} | {seed} | {variance(scores):.2f} | {max(scores) - min(scores):.2f} | "
                         f"{change_text} | {variance(changes):.2f} |")

    lines += [
        "", "The checkpoints within a run are correlated. The late-quarter sample variance describes the "
        "saved checkpoints and includes any trend during training. The fraction column uses the observed "
        "final update in each run.", "",
        "## Recipe and compute", "",
        "The 2× recipe reproduces W4 by doubling all source arguments. The MetaMathQA argument moves from 0.5 "
        "to 1.0, so this contrast includes both longer exposure and a broader MetaMathQA slice. The 2.5× recipe "
        "keeps the same distinct rows as 2× and repeats the leading fractions specified by the existing mixture "
        "loader. Both use the same 2,220-update cap; the trainer bases learning-rate progress on that cap even "
        "when it reaches the end of the training mixture earlier. Lower LR and longer warmdown each change one "
        "optimizer parameter relative to 2×. Lower LR changes the initial LR multiplier from 0.8 to 0.4. Longer "
        "warmdown changes the warmdown fraction from 0.50 to 0.75. All runs use fresh optimizers and 98,304 "
        "positions per update.", "",
        f"The shared pretraining stage records {parent['flops']:.16g} FLOPs. The new arms were capped at "
        f"{preflight_receipt['caps']['double']['sft']:.16g} SFT FLOPs and used zero RL FLOPs. "
        "The 1× checkpoint weights came from Slurm tasks `5229385_0` (seed 1), `5229385_1` (seed 2), and "
        "`5229307_0` (seed 42). The schedule array evaluated those saved weights and trained and evaluated the new arms.",
        "", f"Kuma artifacts are under `{root}`. Individual evaluations, per-item predictions, protected file hashes "
        "and checkpoint ledgers remain available there. The 23 protected source files match the pinned team baseline "
        "`a5c7c4a`. Its data-pipeline files `nanochat/datapipe.py` and `scripts/prepare_data.py` contain historical "
        "streaming changes relative to starter commit `706f357`. The schedule runner made no source modifications "
        "to Marin’s snapshot or to any protected paths. Hidden-test accuracy has not been measured.", "",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    action, directory = sys.argv[1:]
    root = Path(directory).resolve()
    {"preflight": preflight, "collect": collect}[action](root, read_arms(root))
