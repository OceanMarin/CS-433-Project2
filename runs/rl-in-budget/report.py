"""Render verified W25 ledgers, endpoints, and official paired comparisons."""

from pathlib import Path
import sys

from combo_reference import SEEDS, SUBSETS, compare, run_stats
from verify import CAP, DOSES, INTERMEDIATE_STEPS, SCOUT, metadata, rl_checkpoints, selection, verified_evaluation


def score(result):
    return 100 * result[0]["summary"]["final_score"]


def cells(result):
    summary = result[0]["summary"]
    return " | ".join(f"{100*x:.2f}%" for x in (
        summary["final_score"], *(summary["subsets"][key]["accuracy"] for key in SUBSETS),
    ))


def paired(label, results, references):
    summary = run_stats(results)
    scores = " / ".join(f"{x:.2f}%" for x in summary["seed_scores_pct"])
    for reference, controls in references.items():
        delta = compare(results, controls)
        diffs = " / ".join(f"{x:+.2f}" for x in delta["seed_deltas_pp"])
        item, seed = (", ".join(f"{x:+.2f}" for x in delta[key])
                      for key in ("item_ci_pp", "seed_ci_pp"))
        print(f"| {label} | {reference} | {summary['mean_pct']:.2f}% | {scores} | "
              f"{diffs} | {delta['mean_pp']:+.2f} | [{item}] | [{seed}] |")


def main(root, parent):
    print("# W25 strict-budget RL evaluation")
    print(f"\nArray `{(root / 'train-job-id').read_text().strip()}` on Kuma. "
          "Each lineage inherits one frozen W2 base and one historical SFT seed.")
    print("\n```text\n" + (root / "job-receipts.psv").read_text().strip() + "\n```")
    print("\n## Verified checkpoint scores and full training FLOPs\n")
    print("| Tail | Seed | Checkpoint | RL step | Code tokens | C_RL | Total FLOPs | "
          "Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    stages = ("start", *(f"step-{step}" for step in INTERMEDIATE_STEPS), "final")
    results = {(tail, stage): [] for tail in (*DOSES, 75) for stage in stages}
    scouting = []
    for tail in (*DOSES, 75):
        for seed in SEEDS:
            tag = f"t-s{seed}"
            prefix = f"t{tail}-s{seed}"
            start = metadata(root, seed, tail)["compute_ledger"]
            if tail == 25:
                stem = root / f"results/{prefix}-start"
            else:
                stem = parent / f"results/{tag}-{tail}"
            if stem.with_suffix(".predictions.jsonl").is_file() and stem.with_suffix(".json").is_file():
                result = verified_evaluation(stem, f"sft:{tag}:{tail}", start)
                results[tail, "start"].append(result)
                print(f"| {tail} | {seed} | SFT start | — | 0 | 0 | "
                      f"{start['train_flops']:.0f} | {cells(result)} |")
            if tail == 75 or not (root / f"results/{prefix}.complete").exists():
                continue
            checkpoints = rl_checkpoints(root, tail, seed)
            for step, ledger in checkpoints.items():
                if ledger["train_flops"] > CAP:
                    scouting.append((tail, seed, step, ledger["train_flops"]))
            for label, step in selection(checkpoints, tail):
                ledger = checkpoints[step]
                stage = ledger["stages"][-1]
                result = verified_evaluation(root / f"results/{prefix}-{label}", f"rl:{tag}:{step}", ledger)
                results[tail, label].append(result)
                print(f"| {tail} | {seed} | {label} | {step} | {stage['code_tokens']:.0f} | "
                      f"{stage['flops']:.0f} | {ledger['train_flops']:.0f} | {cells(result)} |")
    for tail, seed, step, total in scouting:
        print(f"\n**{SCOUT}.** Tail {tail}, seed {seed}, RL step {step}, {total:.0f} FLOPs. "
              "The strict-budget gate excluded this checkpoint from official W25 evaluation.")
    print("\n## Paired three-seed differences\n")
    print("The 95% item interval resamples validation IDs within subsets, using shared IDs "
          "across seeds. The paired t interval fixes the validation set and uses two degrees of freedom.")
    print("\n| Endpoint | Control | Official mean | Seed scores (1 / 2 / 42) | "
          "Seed differences (pp) | Mean difference (pp) | Item 95% CI (pp) | Seed 95% CI (pp) |")
    print("|---|---|---:|---|---|---:|---|---|")
    for tail in DOSES:
        historical = results[75, "start"]
        for stage in stages:
            runs = results[tail, stage]
            label = f"Tail {tail}, {stage}"
            if len(runs) < 3:
                print(f"| {label} | — | Pending ({len(runs)}/3) | — | — | — | — | — |")
                continue
            controls = {"Historical tail 75": historical}
            if stage != "start":
                controls["Matched start"] = results[tail, "start"]
            paired(label, runs, controls)
    print("\n## Validation-selected peaks\n")
    for tail in DOSES:
        available = {stage: results[tail, stage] for stage in stages[1:]
                     if len(results[tail, stage]) == 3}
        if available.keys() != set(stages[1:]):
            print(f"- Tail {tail} peak pending until all prespecified checkpoints are eligible and evaluated.")
            continue
        stage, runs = max(available.items(), key=lambda entry: run_stats(entry[1])["mean_pct"])
        highest = max(((score(run), name, seed) for name, group in available.items()
                       for seed, run in zip(SEEDS, group)), key=lambda entry: entry[0])
        print(f"- Tail {tail} highest three-seed mean at {stage} is {run_stats(runs)['mean_pct']:.2f}%. "
              f"Highest individual score is {highest[0]:.2f}% at {highest[1]}, seed {highest[2]}.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:])) 
