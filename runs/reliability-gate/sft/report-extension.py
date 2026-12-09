"""Verify and compare the complete fixed tails on the six matched SFT seeds."""

from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

from combo_reference import compare, evaluation, read
from report import CAP, PARENT_STEP, SEEDS, TAIL_MIX, checkpoint, verified_parent


STEPS = (25, 50, 75, 100)
EARLIER_SEEDS = (1, 2, 42)
ARMS = ("control", "stacked")
EARLIER = Path("/scratch/bche/cs433-sft-parent-d14b-w28b")
EARLIER_TAIL25 = Path("/scratch/bche/cs433-rl-in-budget-w25b-stacked-b3686a9d")


def evaluation_source(output, arm, seed, step):
    tag = f"{arm}-s{seed}"
    if seed in EARLIER_SEEDS:
        if step == 25:
            return EARLIER_TAIL25 / "results" / f"{tag}-start", f"sft:{arm}-tail-s{seed}:25"
        output = EARLIER
    return output / "results" / f"{tag}-{step}", f"sft:{tag}:{step}"


def tail_ledger(parents, output, plan, arm, seed, step):
    parent = verified_parent(parents, plan, arm, seed)
    tag = f"{arm}-s{seed}"
    meta = checkpoint(output, plan, tag, step, TAIL_MIX, 150, 192, 32, 512,
                      parent["compute_ledger"], f"sft:{arm}-parent-s{seed}:{PARENT_STEP}", "tail")
    return meta["compute_ledger"]


def prepare(parents, output, plan):
    assert plan["exact_flops"]["100"] == 2_999_941_072_080_076_800 <= CAP
    for arm_index, arm in enumerate(ARMS):
        for seed_index, seed in enumerate(SEEDS):
            verified_parent(parents, plan, arm, seed)
            weight = parents / "nanochat/chatsft_checkpoints" / f"{arm}-parent-s{seed}" / "model_001416.pt"
            assert weight.stat().st_size > 0
            # The pinned adapter emits the seed in the run log, outside user_config.
            task = seed_index * len(ARMS) + arm_index
            log = parents / "logs" / f"5240271_{task}.out"
            assert f"SFT seed: {seed};" in log.read_text(encoding="utf-8")
        for seed in EARLIER_SEEDS:
            for step in STEPS:
                stem, _ = evaluation_source(output, arm, seed, step)
                assert stem.with_suffix(".json").is_file()
                assert stem.with_suffix(".predictions.jsonl").is_file()
                tail_ledger(EARLIER, EARLIER, plan, arm, seed, step)
    print("Verified six saved parents, 24 earlier SFT receipt pairs, and the strict tail-100 budget.")


def checked_evaluation(parents, output, plan, arm, seed, step):
    if seed in EARLIER_SEEDS:
        parents, output = EARLIER, EARLIER
    ledger = tail_ledger(parents, output, plan, arm, seed, step)
    stem, model = evaluation_source(output, arm, seed, step)
    receipt, items = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                plan["eval_config"], ledger["train_flops"])
    assert receipt["model"] == model and receipt["suite"] == "data/val"
    assert receipt["budget"]["rl_flops"] == receipt["budget"]["data_flops"] == 0
    return receipt, items


def interval(values):
    return f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def collect(parents, output, plan):
    pending = [f"{arm}-s{seed}" for arm in ARMS for seed in SEEDS
               if not (output / "results" / f"{arm}-s{seed}.done").is_file()]
    if pending:
        print("Pending SFT tails: " + ", ".join(pending))
        return

    seeds = EARLIER_SEEDS + SEEDS
    rows = []
    seed_deltas = []
    print("# W34 stacked fixed-tail comparison\n")
    print("| Tail | Stacked mean | Control mean | Stacked seed SD (pp) | Earlier paired Δ (pp) | "
          "Fresh paired Δ (pp) | Fresh item 95% CI (pp) | All-six paired Δ (pp) | "
          "All-six paired seed 95% CI (pp) | Stacked mean − SE |")
    print("|---|---:|---:|---:|---:|---:|---|---:|---|---:|")
    for step in STEPS:
        control, stacked = ([checked_evaluation(parents, output, plan, arm, seed, step) for seed in seeds]
                            for arm in ARMS)
        earlier = compare(stacked[:3], control[:3])
        fresh = compare(stacked[3:], control[3:])
        delta = earlier["seed_deltas_pp"] + fresh["seed_deltas_pp"]
        effect = mean(delta)
        radius = 2.570581835636314 * stdev(delta) / sqrt(len(seeds))
        stacked_scores = [100 * receipt["summary"]["final_score"] for receipt, _ in stacked]
        control_scores = [100 * receipt["summary"]["final_score"] for receipt, _ in control]
        stacked_mean, stacked_sd = mean(stacked_scores), stdev(stacked_scores)
        selection = stacked_mean - stacked_sd / sqrt(len(seeds))
        rows.append((selection, stacked_mean, step))
        print(f"| {step} | {stacked_mean:.2f}% | {mean(control_scores):.2f}% | {stacked_sd:.2f} | "
              f"{earlier['mean_pp']:+.2f} | {fresh['mean_pp']:+.2f} | {interval(fresh['item_ci_pp'])} | "
              f"{effect:+.2f} | {interval((effect - radius, effect + radius))} | {selection:.2f}% |")
        seed_deltas.append((step, " / ".join(f"{value:+.2f}" for value in delta)))
    print("\nPaired seed effects in order 1 / 2 / 42 / 3 / 4 / 5:")
    for step, effects in seed_deltas:
        print(f"- Tail {step}: {effects} pp")
    _, _, choice = max(rows, key=lambda row: (row[0], row[1], -row[2]))
    print(f"\nPre-register tail {choice} for future stacked-recipe comparisons. This is a validation-based "
          "choice using the all-six stacked mean minus one seed standard error.")


if __name__ == "__main__":
    parent_arg, output_arg, command, *args = sys.argv[1:]
    parents, output = Path(parent_arg), Path(output_arg)
    plan = read(parents / "preflight.json")
    if command == "prepare":
        prepare(parents, output, plan)
    elif command == "verify":
        arm, seed, step = args
        ledger = tail_ledger(parents, output, plan, arm, int(seed), int(step))
        print(f"{arm}-s{seed} tail {step}: {ledger['train_flops']:.0f} FLOPs")
    elif command == "collect":
        collect(parents, output, plan)
    else:
        raise SystemExit(f"Unknown action: {command}")
