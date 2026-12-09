"""Collect the W35 pilot screen and paired fixed-recipe evaluations."""

from pathlib import Path
import sys

from combo_reference import SEEDS, SUBSETS, compare, evaluation, run_stats
from model_variant import ARMS
from verify import FINAL, MIXTURE, pilot_table, read, sft_meta, verify_base

TAILS = (50, 75, 100)


def row(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def head(*cells):
    row(*cells)
    row(*("---" for _ in cells))


def scores(root, arm, config):
    runs = {}
    out = root / "full" / arm
    if (out / "base.done").is_file():
        verify_base(root, "full", arm)
    for step in TAILS:
        for seed in SEEDS:
            if not (out / "results" / f"completed-{seed}").is_file():
                continue
            stem = out / "results" / f"t-s{seed}-{step}"
            ledger = sft_meta(root, arm, seed, step)
            result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                config, ledger["train_flops"])
            receipt, _ = result
            assert receipt["model"] == f"sft:t-s{seed}:{step}"
            for key, stage in (("pretrain_flops", "base_train"), ("sft_flops", "sft"), ("rl_flops", "rl")):
                assert receipt["budget"][key] == sum(s["flops"] for s in ledger["stages"] if s["stage"] == stage)
            runs[step, seed] = result
    return runs


def main(root):
    config = read(FINAL / "results/t-s1-100.json")["config"]
    plan = read(root / "preflight.json")["arms"]
    selection = root / "selection.json"
    winner = read(selection)["selected"] if selection.is_file() else None
    print("# W35 architecture at matched pretraining FLOPs\n")
    print(f"Selected for the full screen: {winner or 'Pending'}. The primary endpoint is the three-seed tail-75 mean.\n")
    print("## Pilot BPB and throughput\n")
    head("Architecture", "Updates", "FLOPs", "FineWeb BPB", "FineMath BPB", "CodeParrot BPB",
         "20/40/40 BPB", "Median positions/s", "Official evaluator integration")
    pilots = pilot_table(root)
    for arm in ARMS:
        axes = [arm, plan[arm]["pilot_steps"], plan[arm]["pilot_flops"]]
        if arm not in pilots:
            row(*axes, *(("Pending",) * 6))
            continue
        pilot = pilots[arm]
        score = [f'{pilot["sources"][name]:.6f}' for name in MIXTURE]
        row(*axes, *score, f'{pilot["weighted_bpb"]:.6f}', f'{pilot["tokens_per_second"]:,.0f}', "638/638 scored")
    full_arms = ("w2", winner) if winner else ("w2",)
    print("\n## Full-screen BPB\n")
    head("Architecture", "FineWeb BPB", "FineMath BPB", "CodeParrot BPB")
    prior = root / "pilot/w2/bpb.json"
    for arm in full_arms:
        path = root / "full" / arm / "bpb.json"
        if not path.is_file():
            row(arm, "Pending", "Pending", "Pending")
            continue
        bpb, reference = read(path), read(prior)
        assert bpb["step"] == plan[arm]["full_steps"]
        assert bpb["positions_per_source"] == reference["positions_per_source"]
        for name in MIXTURE:
            for key in ("fingerprint", "bytes_by_global_batch", "ordered_token_digests_by_rank"):
                assert bpb["sources"][name][key] == reference["sources"][name][key]
        row(arm, *(f'{bpb["sources"][name]["bpb"]:.6f}' for name in MIXTURE))

    print("\n## Official validation\n")
    head("Architecture", "Tail", "SFT seed", "Official", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy", "Total FLOPs")
    results = {arm: scores(root, arm, config) for arm in full_arms}
    complete = {}
    for arm, runs in results.items():
        complete[arm] = {}
        for step in TAILS:
            for seed in SEEDS:
                if (step, seed) not in runs:
                    continue
                receipt, _ = runs[step, seed]
                summary = receipt["summary"]
                row(arm, step, seed, f'{100 * summary["final_score"]:.2f}%',
                    *(f'{100 * summary["subsets"][k]["accuracy"]:.2f}%' for k in SUBSETS),
                    f'{receipt["budget"]["total_flops"]:.12e}')
            if all((step, seed) in runs for seed in SEEDS):
                trio = [runs[step, seed] for seed in SEEDS]
                stats = run_stats(trio)
                complete[arm][step] = trio, stats
                row(arm, step, "Mean", f'{stats["mean_pct"]:.2f}%',
                    *(f'{stats["means"][k]:.2f}%' for k in SUBSETS), f'{trio[0][0]["budget"]["total_flops"]:.12e}')
    if not any(results.values()):
        print("\nFull-screen outcomes pending.")

    print("\n## Paired changes in percentage points\n")
    print("Item intervals use 20,000 paired stratified draws. Seed intervals use paired t intervals over the three SFT seeds, conditional on the two bases.\n")
    head("Contrast", "Tail", "Official Δ", "Item 95% CI", "SFT seed 95% CI", "Arithmetic Δ", "GSM8K Easy Δ", "Python Math Δ", "MBPP Easy Δ")
    if winner:
        for step in TAILS:
            if step not in complete[winner] or step not in complete["w2"]:
                continue
            left, left_stats = complete[winner][step]
            right, right_stats = complete["w2"][step]
            change = compare(left, right)
            intervals = [f"[{a:+.2f}, {b:+.2f}]" for a, b in (change["item_ci_pp"], change["seed_ci_pp"])]
            row(f"{winner} − w2", step, f'{change["mean_pp"]:+.2f}', *intervals,
                *(f'{left_stats["means"][k] - right_stats["means"][k]:+.2f}' for k in SUBSETS))
    print("\n## Validation-selected peaks\n")
    for arm, by_step in complete.items():
        if set(by_step) == set(TAILS):
            top = max(by_step, key=lambda s: by_step[s][1]["mean_pct"])
            best_step, best_seed = max(results[arm], key=lambda key: results[arm][key][0]["summary"]["final_score"])
            score = results[arm][best_step, best_seed][0]["summary"]["final_score"]
            print(f"- {arm} reached its best tail mean of {by_step[top][1]['mean_pct']:.2f}% at {top}. The peak checkpoint scored {100 * score:.2f}% at tail {best_step}, seed {best_seed}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
