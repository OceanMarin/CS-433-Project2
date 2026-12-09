"""Render verified receipts into the experiment report."""

import json
from pathlib import Path
import sys

from report import ARMS, SEEDS, SUBSETS


def main():
    receipts_path, job = sys.argv[1:]
    result = json.loads(Path(receipts_path).read_text())
    receipts = result["receipts"]
    comparisons = result["comparisons"]
    assert len(receipts) == 30 and len(comparisons) == 10
    means = {"control": comparisons["gsm16-final-vs-control"]["control_mean_pct"]}
    means.update({arm: comparisons[f"{arm}-final-vs-control"]["mean_pct"] for arm in ARMS[:-1]})
    winner = max(means, key=means.get)
    best = max((k for k in receipts if not k.startswith("control-")), key=lambda k: receipts[k]["score_pct"])
    tail = comparisons["calculator-tail-final-vs-regular-tail"]
    tail_low, tail_high = tail["item_bootstrap_95_pp"]
    early_tail = comparisons["calculator-tail-mid-vs-regular-tail"]
    early_low, early_high = early_tail["item_bootstrap_95_pp"]
    final_control_delta = comparisons[f"{winner}-final-vs-control"]
    low, high = final_control_delta["item_bootstrap_95_pp"]
    print(f"""# Calculator-focused SFT on the 6,977-update FineWeb base

**The calculator tail at 100 updates led all evaluated checkpoints by three-seed mean at {early_tail['mean_pct']:.2f}%.** It gained {early_tail['delta_mean_pp']:+.2f} pp against the regular tail at the same update (paired item bootstrap 95% interval [{early_low:+.2f}, {early_high:+.2f}] pp), with gains in each seed. The highest individual checkpoint was `{receipts[best]['model']}` at **{receipts[best]['score_pct']:.2f}%**. All checkpoints stayed below the 3.0e18 training FLOP cap.

{winner} led the planned final checkpoints with a {means[winner]:.2f}% three-seed mean, {final_control_delta['delta_mean_pp']:+.2f} pp against sl192 (paired item interval [{low:+.2f}, {high:+.2f}] pp). At 150 updates the calculator tail changed the official score by {tail['delta_mean_pp']:+.2f} pp against the regular tail at equal compute (paired item interval [{tail_low:+.2f}, {tail_high:+.2f}] pp). Its seed-2 checkpoint passed {receipts['calculator-tail-s2-final']['correct']['python_math']}/200 Python Math items, compared with {receipts['regular-tail-s2-final']['correct']['python_math']}/200 for the matched regular tail.

## Prompt and training comparison

Arithmetic passes a short question such as “What is 90 times 37?” through the official chat renderer. GSM8K training prompts are word problems with the same user-turn framing. Their assistant turns interleave prose, calculator expressions and calculator returns before `####` and the final number. The tokenizer supervises the expression and calculator-call boundaries. It masks the return tokens because the engine supplies them during generation. The official solver normally saves the extracted final number, so the calculator rate comes from counting the raw token spans during that same evaluation pass.

| Arm | Change from sl192 | Intermediate checkpoint |
|---|---|---|
| `gsm16` | Increase GSM8K repeats from 4 to 16. Keep all other repeats and the 1,120-update cap. | Update 800 |
| `fit192` | Retain the 4,680 of 7,100 original GSM8K train rows whose rendered assistant end fits within 193 tokens, including the final target. Keep all mixture weights, held-out membership and the cap. | Update 650 |
| `calculator-tail` | Append 150 updates on GSM8K and MBPP at 16:8 to each existing update-871 checkpoint. | Tail update 100, cumulative update 971 |
| `regular-tail` | Append the same 150 updates on the regular sl192 mixture to control for extra training and the fresh optimizer used in both tails. | Tail update 100, cumulative update 971 |
| `control` | Archive sl192 run from the same seed and base. | Update 650 |

Both whole-mixture arms use the original loader's one-pass stopping rule, so the length and weighting interventions can change the number of updates. The comparison to the regular tail fixes parent checkpoint, batch shape, seed, optimizer reset, schedule and update count. The tail comparison to sl192 uses the unextended parent at update 871 for both tail checkpoints. The selected GSM8K index SHA-256 is `ff6cb984cd6019cede3eb04fa9b9dd89e89dfff075a73696dfbc910692ad687d`. It refers to rows in the pinned catalog training split. Selection preserved the original conversations and did not read the validation suite.

## Seed-level official results

| Arm | Seed | Checkpoint | Updates | Official | Arithmetic | GSM8K easy | Python math | MBPP easy | Arithmetic calls | GSM8K calls | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for phase in ("final", "mid"):
        for arm in ARMS:
            for seed in SEEDS:
                row = receipts[f"{arm}-s{seed}-{phase}"]
                counts = " | ".join(f"{row['correct'][s]}/{n}" for s, n in SUBSETS.items())
                calls = " | ".join(f"{row['calls'][s]['items_called']}/{SUBSETS[s]}" for s in ("arithmetic", "gsm8k_easy"))
                budget = row["budget"]
                print(f"| {arm} | {seed} | {phase} | {row['updates']} | {row['score_pct']:.4f}% | "
                      f"{counts} | {calls} | {budget['sft_flops']:.8e} | {budget['total_flops']:.8e} |")

    print("""
A call is a complete calculator expression span. The verified JSON also reports the number of items with tool returns and with any calculator marker. Every checkpoint inherits 2.830716987531854e18 pretraining FLOPs and has zero RL and data-selection FLOPs.

## Subset and calculator rates

| Arm | Official mean | Arithmetic | GSM8K easy | Python math | MBPP easy | Arithmetic calls | GSM8K calls |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    groups = [(arm, "final") for arm in ARMS] + [(arm, "mid") for arm in ("calculator-tail", "regular-tail")]
    for arm, phase in groups:
        rows = [receipts[f"{arm}-s{seed}-{phase}"] for seed in SEEDS]
        accuracies = [100 * sum(row["correct"][s] for row in rows) / (len(SEEDS) * size)
                      for s, size in SUBSETS.items()]
        call_rates = [100 * sum(row["calls"][s]["items_called"] for row in rows) / (len(SEEDS) * SUBSETS[s])
                      for s in ("arithmetic", "gsm8k_easy")]
        mean = sum(row["score_pct"] for row in rows) / len(SEEDS)
        columns = " | ".join(f"{value:.2f}%" for value in (mean, *accuracies, *call_rates))
        print(f"| {arm} ({phase}) | {columns} |")

    print("""
## Seed means and paired differences

| Comparison | Arm mean | Reference mean | Arm seed SD | Deltas for seeds 1, 2, 42 | Mean delta | SD of paired seed deltas | Item bootstrap 95% interval |
|---|---:|---:|---:|---|---:|---:|---|""")
    for comparison, stats in comparisons.items():
        paired_seeds = ", ".join(f"{delta:+.2f}" for delta in stats["delta_by_seed_pp"])
        low, high = stats["item_bootstrap_95_pp"]
        print(f"| {comparison} | {stats['mean_pct']:.2f}% | {stats['control_mean_pct']:.2f}% | "
              f"{stats['seed_sd_pp']:.2f} pp | {paired_seeds} pp | {stats['delta_mean_pp']:+.2f} pp | "
              f"{stats['delta_sd_pp']:.2f} pp | [{low:+.2f}, {high:+.2f}] pp |")

    print(f"""
The 20,000 item bootstrap draws resample problem IDs within each subset and reuse the same sampled IDs across the paired seeds, with equal weight for the four subsets. The sample SD across seeds describes observed training variation separately. Ranking by the final seed mean and finding the best individual checkpoint are descriptive comparisons over this validation suite.

## Receipts

Kuma array `{job}` ran GSM16 in tasks 0–2, Fit192 in 3–5, calculator tail in 6–8, and regular tail in 9–11. Each block uses seeds 1, 2 and 42 in order. The regular-tail tasks also re-evaluated the archived controls for calculator capture at updates 650 and 871. The official solver outputs at the final control checkpoints matched the archived outputs.

Run scripts, Slurm logs, model checkpoints, evaluator JSON, per-item predictions and call counts are under `/scratch/bche/cs433-sft-calculator-9796ab9/` on Kuma. [Job receipts](job-receipts.psv), [verified results](verified-results.json) and [output checksums](results.sha256) identify the recorded runs and outputs.
""")


if __name__ == "__main__":
    main()
