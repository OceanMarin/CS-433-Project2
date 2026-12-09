"""Generate the W5b appendix from verified data."""

import json
from pathlib import Path
from statistics import mean
import sys


SUBSETS = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}


def main():
    root = Path(sys.argv[1])
    verified = json.loads((root / "verified-results.json").read_text())
    preflight = json.loads((root / "preflight.json").read_text())
    groups = verified["groups"]
    comparisons = verified["comparisons"]
    sweep = verified["sweep_arm"]
    original = groups["calculator-tail-100"]["mean"]
    keys = [key for key in groups if key.startswith("sweep-")]
    late = [key for key in keys if int(key.rsplit("-", 1)[1]) >= 100]
    best = max(keys, key=lambda key: groups[key]["mean"])
    best_step = best.rsplit("-", 1)[1]
    late_values = [groups[key]["mean"] for key in late]
    compare = comparisons[f"{best}-vs-calculator-tail-100"]
    lo, hi = compare["item_ci"]
    shares = preflight["tinygsm_share"]
    lower_lr = verified["screen_stability"]["lower-lr"]
    lr_scores = [groups[f"screen-lower-lr-{step}"]["mean"] for step in (100, 125, 150)]
    lr_delta = comparisons["screen-lower-lr-100-vs-calculator-tail-100"]
    lr_lo, lr_hi = lr_delta["item_ci"]
    lr_python = [100 * mean(verified["runs"][label]["correct"].get("python_math", 0)
                            for label in groups[f"screen-lower-lr-{step}"]["runs"]) / 200
                 for step in (100, 125, 150)]
    baseline_calls = [verified["runs"][label]["arithmetic"] for label in groups["calculator-tail-100"]["runs"]]
    failures = sum(row["failed_called"] for row in baseline_calls)
    wrong = sum(row["no_correct_return"] for row in baseline_calls)
    overwritten = sum(row["later_return_selected"] for row in baseline_calls)
    print(f"""## W5b — TinyGSM retention and lower learning rate

**Preferred recipe for official score with Python Math retention: `gsm8k:16,mbpp:8`, initial LR fraction 0.4, and the 150-update LR horizon.** It had the highest late-checkpoint average among the screened recipes. The three-seed official means were **{lr_scores[0]:.2f}%, {lr_scores[1]:.2f}%, and {lr_scores[2]:.2f}%** at updates 100, 125, and 150, averaging **{lower_lr['mean']:.2f}%**. Python Math stayed between **{min(lr_python):.2f}% and {max(lr_python):.2f}%**. At the preexisting update-100 comparison, the score gained {lr_delta['delta_mean']:+.2f} pp against the original calculator tail (paired item bootstrap 95% interval [{lr_lo:+.2f}, {lr_hi:+.2f}] pp).

The **{sweep}** recipe was selected for the horizon sweep by averaging the screen's three-seed means at updates 100, 125, and 150 among the two TinyGSM mixtures. In the 200-update sweep it peaked at update {best_step} with **{groups[best]['mean']:.2f}%**, versus {original:.2f}% for the original 100-update calculator tail ({compare['delta_mean']:+.2f} pp, paired item 95% interval [{lo:+.2f}, {hi:+.2f}] pp). From updates 100 through 200, its checkpoint means averaged **{mean(late_values):.2f}%** and ranged from **{min(late_values):.2f}% to {max(late_values):.2f}%**. Those points share the same training trajectory within each seed.

Of the original update-100 calculator tail's {failures} arithmetic failures with a completed call, {wrong} had no correct tool return and {overwritten} selected a later wrong tool return after obtaining the correct value. The three screened alternatives each selected a later wrong return more often at matched update 100. Lower LR and TinyGSM 17% reduced failures where the calculator never returned the correct value.

Each screen run started from the corresponding sl192 update-871 checkpoint and used the W5 tail's 150-update LR horizon, fresh optimizer, 192-token context, and 98,304 positions per update. The two mixture arms added the first 8% or 17% of the original TinyGSM training split to `gsm8k:16,mbpp:8`. They represented **{100 * shares['24000']:.2f}%** and **{100 * shares['51000']:.2f}%** of supervised mask positions in the full rendered mixtures, before packing and the update cap. The LR arm used the same GSM8K+MBPP mixture and reduced the initial LR fraction from 0.8 to 0.4.

The sweep used a fresh run from the same parent with a 200-update LR horizon. The schedule starts warmdown halfway through its horizon, at update 75 in the screen or 100 in the sweep. The screen comparisons at update 100 match both update count and LR horizon. The sweep comparisons use the archived 150-update references, so horizon and mixture can both contribute to the differences.

### Late-checkpoint spread in the 150-update screen

| Recipe | Mean across 100, 125, 150 | Min | Max |
|---|---:|---:|---:|""")
    for arm, row in verified["screen_stability"].items():
        print(f"| {arm} | {row['mean']:.2f}% | {row['min']:.2f}% | {row['max']:.2f}% |")

    print("""
### Official validation by checkpoint

The score and each subset accuracy are means over seeds 1, 2, and 42. Calls are the proportion of math items with at least one complete calculator call. The ledger reports cumulative SFT FLOPs including the initial 871 updates.

| Checkpoint | Official by seed | Mean | Seed SD | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic calls | GSM8K calls | SFT FLOPs | Total FLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for key, group in groups.items():
        rows = [verified["runs"][label] for label in group["runs"]]
        by_seed = " / ".join(f"{row['score']:.2f}%" for row in rows)
        subsets = " | ".join(f"{100 * mean(r['correct'].get(s, 0) for r in rows) / n:.2f}%" for s, n in SUBSETS.items())
        calls = 100 * mean(row["arithmetic"].get("called", 0) for row in rows) / 200
        gsm = 100 * mean(row["gsm8k_called"] for row in rows) / 147
        budget = rows[0]["budget"]
        print(f"| {key} | {by_seed} | {group['mean']:.2f}% | {group['seed_sd']:.2f} pp | {subsets} | "
              f"{calls:.2f}% | {gsm:.2f}% | {budget['sft_flops']:.8e} | {budget['total_flops']:.8e} |")

    print("""
### Arithmetic failures with completed calls

Counts pool 600 arithmetic evaluations per row. A later return was marked as selected when an earlier return matched the reference, the final calculator return did not, and the extracted answer matched that final return. The other columns separate call failures where no tool return matched the reference from failures where the correct return was lost through other behavior.

| Checkpoint | Failures with calls | Later wrong return selected | No correct return | Correct return lost otherwise |
|---|---:|---:|---:|---:|""")
    for key, group in groups.items():
        rows = [verified["runs"][label]["arithmetic"] for label in group["runs"]]
        counts = " | ".join(str(sum(row.get(field, 0) for row in rows)) for field in
                            ("failed_called", "later_return_selected", "no_correct_return", "other_correct_return_lost"))
        print(f"| {key} | {counts} |")

    print("""
### Paired validation differences

Item bootstrap draws resample each of the four official subsets independently and pair the same sampled item IDs across seeds. The paired seed SD describes variation across training seeds.

| Comparison | Delta | Deltas by seed | Paired seed SD | Item bootstrap 95% interval |
|---|---:|---|---:|---|""")
    for key, row in comparisons.items():
        low, high = row["item_ci"]
        seeds = " / ".join(f"{delta:+.2f}" for delta in row["delta_by_seed"])
        print(f"| {key} | {row['delta_mean']:+.2f} pp | {seeds} pp | "
              f"{row['delta_seed_sd']:.2f} pp | [{low:+.2f}, {high:+.2f}] pp |")

    screen_job, sweep_job = ((root / f"{stage}-job-id").read_text().strip() for stage in ("screen", "sweep"))
    print(f"""
Kuma arrays `{screen_job}` and `{sweep_job}` recorded all runs under `{root}`. Per-seed subset counts, FLOPs and diagnostics are in [verified-results.json](followup/verified-results.json). The [screen](followup/screen-receipts.psv) and [sweep](followup/sweep-receipts.psv) receipts identify the training and evaluation jobs. Each control's re-evaluated outputs matched the corresponding archived W5 outputs.
""")


if __name__ == "__main__":
    main()
