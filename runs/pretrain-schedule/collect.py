"""Build the W11 results from official receipts and aligned validation items."""

import json
from pathlib import Path
import sys

from scripts.evaluate import OFFICIAL_CONFIG

# Reuse the audited Combo B result validation and paired interval definitions.
from report import SEEDS, SUBSETS, compare, evaluation, run_stats
from verify import SFT_POSITIONS, TAIL_MIX, equal, parent, read

TAIL_STEPS = (75, 100)
DISPLAY_SOURCES = {"fineweb": "FineWeb", "finemath_fullbudget": "FineMath",
                   "codeparrot_fullbudget": "CodeParrot"}


def checkpoint(root, results, seed, step, total, verify_anneal=False, lower_lr=False):
    tag = f"B-lr04-s{seed}" if lower_lr else f"B-s{seed}"
    stem = results / f"{tag}-{step}"
    receipt = stem.with_suffix(".json")
    if not receipt.is_file():
        return None
    parsed = evaluation(receipt, stem.with_suffix(".predictions.jsonl"), OFFICIAL_CONFIG, total)
    if verify_anneal:
        parent(root, f"double-s{seed}")
        checkpoint_dir = root / "nanochat/chatsft_checkpoints"
        parent_ledger = read(checkpoint_dir / f"double-s{seed}/meta_001742.json")["compute_ledger"]
        tail_meta = read(checkpoint_dir / tag / f"meta_{step:06d}.json")
        tail_ledger = tail_meta["compute_ledger"]
        assert tail_meta["user_config"]["init_lr_frac"] == (0.4 if lower_lr else 0.8)
        assert tail_meta["user_config"]["num_iterations"] == 150
        assert tail_ledger["stages"][:-1] == parent_ledger["stages"]
        tail = tail_ledger["stages"][-1]
        assert tail["tokens"] == step * SFT_POSITIONS and tail["mixture"] == TAIL_MIX
        assert tail["data"]["sft"] == {name: read(root / "preflight.json")["sft_sources"][name]
                                       for name in ("gsm8k", "mbpp", "tinygsm")}
        assert parsed[0]["model"] == f"sft:{tag}:{step}"
        equal(tail_ledger["train_flops"], total)
    return parsed


def bpb_table(root):
    files = [root / "results" / f"{arm}-bpb.json" for arm in ("anneal", "w2-d12")]
    results = [read(path) if path.is_file() else None for path in files]
    if all(result is not None for result in results):
        candidate, control = results
        for field in ("eval_positions_per_source", "batch_per_rank", "context", "steps", "fingerprints"):
            assert candidate[field] == control[field]
        for source in DISPLAY_SOURCES:
            for field in ("ordered_token_digests_by_rank", "bytes_by_global_batch"):
                assert candidate["sources"][source][field] == control["sources"][source][field]

    lines = ["## Base held-out bits per byte", "",
             "Each source uses 10,485,760 positions at length 1,024 over four ranks. "
             "A reported difference requires matching ordered-token hashes and byte totals.", "",
             "| Source | Anneal BPB | W2 constant BPB | Anneal − W2 |", "|---|---:|---:|---:|"]
    for source, label in DISPLAY_SOURCES.items():
        values = [r["sources"][source]["bpb"] if r else None for r in results]
        entries = [f"{v:.6f}" if v is not None else "Pending" for v in values]
        difference = f"{values[0] - values[1]:+.6f}" if all(v is not None for v in values) else "Pending"
        lines.append(f"| {label} | {' | '.join(entries)} | {difference} |")
    return lines


def exposure_table(root):
    boundaries = [root / f"boundary-rank{rank}.json" for rank in range(4)]
    finals = [root / f"final-rank{rank}.json" for rank in range(4)]
    if not all(path.is_file() for path in boundaries + finals):
        return []
    before = [read(path)["fetched_tokens"] for path in boundaries]
    after = [read(path)["fetched_tokens"] for path in finals]
    lines = ["## Source exposure", "",
             "| Source | BPE tokens fetched before warmdown | BPE tokens fetched during warmdown |",
             "|---|---:|---:|"]
    for source, label in DISPLAY_SOURCES.items():
        initial = sum(rank[source] for rank in before)
        final = sum(rank[source] for rank in after)
        lines.append(f"| {label} | {initial:,} | {final - initial:,} |")
    lines += ["", "Counts include BOS and tokens subsequently cropped by the packer. "
              "Documents buffered at the boundary can still be packed during warmdown."]
    return lines


def report(root, combo, w2, matched):
    plan = read(root / "preflight.json")
    pre_job = (root / "pretrain-job-id").read_text().strip()
    sft_job = (root / "sft-job-id").read_text().strip()
    retry_path = root / "sft-retry-job-id"
    retry_job = retry_path.read_text().strip() if retry_path.is_file() else None
    w2_job = (w2 / "train-job-id").read_text().strip()
    matched_job = (matched / "job-id").read_text().strip()
    totals = {step: plan["projected_combo_totals"][str(step)] for step in TAIL_STEPS}
    parent_flops = plan["parent_steps"] * SFT_POSITIONS * plan["flops_per_position"]
    lengths = plan["prompt_lengths"]
    lines = ["# Warmdown data annealing at full budget", "",
             "W11 uses the W2 d12 model and corpus. The first 5,233 updates sample 20/40/40 "
             "FineWeb/FineMath/CodeParrot. The final 1,744 updates sample 0/60/40, starting at the "
             "warmdown boundary. The source quotas reset at the transition and the corpus iterators "
             "and packing buffer continue. The packer can crop source documents, so the weights apply "
             "to fetched BPE tokens.", "",
             f"Kuma pretraining job `{pre_job}` used four L40S GPUs. Combo B "
             f"array `{retry_job or sft_job}` maps tasks 0, 1 and 2 to SFT seeds 1, 2 and 42. "
             f"The base uses seed 42. W2's constant 20/40/40 base is job `{w2_job}_0`. "
             f"The matched Combo B evaluation is array `{matched_job}`.", "",
             "## Context feasibility", "",
             f"The 638 released prompts use {lengths['min']}–{lengths['max']} tokens with the "
             f"fixed tokenizer and chat template. A 512-token model would cap generation at "
             f"{512 - lengths['max']}–{512 - lengths['min']} tokens for those prompts. "
             "The 512-context arm was skipped. The longest prompt and full official completion "
             f"allowance use {lengths['max'] + lengths['official_max_new_tokens']} positions.", "",
             "## Training ledger", "",
             "The comparison uses 6,977 pretraining updates of 524,288 positions and a 1,742-update "
             "double-pass parent at 98,304 positions per update. Each tail starts with a fresh optimizer "
             "and uses the unchanged Combo B mixture and 150-update LR schedule, stopping at 100. "
             "The additional lower-LR readout starts at 0.4 of the same base learning rates, "
             "uses the same parents and schedule horizon, and stops at 75. "
             "The table gives the FLOP totals checked against every completed checkpoint ledger.", "",
             "| Tail update | Pretraining FLOPs | Parent SFT FLOPs | Tail SFT FLOPs | Total FLOPs |",
             "|---|---:|---:|---:|---:|"]
    for step, total in totals.items():
        tail_flops = step * SFT_POSITIONS * plan["flops_per_position"]
        lines.append(f"| {step} | {plan['pretrain_flops']:.9e} | {parent_flops:.9e} | {tail_flops:.9e} | {total:.9e} |")
    lines += ["", "All planned stages charge zero RL and data-selection FLOPs.", "",
              "## Official validation scores", "",
              "| Base | Tail | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    arms = {"Anneal": root / "results", "Anneal LR 0.4": root / "results",
            "W2 constant": matched / "results", "FineWeb only": combo / "results"}
    runs = {}
    for arm, results in arms.items():
        lower_lr = arm == "Anneal LR 0.4"
        for step in (75,) if lower_lr else TAIL_STEPS:
            group = []
            for seed in SEEDS:
                record = checkpoint(root, results, seed, step, totals[step], arm.startswith("Anneal"), lower_lr)
                if record is None:
                    lines.append(f"| {arm} | {step} | {seed} | Pending | — | — | — | — |")
                    continue
                receipt, _ = record
                summary = receipt["summary"]
                fractions = []
                for subset in SUBSETS:
                    values = summary["subsets"][subset]
                    fractions.append(f"{round(values['accuracy'] * values['n'])}/{values['n']}")
                lines.append(f"| {arm} | {step} | {seed} | {summary['final_score']:.4%} | {' | '.join(fractions)} |")
                group.append(record)
            if len(group) == len(SEEDS):
                runs[arm, step] = group

    lines += ["", "| Base | Tail | Mean official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    summaries = {key: run_stats(group) for key, group in runs.items()}
    for (arm, step), stats in summaries.items():
        means = " | ".join(f"{stats['means'][subset]:.2f}%" for subset in SUBSETS)
        lines.append(f"| {arm} | {step} | {stats['mean_pct']:.2f}% | {means} |")
    lines += ["", "## Paired differences", "",
              "A matched W2 contrast measures the warmdown mixture change. The FineWeb-only reference "
              "also changes the mixture across the pretraining run. The lower-LR comparison against W2 "
              "changes the pretraining mixture and the tail initial LR. The lower-LR comparison against "
              "Anneal holds the parent fixed. The item interval resamples IDs within "
              "each subset with the same draw across seeds. The paired t interval uses three SFT seeds "
              "and keeps validation items fixed. Neither interval measures pretraining-seed variance.", "",
              "| Base | Reference | Tail | Mean delta (pp) | Paired item 95% CI | Paired SFT seed 95% CI |",
              "|---|---|---:|---:|---:|---:|"]
    comparisons = [("Anneal", reference, step) for reference in ("W2 constant", "FineWeb only") for step in TAIL_STEPS]
    comparisons += [("Anneal LR 0.4", reference, 75) for reference in ("W2 constant", "Anneal")]
    for arm, reference, step in comparisons:
        left, right = runs.get((arm, step)), runs.get((reference, step))
        if not (left and right):
            lines.append(f"| {arm} | {reference} | {step} | Pending | — | — |")
            continue
        contrast = compare(left, right)
        item = ", ".join(f"{x:+.2f}" for x in contrast["item_ci_pp"])
        seed = ", ".join(f"{x:+.2f}" for x in contrast["seed_ci_pp"])
        lines.append(f"| {arm} | {reference} | {step} | {contrast['mean_pp']:+.2f} | [{item}] | [{seed}] |")
    if all(key in summaries for key in (("Anneal", 75), ("Anneal", 100), ("W2 constant", 75),
                                       ("W2 constant", 100), ("Anneal LR 0.4", 75))):
        anneal = [summaries["Anneal", step]["mean_pct"] for step in TAIL_STEPS]
        matched_mean = [summaries["W2 constant", step]["mean_pct"] for step in TAIL_STEPS]
        lower = summaries["Anneal LR 0.4", 75]["mean_pct"]
        anneal_subsets = summaries["Anneal", 75]["means"]
        matched_subsets = summaries["W2 constant", 75]["means"]
        arithmetic = anneal_subsets["math/arithmetic"] - matched_subsets["math/arithmetic"]
        python_math = anneal_subsets["code/python_math"] - matched_subsets["code/python_math"]
        lines[2:2] = [
            f"With fixed Combo B, annealing averaged **{anneal[0]:.2f}% at tail 75** and "
            f"**{anneal[1]:.2f}% at tail 100**, compared with {matched_mean[0]:.2f}% and "
            f"{matched_mean[1]:.2f}% for the constant W2 base. At tail 75, the changes in Arithmetic "
            f"and Python Math were {arithmetic:+.2f} and {python_math:+.2f} percentage points.",
            "",
            f"Reducing the tail initial LR fraction from 0.8 to 0.4 gave a **{lower:.2f}%** mean "
            "at tail 75 on the same annealed parents. Each base arm used one pretraining seed.",
            "",
        ]
    first_attempt = root / "first-sft-receipts.psv"
    if first_attempt.is_file():
        lines += ["", f"The initial SFT array `{sft_job}` exited during argument parsing. "
                  "Both corrected launcher commands "
                  "passed their trainer help checks. The first attempt produced no checkpoints and consumed "
                  "zero training FLOPs. Kuma refused to requeue that failed array. Its scheduler records "
                  "are in `first-sft-receipts.psv`."]
    lines += ["", *bpb_table(root), "", *exposure_table(root), "",
              f"Checkpoints, predictions, and aligned BPB receipts are under `{root}` on Kuma.", "",
              "## Scheduler receipts", "", "```text",
              (root / "job-receipts.psv").read_text().strip(), "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    root, combo, w2, matched = map(Path, sys.argv[1:])
    text = report(root, combo, w2, matched)
    (root / "RESULTS.md").write_text(text, encoding="utf-8")
