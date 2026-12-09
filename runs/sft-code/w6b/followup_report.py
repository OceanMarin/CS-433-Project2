"""Verify the matched-step runs and render the W6b section of the results."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

from report import CONTROL_MIXTURE, SEEDS, SUBSETS, comparison, read, receipt, score_table


T95_DF2 = 4.302652729696142
SEED_INTERVAL_SCALE = T95_DF2 / np.sqrt(3)
CATEGORIES = (
    "correct", "syntax/empty", "wrong/missing entry point", "logic/assertion",
    "other runtime error", "runtime resource limit", "cap with incomplete code", "non-reproduced test failure",
)


def contrasts(records, comparisons):
    out = [
        "| Comparison | Subset | Delta (pp) | Item 95% interval | Seed SD (pp) | Paired seed 95% interval |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for left, right in comparisons:
        _, _, deltas, intervals, subset_means, subset_sds = comparison(
            [records[left, s] for s in SEEDS], [records[right, s] for s in SEEDS]
        )
        stats = [("official", deltas.mean(), deltas.std(ddof=1))]
        stats.extend((subset, subset_means[subset], subset_sds[subset]) for subset in SUBSETS)
        for label, mean, sd in stats:
            low, high = intervals[label]
            width = sd * SEED_INTERVAL_SCALE
            out.append(
                f"| {left} − {right} | {label} | {mean:+.3f} | [{low:+.3f}, {high:+.3f}] | "
                f"{sd:.3f} | [{mean - width:+.3f}, {mean + width:+.3f}] |"
            )
    return out


def diagnostic_rows(root, final):
    rows, transitions = {}, {}
    for arm in ("control-939", "magicoder-64", "magicoder-broad"):
        for seed in SEEDS:
            tag = f"{arm}-s{seed}"
            audit_path = root / "results" / f"{tag}.audit.json"
            audit = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
            assert audit["output_disagreements_vs_archive"] == []
            result = read(root / "results" / f"{tag}.diagnostics.json")
            mbpp = {r["id"]: r for r in result["rows"] if r["subset"] == "mbpp_easy"}
            expected = final[arm, seed]["items"]["code/mbpp_easy"]
            assert {k: r["correct"] for k, r in mbpp.items()} == expected
            counts = Counter(r["category"] for r in mbpp.values())
            caps = sum(r["truncated"] for r in mbpp.values())
            assert set(counts) <= set(CATEGORIES)
            rows[arm, seed] = counts, caps
            transitions[arm, seed] = {k: r["category"] for k, r in mbpp.items()}
    out = [
        "| Arm | Seed | Pass | Syntax/empty | Entry point | Logic | Other runtime | Resource limit | Incomplete at cap | Other | At cap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (arm, seed), (counts, caps) in rows.items():
        values = " | ".join(str(counts[cat]) for cat in CATEGORIES)
        out.append(f"| {arm} | {seed} | {values} | {caps} |")
    out += ["", "| Arm vs control-939 | Failed → passed by original category | Passed → failed by new category |",
            "|---|---|---|"]
    for arm in ("magicoder-64", "magicoder-broad"):
        gained, lost = Counter(), Counter()
        for seed in SEEDS:
            variant = transitions[arm, seed]
            reference = transitions["control-939", seed]
            for key, before in reference.items():
                after = variant[key]
                if before != "correct" and after == "correct":
                    gained[before] += 1
                if before == "correct" and after != "correct":
                    lost[after] += 1
        display = lambda counts: ", ".join(f"{name} {count}" for name, count in sorted(counts.items())) or "0"
        out.append(f"| {arm} | {display(gained)} | {display(lost)} |")
    return out


def build(root, previous, base):
    dose = read(root / "dose.json")
    parent, = read(base / "meta_006977.json")["compute_ledger"]["stages"]
    manifests = {p.parent.name: read(p) for p in (root / "nanochat/data/sft").glob("*/manifest.json")}
    fingerprints = {name: m["fingerprint"] for name, m in manifests.items()}
    broad = manifests["magicoder_broad"]
    assert dose["broad"]["rows"] == broad["counts"]["train"] > dose["strict"]["rows"]
    assert dose["broad_selected_targets"] >= dose["strict_64_targets"]
    assert broad["spec"] == read(root / "runner/data.json")["sft"]["magicoder_broad"]
    assert broad["decontamination"]["suites"] == manifests["magicoder_code"]["decontamination"]["suites"]
    source_path = root / "nanochat/data/sft"
    prior_rows = set((source_path / "magicoder_code/train.jsonl").read_bytes().splitlines())
    broad_rows = set((source_path / "magicoder_broad/train.jsonl").read_bytes().splitlines())
    new_rows = len(broad_rows - prior_rows)
    overlap = len(broad_rows & prior_rows)
    archive = Path("/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9")
    control_job = (root / "control-job-id").read_text().strip()
    broad_job = (root / "broad-job-id").read_text().strip()
    prep = (root / "prep-job-id").read_text().strip()
    with (root / "job-receipts.psv").open() as handle:
        statuses = {r["JobID"]: (r["State"], r["ExitCode"]) for r in csv.DictReader(handle, delimiter="|")}
    assert statuses[prep] == ("COMPLETED", "0:0")
    final, mid, jobs = {}, {}, {}
    for arm, job, source, mix in (
        ("control-939", control_job, root, CONTROL_MIXTURE),
        ("magicoder-64", "5229724", previous, CONTROL_MIXTURE + ",magicoder_code:64"),
        ("magicoder-broad", broad_job, root, CONTROL_MIXTURE + f",magicoder_broad:{dose['broad_epochs']}"),
    ):
        for index, seed in enumerate(SEEDS):
            tag = f"{arm}-s{seed}"
            task = index + 3 if source == previous else index
            jobs[arm, seed] = f"{job}_{task}"
            if source == root:
                assert statuses[jobs[arm, seed]] == ("COMPLETED", "0:0")
            checkpoint = source / "nanochat/chatsft_checkpoints" / tag
            for stage, records, step in (("final", final, 939), ("mid", mid, 700)):
                label = source / "results" / f"{tag}-{stage}"
                evaluation = label.with_suffix(".json")
                assert read(evaluation)["model"] == f"sft:{tag}:{step}"
                if source == root:
                    assert read(checkpoint / f"meta_{step:06d}.json")["user_config"]["fixed_steps"] == 939
                records[arm, seed] = receipt(
                    evaluation, label.with_suffix(".predictions.jsonl"), checkpoint, step,
                    mix, seed, parent, fingerprints,
                )
    for index, seed in enumerate(SEEDS):
        tag = f"seed-{seed}"
        label = tag if seed != 42 else "seed-42-step-871"
        source = archive / "nanochat/results"
        final["control-871", seed] = receipt(
            source / f"{label}.json", source / f"{label}_outputs.jsonl",
            archive / "nanochat/chatsft_checkpoints" / tag, 871, CONTROL_MIXTURE, seed, parent, fingerprints,
        )
        jobs["control-871", seed] = f"5229385_{index}"

    matched = ("control-939", "magicoder-64", "magicoder-broad")
    means = {arm: np.mean([final[arm, seed]["official_pct"] for seed in SEEDS]) for arm in matched}
    winner = max(means, key=means.get)
    diagnostics = diagnostic_rows(root, final)
    counts = broad["counts"]
    original_control = np.mean([final["control-871", seed]["official_pct"] for seed in SEEDS])
    additional_updates = means["control-939"] - original_control
    strict_gain = means["magicoder-64"] - means["control-939"]
    broad_by_seed = [final["magicoder-broad", s]["official_pct"] - final["control-939", s]["official_pct"]
                     for s in SEEDS]
    pass_counts = {arm: sum(sum(final[arm, s]["items"]["code/mbpp_easy"].values()) for s in SEEDS)
                   for arm in matched}
    comparisons = [
        ("control-939", "control-871"), ("magicoder-64", "control-939"),
        ("magicoder-broad", "control-939"), ("magicoder-broad", "magicoder-64"),
    ]
    return "\n".join([
        "## W6b step-matched comparison and MBPP diagnostics", "",
        f"**{winner} led the 939-update comparison at {means[winner]:.2f}% mean official validation score**. "
        f"The original Magicoder-64 scored {means['magicoder-64']:.2f}%, the broader selection "
        f"{means['magicoder-broad']:.2f}% and the step-matched sl192 control {means['control-939']:.2f}%.", "",
        f"The extended control gained {additional_updates:+.2f} points versus the archived 871-update control. "
        f"At equal compute, Magicoder-64 retained a {strict_gain:+.2f} point mean gain. "
        f"The broad arm's paired gains ranged from {min(broad_by_seed):+.2f} to {max(broad_by_seed):+.2f} "
        "points across the three seeds. "
        f"On MBPP Easy the matched control passed {pass_counts['control-939']}/273 seed-item trials. "
        f"Magicoder-64 passed {pass_counts['magicoder-64']}/273 and the broad arm "
        f"passed {pass_counts['magicoder-broad']}/273.", "",
        "The two new arms use the frozen full-budget base, fresh optimizer, sl192 batches and seeds 1, 2 and 42. "
        "The private trainer stops at update 939 and keeps the original 1,120-update learning-rate horizon. "
        "The control continues through the loader's existing wraparound after its ordinary one-pass stop. "
        "The broad arm adds only the new source to the sl192 mixture. All matched comparisons use 98,304 "
        "positions per update. Update 700 is the prespecified intermediate comparison.", "",
        "The 871-update scores come from the archived sl192 runs. The new control and archive showed small "
        "differences in the printed training loss starting at update 2 in all three seeds. "
        "The 871-to-939 comparison therefore includes replay variation.", "",
        f"Data build `{prep}` read {counts['raw']:,} Python catalog rows, filtered {counts['filtered']:,}, "
        f"removed {counts['duplicates']:,} duplicates and {counts['contaminated']:,} validation overlaps, "
        f"and wrote {counts['train']:,} train and {counts['val']:,} held-out rows. "
        "The filter requires a top-level Python function in a parsable code block, a complete original render "
        "within 385 tokens, and ≥16 assistant targets at sl192 for cropped rows. "
        f"The broad training set contains {overlap:,} rows shared with the strict selection and {new_rows:,} "
        "additional rows. Conversations are unchanged and training still uses sl192. "
        "Selection declares zero data FLOPs.", "",
        f"The broad weight `{dose['broad_epochs']}` selects {dose['broad_selected_rows']:,} row instances with "
        f"{dose['broad_selected_targets']:,} pre-packing assistant targets at sl192. The selected Magicoder-64 "
        f"mixture has {dose['strict_64_targets']:,} corresponding targets over 34,752 repeated row instances. "
        "Counts include assistant prose and end tokens where visible. They describe the selected mixture before "
        "packing and stopping at 939 updates.", "",
        "### Final checkpoints", "", *score_table(final, jobs), "",
        "The item interval is a paired stratified bootstrap over shared validation items, conditional on the three "
        "trained seeds. The paired seed interval is a t interval over three seed-paired score changes, with two "
        "degrees of freedom. Every contrast uses the same seeds and reports percentage-point changes.", "",
        *contrasts(final, comparisons), "",
        "### Intermediate checkpoints", "", *score_table(mid, jobs), "",
        *contrasts(mid, comparisons[1:]), "",
        "### MBPP Easy failures", "",
        "The existing failure audit reran all nine matched arm-seed combinations through the official full-suite decoding "
        "configuration. Every regenerated output matched its archived official output. Failure categories are "
        "exclusive. The final cap column counts all completions that reached the limit. The transition table "
        "aggregates 91 matched item pairs per seed.", "",
        *diagnostics, "",
        f"Control Slurm array `{control_job}`, broad Slurm array `{broad_job}`. The raw captures, "
        f"official item predictions, ledgers, input checksums and job receipts are under `{root}`.", "",
    ])


if __name__ == "__main__":
    print(build(*map(Path, sys.argv[1:])))
