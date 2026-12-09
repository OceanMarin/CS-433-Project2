"""Report verified official scores and paired comparisons on the four validation subsets."""

from pathlib import Path
import sys

import numpy as np

from verify import PARENTS, SUBSETS, predictions, read


RANKING = {
    "pre2394": "FineWeb (2,394 updates)",
    "cd25": "20/40/40, cooldown 0.25",
    "fw60fm40-lr002": "60/40/0, pretraining matrix LR 0.02",
    "fw60fm40-lr001": "60/40/0, pretraining matrix LR 0.01",
    "fineweb": "FineWeb (2,457 updates)",
}


def paired(left, right, rng):
    assert left.keys() == right.keys()
    draws = np.zeros(20_000)
    observed = 0.0
    for subset, size in SUBSETS.items():
        differences = np.array([int(left[key]) - int(right[key]) for key in left if key[1] == subset])
        assert len(differences) == size
        frequencies = np.bincount(differences + 1, minlength=3) / size
        counts = rng.multinomial(size, frequencies, size=len(draws))
        draws += (counts[:, 2] - counts[:, 0]) / (len(SUBSETS) * size)
        observed += differences.mean() / len(SUBSETS)
    low, high = 100 * np.quantile(draws, [0.025, 0.975])
    return 100 * observed, low, high


def interval_text(interval):
    delta, low, high = interval
    return f"{delta:+.3f} [{low:+.3f}, {high:+.3f}]"


def score(record):
    return record["evaluation"]["summary"]["final_score"]


def report(root, marin):
    job = (root / "train-job-id").read_text().strip()
    new = {arm: read(root / f"{arm}.verified.json") for arm in PARENTS}
    ranking = {arm: marin if arm in ("pre2394", "cd25") else marin / "ranking" for arm in RANKING}
    refs = {arm: read(path / f"{arm}.verified.json") for arm, path in ranking.items()}
    best_ref = max(refs, key=lambda arm: score(refs[arm]))
    fineweb = score(refs["fineweb"])
    rng = np.random.default_rng(42)
    outcomes = {arm: predictions(root / f"nanochat/results/{arm}_outputs.jsonl") for arm in new}
    ref_outcomes = {arm: predictions(path / f"nanochat/results/{arm}_outputs.jsonl") for arm, path in ranking.items()}
    primary, secondary = new
    ranking_scores = read(marin / "ranking/ranking.json")
    assert all(score(refs[arm]) == recorded for arm, recorded in ranking_scores["scores"].items())

    lines = [
        "# Full-budget FineWeb bases with Marin's sl192 SFT",
        "",
        f"The 6,977-update FineWeb base scored **{score(new[primary]):.4%}** after sl192. "
        f"Its score changed by {100 * (score(new[primary]) - fineweb):+.3f} percentage points versus the 2,457-update FineWeb sl192 run "
        f"and by {100 * (score(new[primary]) - score(refs[best_ref])):+.3f} points versus the strongest listed reference "
        f"at {score(refs[best_ref]):.4%}. The 6,857-update check scored **{score(new[secondary]):.4%}**.",
        "",
        "All scores cover the same 638 official public-validation items. The official score weights the four subset accuracies equally.",
        "",
        "| Base | Slurm task | Official score | Arithmetic | GSM8K easy | Python math | MBPP easy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for index, (arm, record) in enumerate(new.items()):
        cells = [f"{record['correct'][name]}/{size} ({record['correct'][name] / size:.2%})" for name, size in SUBSETS.items()]
        lines.append(f"| FineWeb {PARENTS[arm]:,} | `{job}_{index}` | {score(record):.4%} | " + " | ".join(cells) + " |")

    lines += [
        "", "## Training FLOPs", "",
        "| Base | SFT updates | SFT positions | Pretraining FLOPs | SFT FLOPs | Total FLOPs | Share of cap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, record in new.items():
        ledger = record["metadata"]["compute_ledger"]
        base, sft = ledger["stages"]
        total = ledger["train_flops"]
        lines.append(f"| FineWeb {PARENTS[arm]:,} | {sft['step']:,} | {sft['tokens']:,} | {base['flops']:.16g} | "
                     f"{sft['flops']:.16g} | {total:.16g} | {total / 3e18:.3%} |")
    preflight = read(root / "budget-preflight.json")
    limits = (preflight["arms"][arm]["max_total_flops"] for arm in new)
    updates = {record["metadata"]["step"] for record in new.values()}
    if updates == {871}:
        lines += ["", "Both runs consumed one pass through the mixture and stopped at 871 updates."]
    lines += [
        "", "Both ledgers contain pretraining and SFT with zero RL FLOPs. "
        f"The 1,120-update cap projected totals of {' and '.join(f'{limit:.9g}' for limit in limits)} FLOPs in table order, "
        "both within the 3.0e18 cap.",
        "", "## Comparisons with the frozen-base ranking", "",
        "| Reference | Official score | Slurm task | 6,977 minus reference, pp [95% interval] | 6,857 minus reference, pp [95% interval] |",
        "|---|---:|---|---:|---:|",
    ]
    comparisons = {arm: [paired(outcomes[new_arm], ref_outcomes[arm], rng) for new_arm in new] for arm in refs}
    for arm, reference in refs.items():
        intervals = " | ".join(map(interval_text, comparisons[arm]))
        lines.append(f"| {RANKING[arm]} | {score(reference):.4%} | `{ranking_scores['jobs'][arm]}` | {intervals} |")
    _, low, high = comparisons[best_ref][0]
    if low <= 0 <= high:
        lines += ["", "The paired interval for the 6,977 base against the strongest reference includes zero."]
    direct = interval_text(paired(outcomes[primary], outcomes[secondary], rng))
    lines += [
        "", f"The direct 6,977 minus 6,857 comparison was **{direct} pp**. "
        "The 20,000 paired resamples match predictions by problem ID and resample within each subset. "
        "The intervals condition on the saved checkpoints. Both new runs used seed 42, so the 6,857 arm checks sensitivity to the base checkpoint. "
        "It provides no independent estimate of repeated-seed variance.",
        "", "## Why the old full-budget score was low", "",
        "The old 6,977/417 run (`5188585_417`) scored 6.6702% versus 9.6600% at 2,457/147 (`5184157_147`). "
        "Python math fell from 59/200 to 31/200, contributing −3.50 pp by itself. Arithmetic and MBPP were unchanged, and GSM8K rose from 8 to 11 correct. "
        "The longer base improved held-out FineWeb BPB from 1.007628 to 0.968980 with the same data fingerprint and recorded evaluation geometry. "
        "The old SFT log confirms loaded optimizer state and reset LRs. Both old runs inherited matrix LR 0.02 and used `init_lr_frac=0.8`, "
        "giving a nominal initial Muon rate of 0.016 before shape scaling. "
        "The old 417-update run finished in its fifth pass through a smaller 1,024-token mixture with SmolTalk. "
        "sl192 also changes the context, data mixture, number of updates, and optimizer state, so the replay measures their combined effect. "
        "It cannot identify which change produced any gain.",
        "", "| Base | Old SFT | sl192 | Change, pp [paired 95% interval] |", "|---|---:|---:|---:|",
    ]
    for arm in new:
        old = Path(f"/scratch/bche/results/evaluations/full-budget/{arm}")
        old_score = read(old / "evaluation.json")["summary"]["final_score"]
        delta = interval_text(paired(outcomes[arm], predictions(old / "predictions.jsonl"), rng))
        lines.append(f"| FineWeb {PARENTS[arm]:,} | {old_score:.4%} | {score(new[arm]):.4%} | {delta} |")

    lines += [
        "", "## Recipe and receipts", "",
        "The runner reuses team commit `9796ab994331a7eabc27792091aedb5c76e2dd2d` and its prebuilt, decontaminated catalog SFT sources. "
        "Both runs used one L40S, seed 42, a fresh optimizer, and `gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`. "
        "Each update used 16 microbatches of 32 sequences × 192 positions, for 98,304 positions per update. "
        "The ledger charges dense positions at the d12 context-1,024 estimate of 773,851,824 FLOPs per position. "
        "The runner verifies the final checkpoint, the four SFT fingerprints, the official evaluation configuration, and all public-validation IDs. "
        "Source hashes for the 23 protected files matched course base commit `a5c7c4a` on Kuma.",
        "", f"Kuma experiment directory `{root}`. The `runner/` directory contains the launch and verification scripts. "
        f"`job-receipts.psv` records array `{job}`, `nanochat/results/` holds official metrics and predictions, "
        "and `nanochat/chatsft_checkpoints/` holds the checkpoints. `results.sha256` inventories the compact receipts. "
        "Reference scores come from [the frozen-base ranking](../pretraining-cooldown/marin-integration/ranking/RANKING.md).",
        "", "## `analyze.py` output", "",
    ]
    for arm in new:
        analysis = (root / f"{arm}.analysis.txt").read_text(encoding="utf-8").split("\n\n", 1)[0]
        lines += [f"### FineWeb {PARENTS[arm]:,}", "", "```text", analysis, "```", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    report(*(Path(arg) for arg in sys.argv[1:]))
