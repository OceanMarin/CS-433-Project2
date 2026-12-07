"""Render the integration report from verified Slurm and evaluation artifacts."""

from pathlib import Path
import sys

from verify import PARENTS, read


def report(root):
    records = {arm: read(root / f"{arm}.verified.json") for arm in PARENTS}
    inputs = read(root / "fingerprints.json")
    budget = read(root / "budget-preflight.json")
    historical = read(root / "repo/sl192.json")
    historical_steps = round(historical["budget"]["sft_flops"] / (773_851_824 * 98_304))
    job = (root / "train-job-id").read_text().strip()
    prep = (root / "prep-job-id").read_text().strip()
    diff = (records["cd25"]["evaluation"]["summary"]["final_score"] -
            records["pre2394"]["evaluation"]["summary"]["final_score"])
    lines = ["# Marin 192-token SFT integration on Kuma", "",
             f"The cooldown base scored {diff * 100:+.4f} percentage points relative to the pre2394 replay on the 638-item public validation suite.", "",
             "| Base | Slurm | Updates | SFT positions | SFT FLOPs | Cumulative FLOPs | Official score |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for index, (arm, row) in enumerate(records.items()):
        ledger = row["metadata"]["compute_ledger"]
        sft = ledger["stages"][-1]
        score = row["evaluation"]["summary"]["final_score"]
        lines.append(f"| {arm} | `{job}_{index}` | {row['actual_steps']} | {sft['tokens']:,} | {sft['flops']:.16g} | "
                     f"{ledger['train_flops']:.17g} | {score:.6%} |")

    lines += ["", "## Protocol and compute", "",
              "Both arms ran `sft_run.slurm` and `analyze.py` from team commit `9796ab994331a7eabc27792091aedb5c76e2dd2d`. "
              "The adapter changes scratch paths and base identifiers. Both arms use one L40S, seed 42, fresh optimizer state and "
              "`gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`. The geometry is 32 by 192 positions per microbatch and "
              "16 microbatches per update, for 98,304 positions per update. The FLOP ledger uses the model's context-1,024 estimate of "
              "773,851,824 FLOPs per position and counts all dense training positions, including padding.", "",
              "The loader can stop when it consumes the dataset. `NITERS=1120` is the configured cap. The table uses the final checkpoint step "
              "and ledger as the measured update and compute receipts.", "",
              f"The cooldown arm's cap gives {budget['arms']['cd25']['max_total_flops']:.17g} cumulative FLOPs against the course budget of 3e18. "
              "Marin's 8.1% is the earlier 210-update share of the 2,604-update full-context allocation. "
              "At 192 tokens the old envelope accommodates 1,120 updates for pre2394 and 784 for the cooldown base. "
              "The same requested cap was used for both arms. The frozen bases differ in mixture, cooldown and pretraining updates, "
              "so this comparison measures the resulting base choice under one SFT recipe.", "",
              f"Marin's checked-in `sl192` evaluation reports {historical['summary']['final_score']:.6%}. Its SFT ledger corresponds to {historical_steps} updates at "
              "this geometry. It lacked a checkpoint manifest binding the exact tokenizer, training arguments and SFT inputs to that output. "
              "The matched pre2394 replay provides the comparison reference.", "",
              "## Data and tokenizer", "",
              f"Data preparation job `{prep}` followed the relevant entries of Marin's `sft_study.json`. "
              "The CPU preprocessing used the MIG partition's available scheduling slot. "
              "The build prefixes below are from his preparation receipt `5191271`. "
              "GSM8K and MBPP were reused from the matching bche cache, and TinyGSM and MetaMathQA were built under the experiment's own scratch path.", "",
              "The first archive applied Windows CRLF line endings. Data preparation completed, but its byte-level suite check stopped and the "
              "initial training array was cancelled before dispatch. The replacement archive preserves the exact Git LF blobs. The old and new "
              "suite checksums differ solely by line endings, and the two existing cache outputs matched Marin's recorded fingerprints.", "",
              "| Source | Training rows | Marin build prefix | Replay fingerprint | Prefix match |", "|---|---:|---|---|---|"]
    for name, row in inputs["sft"].items():
        lines.append(f"| {name} | {row['counts']['train']:,} | `{row['marin_build_prefix']}` | `{row['fingerprint']}` | "
                     f"{row['matches_marin_build_prefix']} |")
    lines += ["", "Both replays used byte-identical tokenizer files verified against both base archives. The tokenizer used by the historical "
              "`sl192` evaluation remains unverified. `fingerprints.json` contains complete replay input identities.", "",
              "The shared base, its base-only metadata, tokenizer and compact cooldown report are under "
              "`/scratch/bche/results/checkpoints/bche_fm40_cp40_cd25_pre2457`. The `mollagno` and `bozkurt` ACLs grant read access to files "
              "and traversal to directories. SHA-256 verification passed for the shared files.", "",
              "## `analyze.py` outputs", ""]
    for arm in PARENTS:
        analysis = (root / f"{arm}.analysis.txt").read_text(encoding="utf-8")
        table = analysis.split("\n\n", 1)[0]
        lines += [f"### {arm}", "", "```text", table, "```", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
