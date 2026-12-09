#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/source.sha256"
jobs=()
for receipt in "$root/train-job-id" "$root/d10/sft-job-id" "$root/d16/sft-job-id" "$w2/train-job-id" "$w4/d12/job-id" "$w4/d14/job-id"; do
    [[ ! -s $receipt ]] || jobs+=("$(cat "$receipt")")
done
(IFS=,; sacct -j "${jobs[*]}" -X -n -P --format=JobID,JobName,State,ExitCode,Elapsed,NodeList) > "$root/job-receipts.psv"
"$python" "$runner/report.py" summarize "$root" > "$root/RESULTS.tmp"
{
    printf '\n## Kuma receipts\n\n```text\n'
    cat "$root/job-receipts.psv"
    printf '```\n\nEvidence and runner files are under `%s`.\n' "$root"
} >> "$root/RESULTS.tmp"
mv "$root/RESULTS.tmp" "$root/RESULTS.md"
