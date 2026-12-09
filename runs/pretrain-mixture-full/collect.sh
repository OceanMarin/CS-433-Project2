#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
for stage in train sft; do
    job=$(cat "$root/$stage-job-id")
    sacct -j "$job" -X -n -P --format=JobID,State,ExitCode,Elapsed,NodeList > "$root/$stage-receipts.psv"
done
"$python" "$runner/report.py" "$root" > "$root/results.tmp"
mv "$root/results.tmp" "$root/results.md"
