#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mode=${1:-all}
job=$(cat "$root/singles-job-id")
if [[ $mode == all && -s $root/combined-job-id ]]; then
    job="$job,$(cat "$root/combined-job-id")"
fi
sacct -j "$job" -X -n -P --format=JobID,State,ExitCode,Elapsed,NodeList > "$root/job-receipts.psv"
"$python" "$runner/report.py" collect "$root" "$mode" > "$root/results/verified.tmp"
mv "$root/results/verified.tmp" "$root/results/verified-$mode.json"
