#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
job=$(cat "$root/job-id")
sacct -j "$job" -X -n -P --format=JobID,State,ExitCode,Elapsed,NodeList > "$root/job-receipts.psv"
"$python" "$runner/report.py" collect "$root" > "$root/results/verified.tmp"
mv "$root/results/verified.tmp" "$root/results/verified.json"
