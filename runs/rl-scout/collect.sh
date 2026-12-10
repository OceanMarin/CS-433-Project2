#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh" >&2
export PYTHONPATH="$PYTHONPATH:$parent/shared"
job=$(cat "$root/train-job-id")
prep=$(cat "$root/prep-job-id")
sacct -X -j "$prep,$job" -nP -o JobID,JobName,State,ExitCode,Elapsed,NodeList > "$root/job-receipts.psv"
"$python" "$runner/report.py" "$root" "$parent" > "$root/results/REPORT.snapshot.tmp"
mv -T "$root/results/REPORT.snapshot.tmp" "$root/results/REPORT.snapshot.md"
