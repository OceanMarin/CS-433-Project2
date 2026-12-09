#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh" >&2
job=$(cat "$root/train-job-id")
sacct -X -j "$job" -nP -o JobID,JobName,State,ExitCode,Elapsed,NodeList > "$root/job-receipts.psv"
"$python" "$runner/report.py" "$root" "$parent" "$@" > "$root/results/REPORT.snapshot.tmp"
mv -T "$root/results/REPORT.snapshot.tmp" "$root/results/REPORT.snapshot.md"
cat "$root/results/REPORT.snapshot.md"
