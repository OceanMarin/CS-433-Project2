#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh" >&2
cat "$root/"*.job > "$root/job-map.tsv"
jobs=$(cut -f3 "$root/job-map.tsv" | paste -sd,)
sacct -X -j "$jobs" -nP -o JobID,JobName,State,ExitCode,Elapsed,NodeList > "$root/job-receipts.psv"
"$python" "$runner/stacked.py" collect "$root" "$w28b" "$part1" "$parent" "$@" > "$root/results/REPORT.snapshot.tmp"
mv -T "$root/results/REPORT.snapshot.tmp" "$root/results/REPORT.snapshot.md"
cat "$root/results/REPORT.snapshot.md"
