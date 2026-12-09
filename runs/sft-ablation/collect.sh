#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
job=$(cat "$root/job-id")
if [[ -s $root/repeat-jobs.psv ]]; then
    job="$job,$(cut -d'|' -f1 "$root/repeat-jobs.psv" | paste -sd, -)"
fi
sacct -j "$job" -X --noheader --parsable2 --format=JobID,State,ExitCode,Elapsed,NodeList \
    > "$root/accounting.psv"
"$python" "$runner/report.py" collect "$root" > "$root/results/verified.tmp"
mv "$root/results/verified.tmp" "$root/results/verified.json"
"$python" "$runner/report.py" seed-report "$root" > "$root/results/seeds.tmp"
mv "$root/results/seeds.tmp" "$root/results/seeds.json"
