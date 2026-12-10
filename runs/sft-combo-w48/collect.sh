#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/collect.lock"
flock -n 8
if [[ -s $root/combo-all.job-id ]]; then
    job=$(cat "$root/combo-all.job-id")
    sacct -X -j "$job,5244026,5244068,5251135,5251137,5251233,5251235" -n -P --format=JobID,State,Elapsed,Timelimit,ExitCode,NodeList > "$root/jobs.psv"
else
    sacct -X -j "5244026,5244068,5251135,5251137,5251233,5251235" -n -P --format=JobID,State,Elapsed,Timelimit,ExitCode,NodeList > "$root/jobs.psv"
fi
"$python" "$runner/report.py" collect "$root" "$archive" > "$root/results.tmp"
mv "$root/results.tmp" "$root/results.md"
cat "$root/results.md"
