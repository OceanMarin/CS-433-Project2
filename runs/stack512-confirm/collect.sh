#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/collect.lock"
flock -n 8
ids=$(paste -sd, "$root/fresh.job-id" "$root/reuse.job-id" | paste -sd,)
sacct -X -j "$ids" -n -P --format=JobID,State,Elapsed,Timelimit,ExitCode,NodeList > "$root/jobs.psv"
"$python" "$runner/report.py" collect "$root" "$archive" > "$root/results.tmp"
mv "$root/results.tmp" "$root/results.md"
cat "$root/results.md"
