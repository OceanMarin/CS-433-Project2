#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/collect.lock"
flock -n 8
jobs=()
for receipt in "$root/"*.job-id; do
    if [[ -f $receipt ]]; then
        jobs+=("$(cat "$receipt")")
    fi
done
if [[ ${#jobs[@]} -gt 0 ]]; then
    ids=$(IFS=,; echo "${jobs[*]}")
    sacct -X -n -P -j "$ids" --format=JobID,JobName,State,Elapsed,ExitCode > "$root/jobs.psv"
else
    : > "$root/jobs.psv"
fi
"$python" "$runner/study.py" "$root" collect > "$root/report.tmp"
mv "$root/report.tmp" "$root/results.md"
cat "$root/results.md"
