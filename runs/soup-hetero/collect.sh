#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/collect.lock"
flock 8
jobs=()
for receipt in "$root/"*.job-id; do
    test -e "$receipt" || continue
    jobs+=("$(cat "$receipt")")
done
w50_late=$(cat "$w50/soup-late.job-id")
jobs+=("$w50_late")
ids=$(IFS=,; echo "${jobs[*]}")
sacct --array -X -n -P -j "$ids" --format=JobID,JobName,State,Elapsed,ExitCode > "$root/jobs.psv"
"$python" "$runner/study.py" collect "$root" > "$root/report.tmp"
mv "$root/report.tmp" "$root/results.md"
cat "$root/results.md"
