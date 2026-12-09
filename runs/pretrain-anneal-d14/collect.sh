#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
jobs=()
for arm in "${arms[@]}"; do
    for stage in pre sft; do jobs+=("$(cat "$root/$arm/$stage-job-id")"); done
done
job_ids=$(IFS=,; echo "${jobs[*]}")
sacct -j "$job_ids" -X -n -P --format=JobID,JobName,State,ExitCode,Elapsed,Start,End,NodeList,Reason \
    > "$root/job-receipts.psv"
temporary=$(mktemp "$root/results.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"$python" "$runner/report.py" "$root" > "$temporary"
mv "$temporary" "$root/results.md"
cat "$root/results.md"
