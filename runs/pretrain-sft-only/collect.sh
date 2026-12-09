#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
jobs=()
for seed in "${base_seeds[@]}"; do
    if [[ -s $root/pre-s$seed-job-id ]]; then
        jobs+=("$(cat "$root/pre-s$seed-job-id")")
    fi
    for arm in "${arms[@]}"; do
        receipt=$root/$arm-s$seed/sft-job-id
        if [[ -s $receipt ]]; then jobs+=("$(cat "$receipt")"); fi
    done
done
if (( ${#jobs[@]} )); then
    job_ids=$(IFS=,; echo "${jobs[*]}")
    sacct -j "$job_ids" -X -n -P --format=JobID,JobName,State,ExitCode,Elapsed,Start,End,NodeList,Reason \
        > "$root/job-receipts.psv"
fi
temporary=$(mktemp "$root/results.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"$python" "$runner/report.py" "$root" > "$temporary"
mv "$temporary" "$root/results.md"
cat "$root/results.md"
