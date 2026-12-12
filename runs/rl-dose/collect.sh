#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

ids=()
for stage in stage0 stage1 stage1r stage2 stage3; do
    if [[ -s $root/$stage.job-id ]]; then
        ids+=("$(cat "$root/$stage.job-id")")
    fi
done
if (( ${#ids[@]} > 0 )); then
    joined=$(IFS=,; echo "${ids[*]}")
    sacct -j "$joined" -P -o JobID,JobName,State,ExitCode,Elapsed,NodeList > "$root/jobs.psv" || true
fi
"$python" "$runner/report.py" "$root" --archive "$archive"
