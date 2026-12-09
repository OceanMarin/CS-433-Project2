#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
shopt -s nullglob
receipts=("$root/"*.job-id)
args=()
if [[ -s $root/original-root ]]; then
    read -r original < "$root/original-root"
    receipts+=("$original/"*.job-id)
    args+=("$original")
fi
if (( ${#receipts[@]} )); then
    ids=$(paste -sd, <(cat "${receipts[@]}"))
    sacct -X -j "$ids" -n -P --format=JobID,State,Elapsed,Timelimit,ExitCode,NodeList > "$root/jobs.psv"
    cat "$root/jobs.psv"
fi
"$python" "$runner/report.py" collect "$root" "${args[@]}" > "$root/results.tmp"
mv "$root/results.tmp" "$root/results.md"
cat "$root/results.md"
