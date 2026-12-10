#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
"$python" "$runner/report.py" collect "$root"
{
    "$python" "$runner/report.py" markdown "$root"
    "$python" "$runner/report-census.py" "$root"
    printf "\n## Pending checkpoint traces\n\n"
    missing=0
    while IFS=$'\t' read -r label _; do
        if [[ ! -s $root/traces/$label.jsonl ]]; then
            printf -- "- %s\n" "$label"
            missing=$((missing + 1))
        fi
    done < "$root/checkpoints.tsv"
    if (( missing == 0 )); then printf "All 26 checkpoint traces are present.\n"; fi
} > "$root/report.tmp"
mv "$root/report.tmp" "$root/report.md"
cat "$root/report.md"
