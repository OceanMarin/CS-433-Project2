#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
transfer=/work/cs-433/team_test/bche/$(basename "$root")-transfer
cd "$root"
files=(checkpoints.tsv)
while IFS=$'\t' read -r label _; do
    if [[ ! -s traces/$label.jsonl ]]; then
        echo "Missing trace: $label" >&2
        exit 1
    fi
    files+=("traces/$label.jsonl")
done < checkpoints.tsv
sha256sum "${files[@]}" > "$transfer/trace-files.sha256"
tar -czf "$transfer/traces.tar.gz.tmp" "${files[@]}"
mv "$transfer/traces.tar.gz.tmp" "$transfer/traces.tar.gz"
