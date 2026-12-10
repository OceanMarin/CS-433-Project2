#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
index=${SLURM_ARRAY_TASK_ID:?}
IFS=$'\t' read -r label weights reference checksum < <(sed -n "$((index + 1))p" "$root/checkpoints.tsv")
exec 9>"$root/traces/$label.lock"
flock -n 9
test ! -e "$root/traces/$label.jsonl"
if [[ $checksum != - ]]; then
    printf '%s  %s\n' "$checksum" "$weights" | sha256sum -c -
fi
nvidia-smi --query-gpu=name,driver_version --format=csv
echo "W40 replay $label: $weights"
step=$(basename "$weights" .pt)
args=()
if [[ $reference != - ]]; then args=(--reference "$reference"); fi
"$python" "$runner/replay.py" "$(dirname "$weights"):${step#model_}" "$root/traces/$label.jsonl" "${args[@]}"
