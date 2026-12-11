#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
rep=${1:?Pass a or b}
[[ $rep == a || $rep == b ]]
out=$root/rerun-$rep
mkdir "$out"
sha256sum --quiet -c "$root/source.sha256"
export NANOCHAT_BASE_DIR=$out/nanochat SUBMISSION_DIR=$out/submission
export TORCHINDUCTOR_CACHE_DIR=$out/inductor TRITON_CACHE_DIR=$out/triton XDG_CACHE_HOME=$out/cache
mkdir "$NANOCHAT_BASE_DIR"
for input in base_checkpoints data tokenizer; do
    ln -sT "$root/inputs/$input" "$NANOCHAT_BASE_DIR/$input"
done
date -Iseconds
nvidia-smi --query-gpu=name,uuid,driver_version,pci.bus_id --format=csv | tee "$out/gpu.csv"
source "$root/sft-only.sh" 2>&1 | tee "$out/sft.log"
"$python" -m scripts.evaluate --submission "$SUBMISSION_DIR" --output "$out/evaluation.json" \
    --save-outputs "$out/predictions.jsonl"
"$python" "$runner/report.py" "$root" verify "$rep"
touch "$out/done"
