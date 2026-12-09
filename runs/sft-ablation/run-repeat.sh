#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
bash "$runner/run.sh"
diagnostic=/scratch/bche/cs433-sft-diagnosis-9796ab9/runner
line=$((SLURM_ARRAY_TASK_ID + 2))
IFS=$'\t' read -r arm _ _ _ _ seed _ < <(sed -n "${line}p" "$runner/arms.tsv")

capture() {
    local name=$1
    local receipt=$root/results/$name.json
    local reference=$root/results/$name.predictions.jsonl
    local model
    model=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$receipt")
    "$python" "$diagnostic/raw.py" --model "$model" --reference "$reference" --output "$root/results/$name.raw.jsonl"
    "$python" "$diagnostic/analyze_raw.py" "$root/results/$name.raw.jsonl" "$root/results/$name.diagnostic.json"
}

capture "$arm"
if [[ $seed == 1 && $arm != control-s1 ]]; then
    # By this point the corresponding seed-42 run in the original array is complete.
    capture "${arm%-s1}"
fi
