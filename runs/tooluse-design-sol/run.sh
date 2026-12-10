#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phase=${1:?Specify parents or tails}
read -r seed tail_mix control treatment control_mix treatment_mix < <(
    "$python" "$runner/report.py" parameters "$root" "$SLURM_ARRAY_TASK_ID"
)
exec 9>"$root/$phase-s$seed.lock"
flock -n 9
checksum=$root/source.sha256
if [[ -f $runner/source.sha256 ]]; then checksum=$runner/source.sha256; fi
sha256sum --quiet -c "$checksum"
sha256sum --quiet -c "$root/inputs.sha256"
sha256sum --quiet -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
if [[ $phase == tails ]]; then
    gate_dir=$root/results/tail-gates/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
    mkdir -p "$gate_dir"
    gate_status=0
    "$python" "$runner/report.py" gate-receipt "$root" "$gate_dir/gate.json" || gate_status=$?
    if (( gate_status == 3 )); then exit 0; fi
    if (( gate_status != 0 )); then exit "$gate_status"; fi
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

train() {
    export W27_RECEIPT_DIR=$root/results/$tag
    mkdir -p "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/deterministic.py" deterministic \
        "$root/shared/trainer.py" -- "$root/shared/w5-trainer.py" --seed "$seed" --load-optimizer 0 \
        --val-every -1 --run dummy "$@"
}
evaluate() {
    local step=$1 ledger_step=$2 stem=$root/results/$tag-$1
    if [[ -f $stem.done ]]; then return; fi
    "$python" "$runner/report.py" checkpoint "$root" "$arm" "$seed" "$ledger_step"
    "$python" "$root/shared/w5-capture.py" --model "sft:$tag:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
    touch "$stem.done"
}
for arm in "$control" "$treatment"; do
    parent=$arm-s$seed-parent
    if [[ $phase == parents ]]; then
        tag=$parent
        mix=$control_mix
        if [[ $arm == "$treatment" ]]; then mix=$treatment_mix; fi
        if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag/meta_001416.json ]]; then
            train --source base --model-tag d14 --model-step 4737 --output-tag "$tag" \
                --max-seq-len 256 --device-batch-size 24 --batch-size 384 --mixture "$mix" \
                --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --save-every -1
        fi
        evaluate 1416 0
    elif [[ $phase == tails ]]; then
        tag=$arm-s$seed-tail
        "$python" "$runner/report.py" checkpoint "$root" "$arm" "$seed" 0
        if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag/meta_000100.json ]]; then
            train --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tag" \
                --max-seq-len 192 --device-batch-size 32 --batch-size 512 --mixture "$tail_mix" \
                --num-iterations 150 --stop-after 100 --save-every 25 --init-lr-frac 0.4 \
                --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
        fi
        for step in 25 50 75 100; do evaluate "$step" "$step"; done
    else
        echo "Unknown phase: $phase" >&2
        exit 2
    fi
done
