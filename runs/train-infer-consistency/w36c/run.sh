#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
read -r arm seed parent_mix horizon seq micro batch < <(
    "$python" "$runner/report.py" parameters "$root" "$SLURM_ARRAY_TASK_ID"
)
parent=$arm-parent-s$seed
tail=$arm-s$seed
exec 9>"$root/$tail.lock"
flock -n 9
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
sha256sum --quiet -c "$root/plan.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv
echo "W36c arm=$arm seed=$seed parent_horizon=$horizon sequence=$seq"
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent"
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail"

train() {
    local tag=$1
    shift
    W20_RECEIPT=$root/selection/$tag.json W36_SELECTION=$root/selection/$tag-parity.json \
        "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$adapter" \
        --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy "$@"
}

adapter=$runner/w20-trainer.py
[[ $arm != boundary ]] || adapter=$runner/boundary_trainer.py
[[ $arm != combined ]] || adapter=$runner/combined_trainer.py
train "$parent" --source base --model-tag d14 --model-step 4737 --output-tag "$parent" \
    --max-seq-len "$seq" --device-batch-size "$micro" --batch-size "$batch" \
    --mixture "$parent_mix" --num-iterations "$horizon" --stop-after 1416 --init-lr-frac 0.8 --save-every -1
"$python" "$runner/report.py" parent "$root" "$arm" "$seed"

train "$tail" --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
    --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
    --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
for step in 50 75 100; do
    "$python" "$runner/report.py" tail "$root" "$arm" "$seed" "$step"
    stem=$root/results/$tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:$tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$root/results/$tail.done"
