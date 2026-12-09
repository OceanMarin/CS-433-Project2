#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arm=$(resolve_arm "$1")
seeds=(1 2 42)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
out=$root/full/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
test -e "$out/base.done"
mkdir -p "$out/results"
exec 9>"$out/sft-$seed.lock"
flock -n 9
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv
steps=$("$python" "$runner/verify.py" step "$root" full "$arm")
parent=double-s$seed
tail=t-s$seed

train() {
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 "$runner/launch.py" "$arm" path \
        "$shared/trainer.py" "$shared/w5-trainer.py" --seed "$seed" --load-optimizer 0 \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 --val-every -1 --run dummy "$@"
}

if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent/meta_001416.json ]]; then
    train --source base --model-tag "$arm" --model-step "$steps" --output-tag "$parent" \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 \
        --stop-after 1416 --init-lr-frac 0.8 --save-every -1
fi
if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/meta_000100.json ]]; then
    train --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi
for step in 50 75 100; do
    stem=$out/results/$tail-$step
    "$python" "$runner/verify.py" sft "$root" "$arm" "$seed" "$step" > "$stem.ledger.json"
    "$python" "$runner/launch.py" "$arm" path "$shared/w5-capture.py" --model "sft:$tail:$step" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/results/completed-$seed"
