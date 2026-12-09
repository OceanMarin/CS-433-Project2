#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export HF_HUB_OFFLINE=1

case "${SLURM_ARRAY_TASK_ID:-}" in
    0) depth=12; steps=6977 ;;
    1) depth=14; steps=4737 ;;
    *) echo 'Expected array task 0 or 1' >&2; exit 2 ;;
esac
tag=d$depth
results=$root/$tag
export NANOCHAT_BASE_DIR=$results/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
exec 9>"$results/run.lock"
flock -n 9
for item in data tokenizer; do
    link=$NANOCHAT_BASE_DIR/$item
    if [[ ! -L $link ]]; then ln -sT "$corpus/$item" "$link"; fi
    test "$(readlink "$link")" = "$corpus/$item"
done
test -s "$root/inputs.json"
test -s "$root/budget-preflight.json"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
launch=("$python" -m torch.distributed.run --standalone --nproc_per_node=4)
cuda_devices=${CUDA_VISIBLE_DEVICES:-0}
base_args=(--depth="$depth" --max-seq-len=1024 --window-pattern=L --mixture="$mixture"
           --batch-size=512 --num-iterations="$steps" --model-tag="$tag"
           --warmdown-ratio=0.25 --save-every=1000)

date -Is
if [[ ! -e $results/base.done ]]; then
    if ! "${launch[@]}" -m scripts.base_train -- "${base_args[@]}" --device-batch-size=32 2>&1 | tee "$results/base.log"; then
        # A d14 startup OOM permits a smaller microbatch at the same global batch size.
        if [[ $depth != 14 ]] || ! grep -q 'CUDA out of memory' "$results/base.log" ||
            grep -Eq 'step [0-9]{5}/[0-9]{5}.*\| loss:' "$results/base.log" ||
            [[ -d $NANOCHAT_BASE_DIR/base_checkpoints/$tag ]]; then
            exit 1
        fi
        "${launch[@]}" -m scripts.base_train -- "${base_args[@]}" --device-batch-size=16 2>&1 | tee "$results/base-b16.log"
    fi
    "$python" "$runner/verify.py" base "$root" "$tag" "$steps"
    touch "$results/base.done"
fi

date -Is
if [[ ! -e $results/sft.done ]]; then
    # Marin sl192 used one GPU, 16 microbatches/update, and a fresh optimizer.
    CUDA_VISIBLE_DEVICES="${cuda_devices%%,*}" \
        "$python" -m torch.distributed.run --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
        --source base --model-tag "$tag" --model-step "$steps" --output-tag sl192 \
        --mixture "$sft_mixture" --num-iterations 1120 --load-optimizer 0 \
        --device-batch-size 32 --batch-size 512 --max-seq-len 192 --save-every 25 --run dummy
    touch "$results/sft.done"
fi

CUDA_VISIBLE_DEVICES="${cuda_devices%%,*}" "$python" -m scripts.evaluate --model sft:sl192 \
    --output "$results/evaluation.json" --save-outputs "$results/predictions.jsonl"
"$python" analyze.py "$results/predictions.jsonl" | tee "$results/analysis.txt"
"$python" "$runner/verify.py" result "$root" "$tag" "$steps"
date -Is
