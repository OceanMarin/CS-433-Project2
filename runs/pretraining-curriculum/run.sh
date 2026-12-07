#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

case "${1:-${SLURM_ARRAY_TASK_ID:-}}" in
    0|front) arm=front ;;
    1|late) arm=late ;;
    2|control) arm=control ;;
    *) echo "Expected an arm (front, late, or control)" >&2; exit 2 ;;
esac

results=$experiment/$arm
export NANOCHAT_BASE_DIR=$scratch/$arm
for item in data tokenizer; do
    ln -sTfn -- "$scratch/corpus/$item" "$NANOCHAT_BASE_DIR/$item"
done
test -s "$experiment/fingerprints.json"
export HF_HUB_OFFLINE=1
launch=("$python" -m torch.distributed.run --standalone --nproc_per_node=4)
base=$NANOCHAT_BASE_DIR/base_checkpoints/d12
sft=$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12
base_model=base:d12:2457

date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
if [[ $arm == control ]]; then
    base=/scratch/bche/results/checkpoints/refinement/pre2457_sft147/base
    base_model=$base:2457
    (cd "$base" && sha256sum -c SHA256SUMS)
elif [[ ! -e $results/base.training-complete ]]; then
    CURRICULUM_ARM="$arm" CURRICULUM_AUDIT_DIR="$results" "${launch[@]}" "$experiment/curriculum_train.py" \
        --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture="$experiment/$arm.json" --device-batch-size=32 --batch-size=512 \
        --num-iterations=2457 --model-tag=d12
    touch "$results/base.training-complete"
fi

if [[ $arm != control && ! -e $results/sft.training-complete ]]; then
    for rank in {0..3}; do test -s "$base/optim_002457_rank$rank.pt"; done
    "${launch[@]}" -m scripts.chat_sft -- \
        --model-tag=d12 --output-tag=d12 --fixed-steps --num-iterations=147 \
        --mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 --device-batch-size=32 --batch-size=512 \
        --val-every=0
    touch "$results/sft.training-complete"
fi

if [[ ! -s $results/base.ledger.json ]]; then
    "${launch[@]}" -m scripts.evaluate -- --model "$base_model" \
        --output "$results/base.evaluation.json" --save-outputs "$results/base.predictions.jsonl"
    "$python" "$experiment/verify.py" result "$arm" "$experiment" "$base" base
fi
if [[ $arm != control && ! -s $results/sft.ledger.json ]]; then
    "${launch[@]}" -m scripts.evaluate -- --model sft:d12 \
        --output "$results/sft.evaluation.json" --save-outputs "$results/sft.predictions.jsonl"
    "$python" "$experiment/verify.py" result "$arm" "$experiment" "$sft" sft
fi
if [[ ! -s $results/fineweb-bpb.json ]]; then
    "${launch[@]}" "$experiment/fineweb_bpb.py" "$base_model" \
        "$results/fineweb-bpb.json" "$experiment/fingerprints.json"
fi
if [[ $arm != control ]]; then
    sha256sum "$base/model_002457.pt" "$base/meta_002457.json" "$base"/optim_002457_rank*.pt \
        "$sft/model_000147.pt" "$sft/meta_000147.json" > "$results/checkpoints.sha256"
fi
date -Is
