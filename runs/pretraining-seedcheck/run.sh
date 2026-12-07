#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

case "${SLURM_ARRAY_TASK_ID:?Expected a Slurm array task}" in
    0) arm=100-0-0 ;;
    1) arm=60-40-0 ;;
    *) exit 2 ;;
esac
results=$experiment/$arm
export NANOCHAT_BASE_DIR=$scratch/$arm
base=$NANOCHAT_BASE_DIR/base_checkpoints/d12
sft=$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12
launch=("$python" -m torch.distributed.run --standalone --nproc_per_node=4)
test -s "$experiment/fingerprints.json"
sha256sum -c "$experiment/training-source.sha256"

date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
for item in data tokenizer; do
    ln -sTfn -- "$mixture/corpus/$item" "$NANOCHAT_BASE_DIR/$item"
done
if [[ ! -e $results/base.training-complete ]]; then
    "${launch[@]}" "$experiment/initialize.py" "$repo/scripts/base_train.py" \
        --init-seed="$seed" --init-audit-dir="$results" \
        --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture="$experiment/$arm.json" --device-batch-size=32 --batch-size=512 \
        --num-iterations=2457 --model-tag=d12
    touch "$results/base.training-complete"
fi
for rank in {0..3}; do test -s "$base/optim_002457_rank$rank.pt"; done
if [[ ! -e $results/sft.training-complete ]]; then
    "${launch[@]}" -m scripts.chat_sft -- \
        --model-tag=d12 --output-tag=d12 --fixed-steps --num-iterations=147 \
        --mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 --device-batch-size=32 --batch-size=512 \
        --val-every=0
    touch "$results/sft.training-complete"
fi
for phase in base sft; do
    if [[ ! -s $results/$phase.ledger.json ]]; then
        if [[ $phase == base ]]; then model=base:d12:2457; checkpoint=$base
        else model=sft:d12; checkpoint=$sft; fi
        "${launch[@]}" -m scripts.evaluate -- --model "$model" \
            --output "$results/$phase.evaluation.json" --save-outputs "$results/$phase.predictions.jsonl"
        "$python" "$experiment/verify.py" result "$arm" "$experiment" "$checkpoint" "$phase"
    fi
done
if [[ ! -s $results/fineweb-bpb.json ]]; then
    "${launch[@]}" "$experiment/fineweb_bpb.py" base:d12:2457 \
        "$results/fineweb-bpb.json" "$experiment/fingerprints.json"
fi
sha256sum "$base/model_002457.pt" "$base/meta_002457.json" "$base"/optim_002457_rank*.pt \
    "$sft/model_000147.pt" "$sft/meta_000147.json" "$sft"/optim_000147_rank*.pt > "$results/checkpoints.sha256"
date -Is
