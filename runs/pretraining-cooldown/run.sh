#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

case "${1:-${SLURM_ARRAY_TASK_ID:-}}" in
    0|fineweb)
        arm=fineweb
        mixture=configs/mixtures/baseline.json
        historical_base=$archive/base:2457
        historical_sft=$archive:147
        ;;
    1|20-40-40)
        arm=20-40-40
        mixture=$experiment/20-40-40.json
        historical_base=$historical/$arm/base_checkpoints/d12:2457
        historical_sft=$historical/$arm/chatsft_checkpoints/d12:147
        ;;
    *) echo 'Expected fineweb or 20-40-40' >&2; exit 2 ;;
esac

results=$experiment/$arm
export NANOCHAT_BASE_DIR=$scratch/$arm
mkdir -p "$results" "$NANOCHAT_BASE_DIR"
exec 9>"$results/run.lock"
flock -n 9
for item in data tokenizer; do
    if [[ ! -L $NANOCHAT_BASE_DIR/$item ]]; then
        ln -sT "$historical/corpus/$item" "$NANOCHAT_BASE_DIR/$item"
    fi
    [[ $(readlink "$NANOCHAT_BASE_DIR/$item") == "$historical/corpus/$item" ]]
done
test -s "$experiment/preflight.json"
launch=("$python" -m torch.distributed.run --standalone --nproc_per_node=4)
base=$NANOCHAT_BASE_DIR/base_checkpoints/d12
sft=$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12

if [[ ${COOLDOWN_EVAL_ONLY:-0} == 1 ]]; then
    test -e "$results/base.training-complete"
    test -e "$results/sft.training-complete"
fi
date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
if [[ ! -e $results/base.training-complete ]]; then
    "${launch[@]}" -m scripts.base_train -- \
        --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture="$mixture" --device-batch-size=32 --batch-size=512 \
        --num-iterations=2457 --model-tag=d12 --warmdown-ratio=0.25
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
    if [[ $phase == base ]]; then
        treatment=base:d12:2457
        control=$historical_base
        checkpoint=$base/meta_002457.json
    else
        treatment=sft:d12:147
        control=$historical_sft
        checkpoint=$sft/meta_000147.json
    fi
    if [[ ! -s $results/$phase.ledger.json ]]; then
        "${launch[@]}" -m scripts.evaluate -- --model "$treatment" \
            --output "$results/$phase.evaluation.json" --save-outputs "$results/$phase.predictions.jsonl"
    fi
    "$python" "$experiment/verify.py" result "$experiment" "$historical" "$arm" "$phase" "$checkpoint"
    for schedule in 0.25 0.65; do
        model=$treatment
        if [[ $schedule == 0.65 ]]; then model=$control; fi
        output=$results/$phase.bpb-$schedule.json
        if [[ ! -s $output ]]; then
            "${launch[@]}" "$experiment/fineweb_bpb.py" "$model" "$output" "$experiment/preflight.json"
        fi
    done
done

sha256sum "$base/model_002457.pt" "$base/meta_002457.json" "$base"/optim_002457_rank{0,1,2,3}.pt \
    "$sft/model_000147.pt" "$sft/meta_000147.json" "$sft"/optim_000147_rank{0,1,2,3}.pt \
    > "$results/checkpoints.sha256"
date -Is
