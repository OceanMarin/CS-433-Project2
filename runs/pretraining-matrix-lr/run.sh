#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

case "${1:-${SLURM_ARRAY_TASK_ID:-}}" in
    0|lr-001) arm=lr-001; rate=0.01 ;;
    1|lr-004) arm=lr-004; rate=0.04 ;;
    *) echo 'Expected lr-001 or lr-004' >&2; exit 2 ;;
esac

export NANOCHAT_BASE_DIR=$scratch/$arm
result=$NANOCHAT_BASE_DIR
mkdir -p "$result"
exec 9>"$result/run.lock"
flock -n 9
test -s "$runner/sft-lr-preflight.json"
sha256sum --quiet -c "$runner/source.sha256"
for item in data tokenizer; do
    [[ -L $result/$item ]] || ln -sT "$mixture/corpus/$item" "$result/$item"
    [[ $(readlink "$result/$item") == "$mixture/corpus/$item" ]]
done

launch=("$python" -m torch.distributed.run --standalone --nproc_per_node=4)
base=$result/base_checkpoints/d12
sft=$result/chatsft_checkpoints/d12

date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
if [[ ! -e $result/base.training-complete ]]; then
    # A partial training attempt is charged to the arm, so never restart it from step zero.
    test ! -e "$result/base.training-started"
    touch "$result/base.training-started"
    "${launch[@]}" -m scripts.base_train -- \
        --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture="$runner/60-40-0.json" --device-batch-size=32 --batch-size=512 \
        --num-iterations=2457 --model-tag=d12 --matrix-lr="$rate" --warmdown-ratio=0.65 \
        2>&1 | tee "$result/base.training.log"
    touch "$result/base.training-complete"
fi
"$python" "$runner/verify.py" training "$control" "$result" base "$rate"

if [[ ! -e $result/sft.training-complete ]]; then
    "$python" "$runner/lr_check.py" "$control" "$result/sft-lr-before-training.json" "$result"
    mapfile -t sft_args < <("$python" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["sft_cli"], sep="\n")' \
        "$result/sft-lr-before-training.json")
    test "${#sft_args[@]}" -gt 0
    test ! -e "$result/sft.training-started"
    touch "$result/sft.training-started"
    "${launch[@]}" -m scripts.chat_sft -- "${sft_args[@]}" 2>&1 | tee "$result/sft.training.log"
    touch "$result/sft.training-complete"
fi
grep -F 'Loaded optimizer state from pretrained checkpoint' "$result/sft.training.log"
"$python" "$runner/verify.py" training "$control" "$result" sft "$rate"

for phase in base sft; do
    if [[ $phase == base ]]; then model=base:d12:2457; else model=sft:d12:147; fi
    if [[ ! -s $result/$phase.evaluation.json || ! -s $result/$phase.predictions.jsonl ]]; then
        "${launch[@]}" -m scripts.evaluate -- --model "$model" \
            --output "$result/$phase.evaluation.json" --save-outputs "$result/$phase.predictions.jsonl"
    fi
    "$python" "$runner/verify.py" evaluation "$control" "$result" "$phase"
done
if [[ ! -s $result/fineweb-bpb.json ]]; then
    "${launch[@]}" "$runner/fineweb_bpb.py" base:d12:2457 "$result/fineweb-bpb.json" "$runner/fingerprints.json"
fi

sha256sum "$base/model_002457.pt" "$base/meta_002457.json" "$base"/optim_002457_rank{0,1,2,3}.pt \
    "$sft/model_000147.pt" "$sft/meta_000147.json" "$sft"/optim_000147_rank{0,1,2,3}.pt \
    > "$result/checkpoints.sha256"
date -Is
