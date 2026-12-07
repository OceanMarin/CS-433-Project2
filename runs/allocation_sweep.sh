#!/usr/bin/env bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1

if [[ $# != 6 ]]; then
    echo "usage: $0 ARM_OR_SFT_STEPS DATA_CACHE SCRATCH_ROOT RESULTS_ROOT VENV NPROC" >&2
    exit 2
fi

arm=$1
data_cache=$2
scratch_root=$3
results_root=$4
venv=$5
nproc=$6

total_steps=2604
case "$arm" in
    0) sft_steps=42 ;;
    1) sft_steps=84 ;;
    2) sft_steps=168 ;;
    3) sft_steps=336 ;;
    126|147|189|210) sft_steps=$arm ;;
    417|477|537) sft_steps=$arm; total_steps=7394 ;;
    *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
pretrain_steps=$((total_steps - sft_steps))
tag="pre${pretrain_steps}_sft${sft_steps}"
results="$results_root/$tag"
export NANOCHAT_BASE_DIR="$scratch_root/$tag"
export HF_HOME="$NANOCHAT_BASE_DIR/hf-cache"
mkdir -p -- "$results" "$NANOCHAT_BASE_DIR"
for item in data tokenizer; do
    if [[ ! -L "$NANOCHAT_BASE_DIR/$item" ]]; then
        ln -s -- "$data_cache/$item" "$NANOCHAT_BASE_DIR/$item"
    fi
    [[ "$(readlink -- "$NANOCHAT_BASE_DIR/$item")" == "$data_cache/$item" ]]
done

python="$venv/bin/python"
launch=("$python" -m torch.distributed.run --standalone "--nproc_per_node=$nproc" -m)
date -Is
git rev-parse HEAD
printf 'Pretraining: %s steps; SFT: %s steps\n' "$pretrain_steps" "$sft_steps"

"${launch[@]}" scripts.base_train -- \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/baseline.json --device-batch-size=32 --batch-size=512 \
    "--num-iterations=$pretrain_steps" --model-tag=d12

"${launch[@]}" scripts.chat_sft -- \
    --model-tag=d12 --output-tag=d12 --fixed-steps "--num-iterations=$sft_steps" \
    --mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 --device-batch-size=32 --batch-size=512 \
    --val-every=0

"${launch[@]}" scripts.evaluate -- --model sft:d12 \
    --output "$results/evaluation.json" --save-outputs "$results/predictions.jsonl"

printf -v sft_meta 'meta_%06d.json' "$sft_steps"
cp -- "$NANOCHAT_BASE_DIR/chatsft_checkpoints/d12/$sft_meta" "$results/checkpoint-metadata.json"
"$python" - "$results" "$pretrain_steps" "$sft_steps" <<'PY'
import json
import math
from pathlib import Path
import sys

results = Path(sys.argv[1])
expected_steps = dict(zip(("base_train", "sft"), map(int, sys.argv[2:])))
evaluation = json.loads((results / "evaluation.json").read_text())
ledger = json.loads((results / "checkpoint-metadata.json").read_text())["compute_ledger"]
assert {entry["stage"]: entry["step"] for entry in ledger["stages"]} == expected_steps
assert all(entry["tokens"] == entry["step"] * 524_288 for entry in ledger["stages"])
expected_flops = sum(expected_steps.values()) * 405_721_225_101_312
assert math.isclose(ledger["train_flops"], expected_flops, rel_tol=1e-12)
assert evaluation["budget"]["total_flops"] == ledger["train_flops"]
assert ledger["train_flops"] <= evaluation["budget"]["budget_flops"]
assert evaluation["summary"]["num_problems"] == 638
print("Verified expected per-stage steps, matched training FLOPs and full validation suite.")
PY
date -Is
