#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

case "$SLURM_ARRAY_TASK_ID" in
    0) depth=12; seed=1; step=6977 ;;
    1) depth=12; seed=2; step=6977 ;;
    2) depth=14; seed=1; step=4737 ;;
    3) depth=14; seed=2; step=4737 ;;
    4)
        export NANOCHAT_BASE_DIR=$full/corpus
        "$python" "$runner/heldout_bpb.py" "$root/heldout-bpb.json" \
            "$control_base:6977" "$full/d12/nanochat/base_checkpoints/d12:6977" \
            "$full/d14/nanochat/base_checkpoints/d14:4737"
        exit ;;
    *) exit 2 ;;
esac

arm=d$depth-seed-$seed
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR/base_checkpoints"
ln -sT "$full/d$depth/nanochat/base_checkpoints/d$depth" "$NANOCHAT_BASE_DIR/base_checkpoints/d$depth"
ln -sT "$marin/nanochat/data" "$NANOCHAT_BASE_DIR/data"
ln -sT "$marin/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
cmp "$root/seeded_sft.py" "$control/seeded_sft.py"

export EXTRA="--max-seq-len 192 --seed $seed"
sed -e "s|^export NANOCHAT_BASE_DIR=/scratch/mollagno/nanochat|export NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR|" \
    -e "s/^BASE_TAG=bche_pre2394/BASE_TAG=d$depth/" \
    -e "s/^BASE_STEP=2394$/BASE_STEP=$step/" \
    -e "s|-m scripts.chat_sft --|$root/seeded_sft.py --|" sft_run.slurm > "$out/run.slurm"
bash "$out/run.slurm" "$arm" "$mix"
"$python" analyze.py "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl" > "$out/analysis.txt"
