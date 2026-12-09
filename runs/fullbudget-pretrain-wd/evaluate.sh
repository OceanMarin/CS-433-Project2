#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/base-verified.json"

case "$SLURM_ARRAY_TASK_ID" in
    0) seed=1 ;;
    1) seed=2 ;;
    2) seed=42 ;;
    3)
        export NANOCHAT_BASE_DIR=$full/corpus
        "$python" -c 'import sys; import heldout_bpb; heldout_bpb.MODELS = ("fineweb-wd025",); heldout_bpb.main(*sys.argv[1:])' \
            "$root/heldout-bpb.json" "$base:6977"
        exit ;;
    *) exit 2 ;;
esac

arm=seed-$seed
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR/base_checkpoints"
ln -sT "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/d12"
ln -sT "$marin/nanochat/data" "$NANOCHAT_BASE_DIR/data"
ln -sT "$marin/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
cmp "$root/seeded_sft.py" "$control/seeded_sft.py"
export EXTRA="--max-seq-len 192 --seed $seed"
sed -e "s|^export NANOCHAT_BASE_DIR=/scratch/mollagno/nanochat|export NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR|" \
    -e 's/^BASE_TAG=bche_pre2394/BASE_TAG=d12/' \
    -e 's/^BASE_STEP=2394$/BASE_STEP=6977/' \
    -e "s|-m scripts.chat_sft --|$root/seeded_sft.py --|" sft_run.slurm > "$out/run.slurm"
bash "$out/run.slurm" "$arm" "$mix"
"$python" analyze.py "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl" > "$out/analysis.txt"
