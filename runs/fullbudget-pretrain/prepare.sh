#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export NANOCHAT_BASE_DIR=$corpus CUDA_VISIBLE_DEVICES=''

mkdir -p "$corpus/data" "$root/manifests"
for entry in "data/fineweb:$historical/data/fineweb" "data/sft:$marin/nanochat/data/sft" "tokenizer:$marin/nanochat/tokenizer"; do
    link=$corpus/${entry%%:*}
    target=${entry#*:}
    if [[ ! -L $link ]]; then ln -sT "$target" "$link"; fi
    test "$(readlink "$link")" = "$target"
done

# The catalog downloader reuses existing raw shards. Copy them to the isolated build directory.
if [[ -d $historical/raw && ! -d $corpus/raw ]]; then cp -a --reflink=auto "$historical/raw" "$corpus/raw"; fi
"$python" -m scripts.prepare_data --config "$config" --only finemath_fullbudget,codeparrot_fullbudget \
    --num-workers "${SLURM_CPUS_PER_TASK:-5}"
"$python" "$runner/verify.py" inputs "$root"
