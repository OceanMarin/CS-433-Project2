#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"
mkdir -p "$root"/{logs,results}
sha256sum --quiet -c "$w25/runner/frozen.sha256"
awk '$2 ~ /\/shared\/|\/scripts\/chat_sft\.py$/ {print}' "$final/source.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
for base in "${bases[@]}"; do
    out=$root/$base/nanochat
    mkdir -p "$out"/{base_checkpoints,chatsft_checkpoints,data}
    base_path=$w2base
    base_tag=d14
    sft=$w25/nanochat/chatsft_checkpoints
    if [[ $base == a ]]; then
        base_path=$w17/nanochat/base_checkpoints/a
        base_tag=a
        sft=$w17/nanochat/chatsft_checkpoints
        test "$(readlink -f "$w17/nanochat/tokenizer")" = "$(readlink -f "$final/nanochat/tokenizer")"
    elif [[ $pair == w21 ]]; then
        source=$w21/$base
        base_tag=$base
        base_path=$source/nanochat/base_checkpoints/$base
        sft=$source/nanochat/chatsft_checkpoints
        test -f "$source/base.done"
        test "$(readlink -f "$source/nanochat/tokenizer")" = "$(readlink -f "$final/nanochat/tokenizer")"
        for seed in 1 2 42; do
            test -f "$source/results/completed-$seed"
            ln -sT "$sft/double-s$seed" "$out/chatsft_checkpoints/double-s$seed"
        done
    fi
    ln -sT "$base_path" "$out/base_checkpoints/$base_tag"
    ln -sT "$final/nanochat/tokenizer" "$out/tokenizer"
    ln -sT "$final/nanochat/data/sft" "$out/data/sft"
    ln -sT "$scout/nanochat/data/rl" "$out/data/rl"
    for seed in 1 2 42; do
        ln -sT "$sft/t-s$seed" "$out/chatsft_checkpoints/t-s$seed"
    done
done
{
    for base in "${bases[@]}"; do
        nano=$root/$base/nanochat
        if [[ $pair == w21 ]]; then
            catalog_dir=/scratch/bche/results/checkpoints/pretraining/anneal-d14/$base/base
            expected=$(awk -v path="$catalog_dir/model_004737.pt" '$2 == path {print $1}' "$runner/base-weights.sha256")
            test "${#expected}" -eq 64
            printf '%s  %s\n' "$expected" "$nano/base_checkpoints/$base/model_004737.pt" | sha256sum --quiet -c -
            printf '%s  %s\n' "$expected" "$nano/base_checkpoints/$base/model_004737.pt"
            sha256sum "$nano/base_checkpoints/$base/meta_004737.json" \
                "$nano"/chatsft_checkpoints/double-s*/meta_001416.json
        else
            sha256sum "$nano"/base_checkpoints/*/{model_004737.pt,meta_004737.json}
        fi
        sha256sum "$nano"/chatsft_checkpoints/t-s*/{model_000025.pt,meta_000025.json}
    done
    sha256sum "$final"/nanochat/tokenizer/{tokenizer.pkl,token_bytes.pt}
    sha256sum "$final"/nanochat/data/sft/{gsm8k,mbpp,tinygsm,metamathqa}/{manifest.json,train.jsonl,val.jsonl}
    sha256sum "$scout"/nanochat/data/rl/{tinygsm,mbpp}/{manifest.json,train.jsonl,val.jsonl}
    sha256sum "$runner"/{prepare,run,setup,submit}.sh "$runner/verify.py" "$w25/runner/frozen.sha256"
    if [[ $pair == w21 ]]; then
        sha256sum "$runner/base-weights.sha256"
    fi
} > "$root/inputs.sha256"
export NANOCHAT_BASE_DIR=$root/${bases[0]}/nanochat
"$python" "$runner/verify.py" preflight "$root" > "$root/preflight.tmp"
mv -T "$root/preflight.tmp" "$root/preflight.json"
cat "$root/preflight.json"
