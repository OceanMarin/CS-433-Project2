#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared" "$corpus/data"
exec 9>"$root/submit.lock"
flock -n 9
if [[ ! -s $root/preflight.json ]]; then
    sha256sum -c "$w10b/source.sha256"
    cp "$w10b/shared/"*.py "$root/shared/"
    sed -e 's/^seeds=(1 2 42)$/seeds=(1 2 42 3 4)/' \
        -e 's|^arm=.*$|arm=${arms[index / ${#seeds[@]}]}|' \
        -e 's|^seed=.*$|seed=${seeds[index % ${#seeds[@]}]}|' \
        "$w10b/runner/sft.sh" > "$runner/sft.sh"
    grep -Fx 'seeds=(1 2 42 3 4)' "$runner/sft.sh"
    for item in tokenizer data/fineweb data/finemath_fullbudget data/codeparrot_fullbudget data/sft; do
        target=$w2/corpus/$item
        test -e "$target"
        ln -sT "$target" "$corpus/$item" 2>/dev/null || test "$(readlink "$corpus/$item")" = "$target"
    done
    (cd "$root" && sha256sum -c outputs.sha256)
    NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
    sha256sum "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" "$repo/nanochat/gpt.py" \
        "$root/shared/"*.py "$runner/setup.sh" "$runner/run.sh" "$runner/sft.sh" "$runner/verify.py" \
        > "$root/source.sha256"
    mv -T "$root/preflight.json.tmp" "$root/preflight.json"
fi
common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
if [[ ${W18_SINGLE_ARM:-} ]]; then
    [[ $W18_SINGLE_ARM == A-s123 || $W18_SINGLE_ARM == B-s123 ]]
fi
for arm in "${arms[@]}"; do
    exports=ALL,W18_SINGLE_ARM=$arm
    if [[ ! -s $root/train-job-id-$arm ]]; then
        train=("${common[@]}" --gres=gpu:4 -c32 -t 04:00:00 --array=0
               --job-name="w18-pre-$arm" --export="$exports" --output="$root/logs/base-%A_%a.log"
               --wrap="bash $runner/run.sh")
        sbatch --test-only "${train[@]}"
        job=$(sbatch --parsable "${train[@]}")
        printf '%s\n' "${job%%;*}" | tee "$root/train-job-id-$arm"
    fi
    if [[ ! -s $root/sft-job-id-$arm ]]; then
        train_job=$(cat "$root/train-job-id-$arm")
        sft=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:15:00 --array=0-4%3
             --job-name="w18-sft-$arm" --export="$exports" --dependency="afterok:$train_job" --kill-on-invalid-dep=yes
             --output="$root/logs/sft-%A_%a.log" --wrap="bash $runner/sft.sh")
        sbatch --test-only "${sft[@]}"
        job=$(sbatch --parsable "${sft[@]}")
        printf '%s\n' "${job%%;*}" | tee "$root/sft-job-id-$arm"
    fi
done
