#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared"
exec 9>"$root/submit.lock"
flock -n 9

if [[ ! -s $root/preflight.json ]]; then
    sha256sum -c "$w10b/source.sha256"
    cp "$w10b/shared/"*.py "$root/shared/"
    # The deployed W10b runner maps one seed list to one array. Supply the gated list as arguments.
    test "$(grep -Fxc 'seeds=(1 2 42)' "$w10b/runner/sft.sh")" = 1
    sed 's/^seeds=(1 2 42)$/seeds=("$@")/' "$w10b/runner/sft.sh" > "$runner/sft.sh"
    export NANOCHAT_BASE_DIR=$corpus
    "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
    sha256sum "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" "$repo/nanochat/gpt.py" \
        "$root/shared/"*.py "$runner/"*.sh "$runner/"*.py > "$root/source.sha256"
    mv -T "$root/preflight.json.tmp" "$root/preflight.json"
fi

phase=${1:-screen}
shift || true
case "$phase" in
    screen) tags=(a-s42 b-s42 c-s42 d-s42); seeds=(1 2 42) ;;
    extend) tags=("$@"); seeds=(3 4) ;;
    replicate) tags=("$@"); seeds=(1 2 42 3 4) ;;
    *) exit 2 ;;
esac
common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
for tag in "${tags[@]}"; do
    case "$phase:$tag" in
        screen:[abcd]-s42|extend:[abcd]-s42|replicate:[abcd]-s123) ;;
        *) exit 2 ;;
    esac
    out=$root/$tag
    mkdir -p "$out/nanochat"
    for item in data tokenizer; do
        link=$out/nanochat/$item
        ln -sT "$corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$corpus/$item"
    done
    if [[ $phase != extend && ! -s $out/train-job-id ]]; then
        train=("${common[@]}" --gres=gpu:4 -c32 -t 04:30:00 --job-name="w19-pre-$tag"
               --output="$root/logs/base-$tag-%j.log" --wrap="W19_ARM=$tag bash $runner/pretrain.sh")
        sbatch --test-only "${train[@]}"
        job=$(sbatch --parsable "${train[@]}")
        printf '%s\n' "${job%%;*}" | tee "$out/train-job-id"
    fi
    if [[ ! -s $out/$phase-job-id ]]; then
        dep=()
        if [[ ! -e $out/base.done ]]; then
            dep=(--dependency="afterok:$(cat "$out/train-job-id")" --kill-on-invalid-dep=yes)
        fi
        sft=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:15:00
             --array="0-$(("${#seeds[@]}" - 1))%3" --job-name="w19-$phase-$tag"
             --output="$root/logs/sft-$tag-%A_%a.log" "${dep[@]}"
             --wrap="W19_ARM=$tag bash $runner/sft.sh ${seeds[*]}")
        sbatch --test-only "${sft[@]}"
        job=$(sbatch --parsable "${sft[@]}")
        printf '%s\n' "${job%%;*}" | tee "$out/$phase-job-id"
    fi
done
