#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
transfer=$HOME/.cs433-transfer/$(basename "$root")
exec 9>"$root/submit-arms.lock"
flock -n 9
if [[ ! -s $root/arms.json ]]; then
    sha256sum -c "$root/source.sha256"
    (cd "$transfer" && sha256sum -c corpus.tar.sha256)
    tar -xf "$transfer/corpus.tar" -C "$root"
    (cd "$root" && sha256sum -c outputs.sha256)
    for item in tokenizer data/fineweb data/finemath_fullbudget data/codeparrot_fullbudget data/sft; do
        target=$w2/corpus/$item
        test -e "$target"
        link=$root/corpus/$item
        ln -sT "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
    done
    sed -e 's/^seeds=(1 2 42)$/seeds=(1 2 42 3 4)/' \
        -e 's/^arm=.*$/arm=${arms[0]}/' -e 's/^seed=.*$/seed=${seeds[index]}/' \
        "$w10b/runner/sft.sh" > "$runner/sft-arms.sh"
    grep -Fx 'seeds=(1 2 42 3 4)' "$runner/sft-arms.sh"
    printf '%s\n' '#!/usr/bin/env bash' 'set -euo pipefail' \
        "sha256sum -c '$root/arm-source.sha256'" "exec bash '$runner/sft-arms.sh'" > "$runner/sft-checked.sh"
    sha256sum "$repo/scripts/base_train.py" "$root/source.sha256" "$runner/"{base.py,train.sh,sft-arms.sh} \
        > "$root/arm-source.sha256"
    NANOCHAT_BASE_DIR=$root/corpus "$python" "$runner/base.py" plan "$root" > "$root/arms.json.tmp"
    mv -T "$root/arms.json.tmp" "$root/arms.json"
fi

for arm in "$@"; do
    case "$arm" in a|b|a-s123|b-s123) ;; *) exit 2 ;; esac
    mkdir -p "$root/$arm"
    common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --export="ALL,W17_ARM=$arm")
    receipt=$root/$arm/train-job-id
    if [[ ! -s $receipt ]]; then
        args=("${common[@]}" --gres=gpu:4 -c32 -t 03:30:00 --job-name="w17-$arm-pre"
              --output="$root/logs/$arm-base-%j.log" --wrap="bash $runner/train.sh")
        sbatch --test-only "${args[@]}"
        job=$(sbatch --parsable "${args[@]}")
        printf '%s\n' "${job%%;*}" | tee "$receipt"
    fi
    dependency=$(cat "$receipt")
    receipt=$root/$arm/sft-job-id
    if [[ ! -s $receipt ]]; then
        args=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:15:00 --array=0-4%3
              --job-name="w17-$arm-sft" --dependency="afterok:$dependency" --kill-on-invalid-dep=yes
              --output="$root/logs/$arm-sft-%A_%a.log" --wrap="bash $runner/sft-checked.sh")
        sbatch --test-only "${args[@]}"
        job=$(sbatch --parsable "${args[@]}")
        printf '%s\n' "${job%%;*}" | tee "$receipt"
    fi
done
