#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

transfer=$HOME/.cs433-transfer/$(basename "$root")
mkdir -p "$root/logs" "$root/shared"
exec 9>"$root/submit.lock"
flock -n 9
if [[ ! -s $root/preflight.json ]]; then
    (cd "$transfer" && sha256sum -c corpus.tar.sha256)
    tar -xf "$transfer/corpus.tar" -C "$root"
    (cd "$root" && sha256sum -c outputs.sha256)
    for item in tokenizer data/fineweb data/finemath_fullbudget data/codeparrot_fullbudget data/sft; do
        target=$w2/corpus/$item
        test -e "$target"
        ln -sT "$target" "$corpus/$item" 2>/dev/null || test "$(readlink "$corpus/$item")" = "$target"
    done
    # Use the exact source and measurement programs from the successful W10 d12 runs.
    head -n 6 "$w10/source.sha256" | sha256sum -c -
    cp "$w10/shared/"{bpb,seeded_sft,trainer,w5-trainer,combo_reference}.py "$root/shared/"
    sha256sum "$root/shared/"*.py "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" \
        "$runner/"{run.sh,sft.sh,verify.py,membership.py} > "$root/source.sha256"
    NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
    mv -T "$root/preflight.json.tmp" "$root/preflight.json"
fi

common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
if [[ ! -s $root/train-job-id ]]; then
    train=("${common[@]}" --gres=gpu:4 -c32 -t 04:00:00 --array=0-2%3 --job-name=w12-ablation-pre
           --output="$root/logs/pre-%A_%a.log" --wrap="bash $runner/run.sh")
    sbatch --test-only "${train[@]}"
    job=$(sbatch --parsable "${train[@]}")
    printf '%s\n' "${job%%;*}" | tee "$root/train-job-id"
fi
if [[ ! -s $root/sft-job-id ]]; then
    train_job=$(cat "$root/train-job-id")
    sft=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:00:00 --array=0-8%3 --job-name=w12-ablation-sft
         --dependency="afterok:$train_job" --kill-on-invalid-dep=yes
         --output="$root/logs/sft-%A_%a.log" --wrap="bash $runner/sft.sh")
    sbatch --test-only "${sft[@]}"
    job=$(sbatch --parsable "${sft[@]}")
    printf '%s\n' "${job%%;*}" | tee "$root/sft-job-id"
fi
