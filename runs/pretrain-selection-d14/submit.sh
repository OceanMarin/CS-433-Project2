#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared" "$corpus/data"
exec 9>"$root/submit.lock"
flock -n 9
if [[ ! -s $root/preflight.json ]]; then
    sha256sum -c "$check/source.sha256"
    sha256sum -c "$final/source.sha256"
    sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
    cp "$final/shared/"*.py "$root/shared/"
    cp "$runner/../upstream/"*.py "$root/shared/"
    sed '/^# The last seed to finish/,$d' "$runner/../upstream/sft.sh" > "$runner/sft.sh"
    for item in tokenizer data/fineweb data/finemath_fullbudget data/codeparrot_fullbudget data/sft; do
        target=$w2/corpus/$item
        test -e "$target"
        ln -sT "$target" "$corpus/$item" 2>/dev/null || test "$(readlink "$corpus/$item")" = "$target"
    done
    target=$w10/corpus/data/fineweb_selection_rule
    test -s "$target/manifest.json"
    ln -sT "$target" "$corpus/data/fineweb_selection_rule" 2>/dev/null || \
        test "$(readlink "$corpus/data/fineweb_selection_rule")" = "$target"
    (cd "$w10" && awk '$2 ~ /^corpus\/data\/fineweb_selection_rule\//' outputs.sha256 | sha256sum -c -)
    NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
    sha256sum "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" "$repo/nanochat/gpt.py" \
        "$root/shared/"*.py "$runner/"*.sh "$runner/verify.py" > "$root/source.sha256"
    mv -T "$root/preflight.json.tmp" "$root/preflight.json"
fi
common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
if [[ ! -s $root/train-job-id ]]; then
    train=("${common[@]}" --gres=gpu:4 -c32 -t 04:00:00 --array=0-1 --job-name=w10b-d14-pre
           --output="$root/logs/base-%A_%a.log" --wrap="bash $runner/run.sh")
    sbatch --test-only "${train[@]}"
    job=$(sbatch --parsable "${train[@]}")
    printf '%s\n' "${job%%;*}" | tee "$root/train-job-id"
fi
if [[ ! -s $root/sft-job-id ]]; then
    train_job=$(cat "$root/train-job-id")
    sft=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:15:00 --array=0-5%3 --job-name=w10b-d14-sft
         --dependency="afterok:$train_job" --kill-on-invalid-dep=yes
         --output="$root/logs/sft-%A_%a.log" --wrap="bash $runner/sft.sh")
    sbatch --test-only "${sft[@]}"
    job=$(sbatch --parsable "${sft[@]}")
    printf '%s\n' "${job%%;*}" | tee "$root/sft-job-id"
fi
