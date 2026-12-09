#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/train-job-id"
mkdir -p "$root/logs" "$NANOCHAT_BASE_DIR/base_checkpoints"

for arm in pre6977_sft417 pre6857_sft537; do
    base=$parents/$arm/base
    (cd "$base" && sha256sum -c SHA256SUMS)
    for file in tokenizer.pkl token_bytes.pt; do
        cmp "$base/tokenizer/$file" "$marin/nanochat/tokenizer/$file"
    done
    ln -sT -- "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/$arm"
done
ln -sT -- "$marin/nanochat/data" "$NANOCHAT_BASE_DIR/data"
ln -sT -- "$marin/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
"$venv/bin/python" "$runner/verify.py" budget "$root" "$marin"

training=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N 1 -n 1 -c 8 --mem=40G \
    -t 00:40:00 --time-min=00:22:00 --array=0-1 --job-name=fullbudget-sl192 \
    --output="$root/logs/sft-%A_%a.out" --error="$root/logs/sft-%A_%a.err" --wrap="bash $runner/run.sh")
printf '%s\n' "${training%%;*}" | tee "$root/train-job-id"
