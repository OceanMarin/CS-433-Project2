#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
depth=${1:?Expected d12 or d14}
case "$depth" in d12) throttle=3 ;; d14) throttle=1 ;; *) exit 2 ;; esac
test -e "$pretrain/$depth/base.done"
out=$root/$depth
mkdir -p "$out/logs" "$out/results" "$out/nanochat/base_checkpoints"
export NANOCHAT_BASE_DIR=$out/nanochat
exec 8>"$out/submit.lock"
flock -n 8
test ! -e "$out/job-id"
sha256sum -c "$root/source.sha256"
for item in tokenizer.pkl token_bytes.pt; do
    cmp "$pretrain/$depth/nanochat/tokenizer/$item" "$marin/nanochat/tokenizer/$item"
done
for pair in "base_checkpoints/$depth:$pretrain/$depth/nanochat/base_checkpoints/$depth" \
    "data:$marin/nanochat/data" "tokenizer:$marin/nanochat/tokenizer"; do
    link=$NANOCHAT_BASE_DIR/${pair%%:*}
    target=${pair#*:}
    ln -sT -- "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
done
"$python" "$runner/report.py" preflight "$root" "$depth" > "$out/preflight.json"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 01:00:00 --array="0-2%$throttle" --job-name="base-selection-$depth" \
    --output="$out/logs/%A_%a.out" --error="$out/logs/%A_%a.err" --wrap="bash $runner/run.sh $depth")
printf '%s\n' "${job%%;*}" | tee "$out/job-id"
