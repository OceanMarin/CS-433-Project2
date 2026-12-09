#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/results" "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
sha256sum -c "$schedule/runner/protected.sha256"
for file in tokenizer.pkl token_bytes.pt; do
    cmp "$base/tokenizer/$file" "$marin/nanochat/tokenizer/$file"
done
for link in "data:$marin/nanochat/data" "tokenizer:$marin/nanochat/tokenizer"; do
    ln -sT -- "${link#*:}" "$NANOCHAT_BASE_DIR/${link%%:*}" 2>/dev/null ||
        test "$(readlink "$NANOCHAT_BASE_DIR/${link%%:*}")" = "${link#*:}"
done
for seed in 1 2 42; do
    tag=double-s$seed
    target=$schedule/nanochat/chatsft_checkpoints/$tag
    link=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
    ln -sT -- "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
    test -s "$link/model_001742.pt"
done
cp "$calculator/runner/trainer.py" "$root/w5-trainer.py"
cp "$calculator/runner/capture.py" "$root/w5-capture.py"
sha256sum "$repo/scripts/chat_sft.py" "$root/w5-trainer.py" "$root/w5-capture.py" "$runner/trainer.py" > "$root/trainer.sha256"
"$python" "$runner/report.py" preflight "$root" > "$root/preflight.json"
parent_job=$(cat "$schedule/job-id")
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 00:30:00 --array=0-5%4 --job-name=sft-combo \
    --dependency="afterok:${parent_job}_3:${parent_job}_4:${parent_job}_5" --kill-on-invalid-dep=yes \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
