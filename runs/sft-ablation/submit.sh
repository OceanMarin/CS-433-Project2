#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/results" "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints}
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
for link in "data:$archive/nanochat/data" "tokenizer:$archive/nanochat/tokenizer" \
    "base_checkpoints/$base_tag:$base" "chatsft_checkpoints/cd25:$archive/nanochat/chatsft_checkpoints/cd25"; do
    name=$NANOCHAT_BASE_DIR/${link%%:*}
    target=${link#*:}
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
done
(cd "$base" && sha256sum -c SHA256SUMS)
"$python" "$runner/report.py" preflight "$root" > "$root/preflight.json"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 01:25:00 --time-min=00:45:00 --array=0-4%4 --job-name=sft-ablation \
    --output="$root/logs/sft-%A_%a.out" --error="$root/logs/sft-%A_%a.err" \
    --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
