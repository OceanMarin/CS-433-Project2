#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
mkdir -p "$root/logs" "$root/results" "$NANOCHAT_BASE_DIR/"{base_checkpoints,chatsft_checkpoints}
(cd "$base" && sha256sum -c SHA256SUMS)
sha256sum -c "$runner/protected.sha256"
for file in tokenizer.pkl token_bytes.pt; do
    cmp "$base/tokenizer/$file" "$marin/nanochat/tokenizer/$file"
done
for seed in 1 2 42; do
    link="$NANOCHAT_BASE_DIR/chatsft_checkpoints/seed-$seed"
    ln -sfnT -- "$archived/nanochat/chatsft_checkpoints/seed-$seed" "$link"
    for step in 000675 000725 000800 000871; do
        test -s "$link/model_$step.pt"
        test -s "$link/meta_$step.json"
    done
done
ln -sfnT -- "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag"
ln -sfnT -- "$marin/nanochat/data" "$NANOCHAT_BASE_DIR/data"
ln -sfnT -- "$marin/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
test -s "$ablation/runner/seeded_sft.py"
cp "$ablation/runner/seeded_sft.py" "$root/seeded_sft.py"
cp "$ablation/runner/report.py" "$root/ablation_report.py"
sha256sum "$repo/scripts/chat_sft.py" "$root/seeded_sft.py" "$root/ablation_report.py" > "$root/trainer.sha256"
"$python" "$runner/report.py" preflight "$root"

job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N 1 -n 1 -c 8 --mem=40G \
    -t 00:45:00 --array=0-14%6 --job-name=sft-schedule \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
