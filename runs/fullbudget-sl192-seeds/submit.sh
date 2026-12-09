#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
mkdir -p "$root/logs" "$NANOCHAT_BASE_DIR/"{base_checkpoints,chatsft_checkpoints,results}
(cd "$base" && sha256sum -c SHA256SUMS)
for file in tokenizer.pkl token_bytes.pt; do cmp "$base/tokenizer/$file" "$marin/nanochat/tokenizer/$file"; done
for step in 500 600 700 800 871; do
    printf -v number '%06d' "$step"
    for file in "model_$number.pt" "meta_$number.json"; do
        test -s "$original/nanochat/chatsft_checkpoints/pre6977_sft417/$file"
    done
done
ln -sT -- "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/pre6977_sft417"
ln -sT -- "$original/nanochat/chatsft_checkpoints/pre6977_sft417" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/seed-42"
ln -sT -- "$marin/nanochat/data" "$NANOCHAT_BASE_DIR/data"
ln -sT -- "$marin/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
"$venv/bin/python" "$runner/adapt_seed.py" scripts/chat_sft.py "$root/seeded_sft.py"
sha256sum "$repo/scripts/chat_sft.py" "$root/seeded_sft.py" > "$root/trainer.sha256"
"$venv/bin/python" "$root/seeded_sft.py" --help > "$root/trainer-help.txt"
grep -q -- '--seed SEED' "$root/trainer-help.txt"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N 1 -n 1 -c 8 --mem=40G \
    -t 00:40:00 --time-min=00:22:00 --array=0-2 --job-name=sl192-seeds \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
