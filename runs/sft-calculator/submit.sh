#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
mkdir -p "$root"/{logs,results} "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints}
link() {
    ln -sT -- "$2" "$1" 2>/dev/null || test "$(readlink "$1")" = "$2"
}
(cd "$base" && sha256sum -c SHA256SUMS)
for file in tokenizer.pkl token_bytes.pt; do
    cmp "$base/tokenizer/$file" "$marin/nanochat/tokenizer/$file"
done
link "$NANOCHAT_BASE_DIR/data" "$marin/nanochat/data"
link "$NANOCHAT_BASE_DIR/tokenizer" "$marin/nanochat/tokenizer"
link "$NANOCHAT_BASE_DIR/base_checkpoints/pre6977_sft417" "$base"
for seed in 1 2 42; do
    link "$NANOCHAT_BASE_DIR/chatsft_checkpoints/seed-$seed" "$control/nanochat/chatsft_checkpoints/seed-$seed"
done
"$python" "$runner/report.py" preflight "$root" > "$root/preflight.json"
sha256sum scripts/{chat_sft,evaluate}.py solvers/default.py "$runner/"{trainer,capture,report}.py > "$root/source.sha256"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 00:48:00 --time-min=00:26:00 --array=0-11%6 --job-name=sft-calculator \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
