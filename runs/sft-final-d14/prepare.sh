#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
control=${1:-/scratch/bche/cs433-base-selection-9796ab9/d14}
read -r base_tag base_step < <("$python" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["base_ledger"]["stages"][0]["model_tag"], p["base_step"])' "$control/preflight.json")
base_dir=${2:-$(readlink -f "$control/nanochat/base_checkpoints/$base_tag")}
test -d "$base_dir"
test -s "$base_dir/model_$(printf '%06d' "$base_step").pt"
cmp "$control/nanochat/tokenizer/tokenizer.pkl" "$marin/nanochat/tokenizer/tokenizer.pkl"
cmp "$control/nanochat/tokenizer/token_bytes.pt" "$marin/nanochat/tokenizer/token_bytes.pt"
mkdir -p "$root/shared" "$root/logs" "$root/results" "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints,data/sft}
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"

link() {
    local name=$1 target=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}
link "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag" "$base_dir"
link "$NANOCHAT_BASE_DIR/tokenizer" "$control/nanochat/tokenizer"
for name in gsm8k mbpp tinygsm metamathqa; do
    link "$NANOCHAT_BASE_DIR/data/sft/$name" "$control/nanochat/data/sft/$name"
done
link "$NANOCHAT_BASE_DIR/data/sft/magicoder_broad" "$code/nanochat/data/sft/magicoder_broad"
for seed in 1 2 42; do
    link "$NANOCHAT_BASE_DIR/chatsft_checkpoints/double-s$seed" "$control/nanochat/chatsft_checkpoints/double-s$seed"
done
sha256sum -c "$combo/trainer.sha256"
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
cp "$combo/runner/trainer.py" "$root/shared/trainer.py"
cp "$combo/runner/report.py" "$root/shared/combo_reference.py"
cp "$combo/w5-trainer.py" "$root/shared/w5-trainer.py"
cp "$combo/w5-capture.py" "$root/shared/w5-capture.py"
sha256sum "$repo/scripts/chat_sft.py" "$root/shared/"*.py "$runner/"*.sh "$runner/report.py" > "$root/source.sha256"
"$python" "$runner/report.py" preflight "$root" "$control" "$base_tag" "$base_step" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
