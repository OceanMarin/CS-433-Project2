#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/plan.json"
for manifest in "$w41b/source.sha256" "$w42/source.sha256" "$w44/source.sha256"; do
    sha256sum --quiet -c "$manifest"
done
awk '$2 ~ /base_checkpoints\/(s123|w2)\/|\/data\/sft\/|\/tokenizer\// {print}' "$w38/inputs.sha256" |
    sha256sum --quiet -c -
magicoder=$(readlink -f "$w44/nanochat/data/sft/magicoder")
grep -F "$magicoder/" "$scratch/cs433-mbpp-lift-w37-magicoder512/source.sha256" > "$root/magicoder.sha256"
sha256sum --quiet -c "$root/magicoder.sha256"
mkdir -p "$root"/{logs,results,branches} "$NANOCHAT_BASE_DIR"/{chatsft_checkpoints,data/sft}
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
ln -sT "$w42/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sT "$w38/nanochat/base_checkpoints" "$NANOCHAT_BASE_DIR/base_checkpoints"
for name in gsm8k mbpp tinygsm metamathqa; do
    ln -sT "$w42/nanochat/data/sft/$name" "$NANOCHAT_BASE_DIR/data/sft/$name"
done
ln -sT "$magicoder" "$NANOCHAT_BASE_DIR/data/sft/magicoder"
"$python" "$runner/study.py" "$root" prepare
sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$w41b/runner/design.py" \
    "$w41/runner/"{soup,report}.py "$w42/shared/"{trainer,adapter,parent_rows,boundaries,w5-trainer}.py \
    "$w44/shared/w5-trainer.py" "$w44/selection/512.json" "$w42/selection/512.json" > "$root/source.sha256"
