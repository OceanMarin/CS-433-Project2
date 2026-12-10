#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/plan.json"
for manifest in "$w41b/source.sha256" "$w41b/budget.sha256" "$w42/source.sha256" "$w44/source.sha256"; do
    sha256sum --quiet -c "$manifest"
done
awk '$2 ~ /base_checkpoints\/w2\/|\/data\/sft\/|\/tokenizer\// {print}' "$w38/inputs.sha256" > "$root/inputs.sha256"
test -s "$root/inputs.sha256"
magicoder=$(readlink -f "$w44/nanochat/data/sft/magicoder")
grep -F "$magicoder/" "$scratch/cs433-mbpp-lift-w37-magicoder512/source.sha256" >> "$root/inputs.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
mkdir -p "$root"/{logs,results,runs} "$root/nanochat"/{data/sft,base_checkpoints} "$archive"
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
ln -sT "$w42/nanochat/tokenizer" "$root/nanochat/tokenizer"
ln -sT "$(readlink -f "$w38/nanochat/base_checkpoints/w2")" "$root/nanochat/base_checkpoints/w2"
for name in gsm8k mbpp tinygsm metamathqa; do
    ln -sT "$(readlink -f "$w42/nanochat/data/sft/$name")" "$root/nanochat/data/sft/$name"
done
ln -sT "$magicoder" "$root/nanochat/data/sft/magicoder"
"$python" "$runner/study.py" "$root" prepare
sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$w41b/runner/design.py" \
    "$w41/runner/"{soup,report}.py "$w42/shared/"{trainer,adapter,parent_rows,boundaries,w5-trainer}.py \
    "$w44/shared/w5-trainer.py" "$w44/selection/512.json" "$w42/selection/512.json" \
    "$repo/scripts/evaluate.py" "$repo/scripts/chat_sft.py" "$root/inputs.sha256" > "$root/source.sha256"
for script in "$runner/"*.sh; do bash -n "$script"; done
