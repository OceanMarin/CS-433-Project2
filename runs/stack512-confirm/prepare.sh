#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{shared,selection,runs,logs,results}
exec 8>"$root/preflight.lock"
flock -n 8
test ! -e "$root/preflight.json"
for snapshot in "$original" "$supplement"; do
    sha256sum --quiet -c "$snapshot/source.sha256"
done
sha256sum --quiet -c "$original/inputs.sha256"
awk '$2 ~ /\/model_004737.pt$/ {print}' "$original/inputs.sha256" | tee "$root/base-weights.sha256"
for file in adapter.py boundaries.py parent_rows.py; do
    cmp "$original/runner/$file" "$supplement/runner/$file"
    cp "$original/runner/$file" "$root/shared/$file"
done
for file in trainer.py combo_reference.py w5-capture.py w5-trainer.py; do
    cmp "$original/shared/$file" "$supplement/shared/$file"
    cp "$original/shared/$file" "$root/shared/$file"
done
cp "$supplement/runner/report.py" "$root/shared/w38_reference.py"
cp "$original/selection/512.json" "$root/selection/"
ln -sT "$original/nanochat" "$NANOCHAT_BASE_DIR" 2>/dev/null ||
    test "$(readlink "$NANOCHAT_BASE_DIR")" = "$original/nanochat"
test "$(stat -c %d "$root")" = "$(stat -c %d "$(dirname "$archive")")"
"$python" "$runner/report.py" preflight "$root" "$original" "$supplement" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
sha256sum "$runner/"*.sh "$runner/report.py" "$root/shared/"*.py "$root/selection/512.json" \
    "$root/preflight.json" "$repo"/scripts/{chat_sft,evaluate}.py "$repo"/nanochat/{gpt,engine,optim}.py \
    "$repo"/tasks/eval_suite.py "$repo"/data/val/{code_val,math_val}.jsonl \
    "$original/inputs.sha256" "$original/source.sha256" "$supplement/source.sha256" > "$root/source.sha256"
