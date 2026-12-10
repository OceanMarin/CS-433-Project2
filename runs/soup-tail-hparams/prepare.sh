#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{shared,logs,runs,results} "$archive"
exec 8>"$root/preflight.lock"
flock -n 8
if [[ -s $root/source.sha256 ]]; then
    sha256sum --quiet -c "$root/source.sha256"
    exit 0
fi
for snapshot in "$w38_orig" "$w38" "$w50"; do
    sha256sum --quiet -c "$snapshot/source.sha256"
done
sha256sum --quiet -c "$w38_orig/inputs.sha256"
mkdir -p "$root/nanochat"
for item in tokenizer data base_checkpoints; do
    ln -sfn "$(readlink -f "$w50/nanochat/$item")" "$root/nanochat/$item"
done
cp "$w50/shared/"*.py "$root/shared/"
cp "$w50/runner/report.py" "$root/shared/w50_reference.py"
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
"$python" "$runner/study.py" "$root" preflight > "$root/plan.tmp"
mv "$root/plan.tmp" "$root/plan.json"
sha256sum "$runner/"*.{sh,py} "$root/shared/"*.py "$root/plan.json" "$w50/preflight.json" \
    "$repo"/scripts/{chat_sft,evaluate}.py "$repo"/nanochat/{gpt,engine,optim}.py \
    "$repo"/tasks/eval_suite.py "$repo"/data/val/{code_val,math_val}.jsonl > "$root/source.sha256"
for script in "$runner/"*.sh; do
    bash -n "$script"
done
