#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/preflight.lock"
flock -n 8
test ! -e "$root/source.sha256"
mkdir -p "$root"/{selection,shared,logs,runs} "$archive"
for snapshot in "$original" "$control" "$magicoder" "$w42" "$w44"; do
    sha256sum --quiet -c "$snapshot/source.sha256"
done
sha256sum --quiet -c "$original/inputs.sha256"
ln -sT "$magicoder/nanochat" "$NANOCHAT_BASE_DIR"
cp "$magicoder/selection/512.json" "$root/selection/"
cp "$control/runner/"{adapter,boundaries,parent_rows}.py "$root/shared/"
cp "$control/shared/"{trainer,combo_reference,w5-trainer,w5-capture}.py "$root/shared/"
cp "$control/runner/report.py" "$root/shared/w38_reference.py"
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
"$python" "$runner/report.py" preflight "$root" "$control" "$magicoder" "$w42" "$w44" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
"$python" "$runner/report.py" archive-reused "$root" "$archive"
sha256sum "$runner/"*.sh "$runner/report.py" "$root/shared/"*.py "$root/selection/512.json" \
    "$root/preflight.json" "$repo"/scripts/{chat_sft,evaluate}.py "$repo"/nanochat/{gpt,engine,optim}.py \
    "$repo"/tasks/eval_suite.py "$repo"/data/val/{code_val,math_val}.jsonl > "$root/source.sha256"
