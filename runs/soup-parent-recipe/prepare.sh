#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/preflight.lock"
flock -n 8
if [[ -s $root/source.sha256 ]]; then
    sha256sum --quiet -c "$root/source.sha256"
    exit
fi
mkdir -p "$root"/{selection,shared,logs,runs}
for snapshot in "$w38_original" "$w42" "$w44" "$w50"; do
    sha256sum --quiet -c "$snapshot/source.sha256"
done
sha256sum --quiet -c "$w38_original/inputs.sha256"
ln -sfnT "$w44/nanochat" "$NANOCHAT_BASE_DIR"
cp "$w38_original/selection/512.json" "$root/selection/"
for file in adapter.py boundaries.py combo_reference.py parent_rows.py trainer.py w38_reference.py w41_soup.py w44_reference.py w5-capture.py w5-trainer.py; do
    cp "$w50/shared/$file" "$root/shared/"
done
test "$(stat -c %d "$root")" = "$(stat -c %d "$(dirname "$archive")")"
"$python" "$runner/study.py" preflight "$root" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
sha256sum "$runner/"*.{sh,py} "$root/shared/"*.py "$root/selection/512.json" \
    "$root/preflight.json" "$repo"/scripts/{chat_sft,evaluate}.py "$repo"/nanochat/{gpt,engine,optim}.py \
    "$repo"/tasks/eval_suite.py "$repo"/data/val/{code_val,math_val}.jsonl > "$root/source.sha256"
for script in "$runner/"*.sh; do bash -n "$script"; done
