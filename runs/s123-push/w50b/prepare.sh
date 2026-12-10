#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{shared,runs,logs}
exec 8>"$root/preflight.lock"
flock -n 8
if [[ -s $root/source.sha256 ]]; then
    sha256sum --quiet -c "$root/source.sha256"
    exit
fi
for source in "$w50" "$w42" "$w41"; do sha256sum --quiet -c "$source/source.sha256"; done
cmp "$w50/shared/order-trainer.py" "$w41/order-trainer.py"
cmp "$w50/shared/w41_soup.py" "$w41/runner/soup.py"
for file in adapter trainer w5-capture; do
    cmp "$w50/shared/$file.py" "$w42/shared/$file.py"
done
cp "$w50/shared/"*.py "$root/shared/"
cp "$w50/runner/report.py" "$root/shared/w50_reference.py"
cp "$w42/runner/report.py" "$root/shared/w42_reference.py"
test "$(stat -c %d "$root")" = "$(stat -c %d "$(dirname "$W50_ARCHIVE")")"
"$python" "$runner/study.py" preflight "$root" > "$root/plan.tmp"
mv "$root/plan.tmp" "$root/plan.json"
sha256sum "$runner/"*.sh "$runner/study.py" "$root/shared/"*.py "$root/plan.json" \
    "$w50/preflight.json" "$w42/preflight.json" "$repo"/scripts/{chat_sft,evaluate}.py \
    "$repo"/nanochat/{gpt,engine,optim}.py "$repo"/tasks/eval_suite.py \
    "$repo"/data/val/{code_val,math_val}.jsonl > "$root/source.sha256"
