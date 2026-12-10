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
for snapshot in "$original" "$w38" "$w41" "$w44"; do
    sha256sum --quiet -c "$snapshot/source.sha256"
done
sha256sum --quiet -c "$original/inputs.sha256"
ln -sT "$w44/nanochat" "$NANOCHAT_BASE_DIR"
cp "$w44/selection/512.json" "$root/selection/"
for file in adapter boundaries parent_rows; do
    cmp "$w38/runner/$file.py" "$w44/shared/$file.py"
    cp "$w38/runner/$file.py" "$root/shared/"
done
for file in trainer combo_reference w5-trainer w5-capture; do
    cmp "$w38/shared/$file.py" "$w44/shared/$file.py"
    cp "$w38/shared/$file.py" "$root/shared/"
done
# W50's independent tails write strict runtime receipts under their own tags.
sed 's/directory \/ ("tail" if tail else "parent")/directory \/ tag/' \
    "$w38/runner/report.py" > "$root/shared/w38_reference.py"
cp "$w44/runner/report.py" "$root/shared/w44_reference.py"
cp "$w41/runner/soup.py" "$root/shared/w41_soup.py"
test "$(grep -Ec 'torch(\.cuda)?\.manual_seed\(options\.seed\)' "$root/shared/w5-trainer.py")" = 2
sed -e 's/torch\.manual_seed(options.seed)/torch.manual_seed(42)/' \
    -e 's/torch\.cuda\.manual_seed(options.seed)/torch.cuda.manual_seed(42)/' \
    "$root/shared/w5-trainer.py" > "$root/shared/order-trainer.py"
test "$(stat -c %d "$root")" = "$(stat -c %d "$(dirname "$archive")")"
"$python" "$runner/report.py" preflight "$root" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
sha256sum "$runner/"*.sh "$runner/report.py" "$root/shared/"*.py "$root/selection/512.json" \
    "$root/preflight.json" "$repo"/scripts/{chat_sft,evaluate}.py "$repo"/nanochat/{gpt,engine,optim}.py \
    "$repo"/tasks/eval_suite.py "$repo"/data/val/{code_val,math_val}.jsonl > "$root/source.sha256"
