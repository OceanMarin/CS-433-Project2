#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/plan.json"
sha256sum --quiet -c "$w52/source.sha256"
sha256sum --quiet -c "$w52/inputs.sha256"
mkdir -p "$root"/{runs,logs,results} "$root/nanochat/base_checkpoints" "$archive"
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
for name in tokenizer data; do
    ln -sT "$w52/nanochat/$name" "$root/nanochat/$name"
done
for base in w2 s123; do
    ln -sT "$(readlink -f "$w38/nanochat/base_checkpoints/$base")" "$root/nanochat/base_checkpoints/$base"
done
"$python" "$runner/experiment.py" "$root" prepare
sha256sum "$runner/"*.{py,sh} "$root/plan.json" "$w52/plan.json" \
    "$w41b/runner/design.py" "$w41/runner/"{soup,report}.py \
    "$w42/shared/"{trainer,adapter,parent_rows,boundaries,w5-trainer}.py "$w42/selection/512.json" \
    "$repo/scripts/evaluate.py" "$repo/scripts/chat_sft.py" > "$root/source.sha256"
for script in "$runner/"*.sh; do bash -n "$script"; done
