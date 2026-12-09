#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/preflight.lock"
flock -n 8
test ! -e "$root/preflight.json"
mkdir -p "$root"/{selection,logs,runs} "$NANOCHAT_BASE_DIR/data/sft"
link() {
    if [[ ! -L $1 ]]; then ln -sT "$2" "$1"; fi
    test "$(readlink "$1")" = "$2" && test -e "$1"
}
link "$root/shared" "$control/shared"
link "$NANOCHAT_BASE_DIR/tokenizer" "$control/nanochat/tokenizer"
link "$NANOCHAT_BASE_DIR/base_checkpoints" "$control/nanochat/base_checkpoints"
for name in gsm8k mbpp tinygsm metamathqa; do
    link "$NANOCHAT_BASE_DIR/data/sft/$name" "$control/nanochat/data/sft/$name"
done
link "$NANOCHAT_BASE_DIR/data/sft/magicoder" "$magicoder"

# Verify the exact released W38 adapter, original corpus, and already-built Magicoder source.
sha256sum --quiet -c "$control/source.sha256"
awk '$2 !~ /\/base_checkpoints\/s123\// {print}' "$original/inputs.sha256" | sha256sum --quiet -c -
"$python" "$runner/magicoder_report.py" preflight "$root" "$control" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
sha256sum "$runner/"*.{py,sh} "$root/preflight.json" "$root/selection/512.json" \
    "$control/preflight.json" "$control/w2.job-id" \
    "$w38_runner/"{adapter,boundaries,parent_rows,report}.py \
    "$control/shared/"{trainer,combo_reference,w5-capture,w5-trainer}.py \
    "$repo/scripts/"{chat_sft,evaluate}.py "$repo/nanochat/gpt.py" \
    "$magicoder/"{manifest.json,train.jsonl,val.jsonl} > "$root/source.sha256"
jq '{magicoder, dose_arms: [.dose_arms | to_entries[] | {dose: .key, epochs: .value.epochs, pool_target_share: .value.pool_target_share}]}' "$root/preflight.json"
