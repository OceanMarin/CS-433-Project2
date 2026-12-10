#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/setup.sh"
mkdir -p "$root"/{shared,selection,runs,logs,results} "$NANOCHAT_BASE_DIR"/{base_checkpoints,data}
mkdir -p -m 750 /scratch/bche/results/checkpoints/rl "$archive"
exec 8>"$root/preflight.lock"
flock -n 8
test ! -e "$root/preflight.json"

link() {
    local name=$1 target=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}

link "$NANOCHAT_BASE_DIR/base_checkpoints/cut10" "$w38/pretrain/cut10/nanochat/base_checkpoints/cut10"
link "$NANOCHAT_BASE_DIR/base_checkpoints/cut20" "$w38/pretrain/cut20/nanochat/base_checkpoints/cut20"
link "$NANOCHAT_BASE_DIR/tokenizer" "$(readlink -f "$final/nanochat/tokenizer")"
link "$NANOCHAT_BASE_DIR/data/sft" "$final/nanochat/data/sft"
link "$NANOCHAT_BASE_DIR/data/rl" "$scout/nanochat/data/rl"

sha256sum --quiet -c "$w25/runner/frozen.sha256"
sha256sum --quiet -c "$w38/pretrain/cut10/output.sha256"
sha256sum --quiet -c "$w38/pretrain/cut20/output.sha256"
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"

for file in adapter.py boundaries.py parent_rows.py; do
    cmp "$w38/runner/$file" "$w42/shared/$file"
    cp "$w38/runner/$file" "$root/shared/$file"
done
for file in trainer.py combo_reference.py w5-capture.py w5-trainer.py; do
    cmp "$final/shared/$file" "$w42/shared/$file"
    cp "$final/shared/$file" "$root/shared/$file"
done
cmp "$w38/selection/512.json" "$w42/selection/512.json"
cp "$w38/selection/512.json" "$root/selection/512.json"

{
    sha256sum "$NANOCHAT_BASE_DIR/base_checkpoints/cut10"/{meta_004263.json,model_004263.pt}
    sha256sum "$NANOCHAT_BASE_DIR/base_checkpoints/cut20"/{meta_003789.json,model_003789.pt}
    sha256sum "$NANOCHAT_BASE_DIR"/tokenizer/{tokenizer.pkl,token_bytes.pt}
    for name in gsm8k mbpp tinygsm metamathqa; do
        sha256sum "$NANOCHAT_BASE_DIR/data/sft/$name"/{manifest.json,train.jsonl,val.jsonl}
    done
    for name in gsm8k tinygsm mbpp; do
        sha256sum "$NANOCHAT_BASE_DIR/data/rl/$name"/{manifest.json,train.jsonl,val.jsonl}
    done
} > "$root/inputs.sha256"

"$python" "$runner/report.py" preflight "$root" "$w42" > "$root/preflight.tmp"
mv -T "$root/preflight.tmp" "$root/preflight.json"

sha256sum "$runner/"*.sh "$runner/report.py" "$root/shared/"*.py "$root/selection/512.json" \
    "$root/preflight.json" "$root/inputs.sha256" \
    "$repo"/scripts/{chat_sft,chat_rl,evaluate,plan_budget}.py \
    "$repo"/nanochat/{gpt,rl,compute,engine,inference,optim}.py \
    "$repo/nanochat/rl_exclude.json" "$repo/tasks/eval_suite.py" \
    "$repo"/data/val/{code_val,math_val}.jsonl > "$root/source.sha256"
