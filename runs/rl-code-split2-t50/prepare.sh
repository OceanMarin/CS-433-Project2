#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/plan.json"
diff --strip-trailing-cr -q "$repo/uv.lock" "$frozen/uv.lock"
sha256sum \
    "$w2/d14/nanochat/base_checkpoints/d14/model_004737.pt" \
    "$w2/d14/nanochat/base_checkpoints/d14/meta_004737.json" \
    "$w2/corpus/tokenizer/tokenizer.pkl" \
    "$w2/corpus/tokenizer/token_bytes.pt" \
    "$w52/nanochat/data/sft/gsm8k/"{manifest.json,train.jsonl,val.jsonl} \
    "$w52/nanochat/data/sft/mbpp/"{manifest.json,train.jsonl,val.jsonl} \
    "$w52/nanochat/data/sft/tinygsm/"{manifest.json,train.jsonl,val.jsonl} \
    "$w52/nanochat/data/sft/metamathqa/"{manifest.json,train.jsonl,val.jsonl} \
    "$w14/nanochat/data/rl/gsm8k/"{manifest.json,train.jsonl,val.jsonl} \
    "$w14/nanochat/data/rl/mbpp/"{manifest.json,train.jsonl,val.jsonl} \
    "$w14/nanochat/data/rl/tinygsm/"{manifest.json,train.jsonl,val.jsonl} \
    "$w59/rerun-a/evaluation.json" \
    "$w59/rerun-a/predictions.jsonl" > "$root/inputs.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
mkdir -p "$root"/{logs,results,runs,branches,soups} "$root/nanochat/data" "$root/nanochat/base_checkpoints" "$archive"
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
ln -sfnT "$w2/corpus/tokenizer" "$root/nanochat/tokenizer"
ln -sfnT "$w2/d14/nanochat/base_checkpoints/d14" "$root/nanochat/base_checkpoints/w2"
mkdir -p "$root/nanochat/data/sft"
for name in gsm8k mbpp tinygsm metamathqa; do
    ln -sfnT "$w52/nanochat/data/sft/$name" "$root/nanochat/data/sft/$name"
done
ln -sfnT "$w14/nanochat/data/rl" "$root/nanochat/data/rl"
"$python" "$runner/study.py" "$root" prepare
sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$root/inputs.sha256" \
    "$repo/runs/experiment-split2-t50.sh" \
    "$repo/runs/sft-redesign/adapter.py" \
    "$repo/runs/sft-redesign/boundaries.py" \
    "$repo/runs/sft-redesign/parent_rows.py" \
    "$repo/runs/submission-best/train_parent.py" \
    "$repo/runs/weight-averaging/export_split2.py" \
    "$repo/runs/weight-averaging/soup.py" \
    "$sft_final/shared/w5-capture.py" \
    "$repo/scripts/"{chat_rl,evaluate,plan_budget,chat_sft}.py \
    "$repo/nanochat/"{rl.py,rl_exclude.json,compute.py,engine.py,inference.py} \
    "$repo/solvers/default.py" \
    "$repo/data/val/"{math,code}_val.jsonl > "$root/source.sha256"
sha256sum --quiet -c "$root/source.sha256"
for script in "$runner/"*.sh; do bash -n "$script"; done
