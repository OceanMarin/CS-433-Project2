#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/preflight.json"
export NANOCHAT_BASE_DIR=$final/nanochat
"$python" "$runner/report.py" preflight "$root" "$base" "$final" "$parent_root" "$parent_prefix" "$parent_seq" "$parent_horizon" > "$root/preflight.tmp"

# Freeze the standard build manifests, tokenizer, training/evaluation sources, and reused weights.
sha256sum "$runner/"*.{py,sh} "$strict" "$final/shared/"*.py "$w2/inputs.json" \
    "$repo/scripts/"{base_train,chat_sft,evaluate}.py "$repo/tasks/"{registry,eval_suite,mbpp,tinygsm,magicoder}.py \
    "$repo/nanochat/"{common,checkpoint_manager,dataloader,datapipe,engine,execution,flash_attention,gpt,inference,optim,tokenizer}.py \
    "$repo/solvers/default.py" "$repo/data/val/"{code_val,math_val}.jsonl \
    "$base/meta_004737.json" "$corpus/tokenizer/"{tokenizer.pkl,token_bytes.pt} \
    "$corpus/data/"{fineweb,finemath_fullbudget,codeparrot_fullbudget}/manifest.json \
    "$final/nanochat/data/sft/"{gsm8k,mbpp,tinygsm,metamathqa}/{manifest.json,train.jsonl,val.jsonl} \
    "$parent_root/nanochat/chatsft_checkpoints/$parent_prefix"-s{1,2,42}/{meta_001416.json,model_001416.pt} \
    > "$root/source.sha256"
mv "$root/preflight.tmp" "$root/preflight.json"
