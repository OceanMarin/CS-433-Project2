#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/plan.json"
for manifest in "$w41b/source.sha256" "$w41b/budget.sha256" "$w42/source.sha256"; do
    sha256sum --quiet -c "$manifest"
done
awk '$2 ~ /base_checkpoints\/w2\/|\/data\/sft\/|\/tokenizer\// {print}' "$w38/inputs.sha256" > "$root/inputs.sha256"
test -s "$root/inputs.sha256"
for src in gsm8k mbpp tinygsm; do
    sha256sum "$w14/nanochat/data/rl/$src/"{manifest.json,train.jsonl,val.jsonl} >> "$root/inputs.sha256"
done
for rep in 1 2 4; do
    for arm in soup-then-rl-code no-rl-control; do
        sha256sum "$w53/results/${arm}-r0${rep}."{json,predictions.jsonl,calls.json} >> "$root/inputs.sha256"
    done
    for stem in soup-then-rl-code no-rl-control; do
        test -f "$scratch/results/checkpoints/rl/rl-soup/${stem}-r0${rep}/ingredients.json"
    done
done
sha256sum --quiet -c "$root/inputs.sha256"
mkdir -p "$root"/{logs,results,runs,branches,soups} "$root/nanochat/data" "$root/nanochat/base_checkpoints" "$archive"
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
ln -sT "$w42/nanochat/tokenizer" "$root/nanochat/tokenizer"
ln -sT "$(readlink -f "$w38/nanochat/base_checkpoints/w2")" "$root/nanochat/base_checkpoints/w2"
mkdir -p "$root/nanochat/data/sft"
for name in gsm8k mbpp tinygsm metamathqa; do
    ln -sT "$(readlink -f "$w42/nanochat/data/sft/$name")" "$root/nanochat/data/sft/$name"
done
ln -sT "$w14/nanochat/data/rl" "$root/nanochat/data/rl"
"$python" "$runner/study.py" "$root" prepare
sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$w41b/runner/design.py" \
    "$w41/runner/"{soup,report}.py "$w42/shared/"{trainer,adapter,parent_rows,boundaries,w5-trainer}.py \
    "$w42/selection/512.json" "$sft_final/shared/w5-capture.py" \
    "$repo/scripts/"{chat_rl,evaluate,plan_budget,chat_sft}.py \
    "$repo/nanochat/"{rl.py,rl_exclude.json,compute.py,engine.py,inference.py} \
    "$repo/solvers/default.py" "$repo/data/val/"{math,code}_val.jsonl \
    "$root/inputs.sha256" > "$root/source.sha256"
for script in "$runner/"*.sh; do bash -n "$script"; done
