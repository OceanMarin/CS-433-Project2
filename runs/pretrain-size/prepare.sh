#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/shared" "$root/logs"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/source.sha256"
sha256sum -c "$combo/trainer.sha256"
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
cp "$combo/runner/trainer.py" "$root/shared/trainer.py"
cp "$combo/runner/report.py" "$root/shared/combo_reference.py"
cp "$combo/w5-trainer.py" "$root/shared/w5-trainer.py"
cp "$w4/runner/report.py" "$root/shared/base_selection_reference.py"
cp "$w2/inputs.json" "$w2/runner/configs/mixtures/fullbudget-pretrain.json" "$root/"
export NANOCHAT_BASE_DIR=$w2/corpus
"$base_python" "$runner/plan.py" "$root"
for depth in d10 d12 d14 d16; do
    "$base_python" -m scripts.plan_budget --plan "$root/plan-$depth.json" > "$root/planner-$depth.txt"
done
for depth in d10 d16; do
    out=$root/$depth
    mkdir -p "$out/nanochat" "$out/results"
    for item in data tokenizer; do
        link=$out/nanochat/$item
        ln -sT -- "$w2/corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$w2/corpus/$item"
    done
done
sha256sum "$runner/"*.sh "$runner/"*.py "$root/shared/"*.py "$root/inputs.json" \
    "$root/budget-preflight.json" "$root/fullbudget-pretrain.json" "$repo/scripts/"{base_train,chat_sft,plan_budget}.py \
    "$repo/nanochat/"{gpt,dataloader,loss_eval}.py > "$root/source.sha256"
