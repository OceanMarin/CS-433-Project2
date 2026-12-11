#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
w59=/scratch/bche/cs433-repro-split2-t50-05d4dc2/repo
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
mkdir -p "$root/logs"
diff --strip-trailing-cr -q "$runner/fullbudget-pretrain.json" "$w2/runner/configs/mixtures/fullbudget-pretrain.json"
diff --strip-trailing-cr -q "$repo/scripts/base_train.py" "$w59/scripts/base_train.py"
bash -n "$runner/run.sh"
bash -n "$runner/collect.sh"
sha256sum "$runner/"* "$repo/scripts/base_train.py" "$w2/corpus/tokenizer/"{tokenizer.pkl,token_bytes.pt} \
    "$w2/corpus/data/"{fineweb,finemath_fullbudget,codeparrot_fullbudget}/manifest.json > "$root/inputs.sha256"
opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:4 -N1 -n1 -c32 --mem=184G
      --time=04:00:00 --job-name=w2-pretrain-repro --output="$root/logs/%j.out"
      --error="$root/logs/%j.err" --wrap="bash $runner/run.sh")
sbatch --test-only "${opts[@]}"
job=$(sbatch --parsable "${opts[@]}")
[[ ${job%%;*} =~ ^[0-9]+$ ]]
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
