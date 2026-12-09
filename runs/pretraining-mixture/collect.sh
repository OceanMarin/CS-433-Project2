#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

control=/scratch/bche/results/checkpoints/refinement/pre2457_sft147
"$python" "$experiment/verify.py" result control "$experiment" "$control/base" base
"$python" "$experiment/verify.py" result control "$experiment" "$control" sft
for arm in 50-30-20 20-40-40; do
    test -e "$experiment/$arm/base.training-complete"
    test -e "$experiment/$arm/sft.training-complete"
    sha256sum -c "$experiment/$arm/checkpoints.sha256"
    "$python" "$experiment/verify.py" result "$arm" "$experiment" "$scratch/$arm/base_checkpoints/d12" base
    "$python" "$experiment/verify.py" result "$arm" "$experiment" "$scratch/$arm/chatsft_checkpoints/d12" sft
done

prep=$(cat "$experiment/prep-job-id")
training=$(cat "$experiment/train-job-id")
sacct -j "$prep,$training" -X -P -o JobID,JobName,State,ExitCode,Start,End,Elapsed,NodeList,ReqTRES,AllocTRES \
    > "$experiment/job-receipts.psv"
"$python" "$experiment/summarize.py" "$experiment"
cd "$experiment"
sha256sum -- *.json *.py *.sh README.md job-receipts.psv manifests/*.json \
    {control,50-30-20,20-40-40}/{*.json,*.predictions.jsonl} \
    > results.sha256
