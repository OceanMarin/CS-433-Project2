#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

training=$(cat "$root/train-job-id")
sacct -j "$training" -X -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > "$root/job-receipts.psv"
awk -F'|' -v a="${training}_0" -v b="${training}_1" \
    '$2=="COMPLETED" && $3=="0:0" && index($6,"gres/gpu:nvidia_l40s=1") {if($1==a) x=1; if($1==b) y=1} END {exit !(x && y)}' \
    "$root/job-receipts.psv"
for arm in pre6977_sft417 pre6857_sft537; do
    "$venv/bin/python" "$runner/verify.py" result "$root" "$marin" "$arm"
    test -s "$root/$arm.analysis.txt"
done
"$venv/bin/python" "$runner/report.py" "$root" "$marin"
cd "$root"
sha256sum RESULTS.md budget-preflight.json job-receipts.psv \
    {pre6977_sft417,pre6857_sft537}.{verified.json,analysis.txt,slurm} \
    nanochat/results/{pre6977_sft417,pre6857_sft537}{.json,_outputs.jsonl} > results.sha256
sha256sum -c results.sha256
