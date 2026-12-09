#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

prep=$(cat "$root/prep-job-id")
training=$(cat "$root/train-job-id")
jobs=$prep,$training
if [[ -s $root/superseded-prep-job-id ]]; then jobs=$jobs,$(cat "$root/superseded-prep-job-id"); fi
if [[ -s $root/superseded-train-job-id ]]; then jobs=$jobs,$(cat "$root/superseded-train-job-id"); fi
sacct -j "$jobs" -X -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > "$root/job-receipts.psv"
test -s "$root/fingerprints.json"
awk -F'|' -v a="${training}_0" -v b="${training}_1" \
    '$2=="COMPLETED" && $3=="0:0" && index($6,"gres/gpu:nvidia_l40s=1") {if($1==a) x=1; if($1==b) y=1} END {exit !(x && y)}' \
    "$root/job-receipts.psv"
for arm in cd25 pre2394; do
    "$venv/bin/python" "$root/verify.py" result "$root" "$arm"
    test -s "$root/$arm.analysis.txt"
done

"$venv/bin/python" "$root/report.py" "$root"
cd "$root"
sha256sum -- RESULTS.md budget-preflight.json fingerprints.json job-receipts.psv \
    {cd25,pre2394}.{verified.json,analysis.txt,slurm} nanochat/results/{cd25,pre2394}{.json,_outputs.jsonl} \
    > results.sha256
sha256sum -c results.sha256
