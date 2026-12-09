#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

job=$(cat "$root/job-id")
sacct -j "$job" -X -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > "$root/job-receipts.psv"
for index in 0 1 2; do
    awk -F'|' -v task="${job}_$index" \
        '$1==task && $2=="COMPLETED" && $3=="0:0" && index($6,"gres/gpu:nvidia_l40s=1") {found=1} END {exit !found}' \
        "$root/job-receipts.psv"
done
sha256sum -c "$root/trainer.sha256"
"$venv/bin/python" "$runner/collect_results.py" "$root" "$original" "$marin"

cd "$root"
sha256sum RESULTS.md job-receipts.psv trainer.sha256 seeded_sft.py \
    nanochat/results/*.json nanochat/results/*_outputs.jsonl ./*.analysis.txt > results.sha256
sha256sum -c results.sha256
