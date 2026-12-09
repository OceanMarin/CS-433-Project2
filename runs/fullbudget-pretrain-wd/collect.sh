#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

cd "$root"
pre_job=$(cat pretrain-job-id)
eval_job=$(cat eval-job-id)
sacct -X -j "$pre_job,$eval_job" -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > job-receipts.psv
sha256sum -c inputs.sha256
"$python" "$runner/summarize.py" "$root" "$full" "$control"
mkdir -p evidence
cp *-job-id job-receipts.psv preflight.json base-verified.json heldout-bpb.json inputs.sha256 summary.json evidence/
for arm in seed-{1,2,42}; do
    mkdir -p "evidence/$arm"
    cp "$arm/nanochat/results/$arm.json" "$arm/nanochat/results/${arm}_outputs.jsonl" \
        "$arm/nanochat/chatsft_checkpoints/$arm/meta_000871.json" "$arm/analysis.txt" "evidence/$arm/"
done
tar -czf evidence.tar.gz evidence RESULTS.md
sha256sum evidence.tar.gz > evidence.sha256
