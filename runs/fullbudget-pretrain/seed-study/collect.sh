#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/trainer.sha256"

cd "$root"
job=$(cat job-id)
sacct -X -j "$job" -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > job-receipts.psv
"$python" "$runner/report.py" "$root" "$full" "$control" "$control_base"
mkdir -p evidence
cp job-id job-receipts.psv heldout-bpb.json trainer.sha256 evidence/
for arm in d{12,14}-seed-{1,2}; do
    mkdir -p "evidence/$arm"
    cp "$arm/nanochat/results/$arm.json" "$arm/nanochat/results/${arm}_outputs.jsonl" \
        "$arm/nanochat/chatsft_checkpoints/$arm/meta_000871.json" "$arm/analysis.txt" "evidence/$arm/"
done
mkdir -p evidence/fineweb-control
for arm in seed-1 seed-2 seed-42-step-871; do
    cp "$control/nanochat/results/$arm.json" "$control/nanochat/results/${arm}_outputs.jsonl" evidence/fineweb-control/
done
cp "$control_base/meta_006977.json" evidence/fineweb-control/base-meta.json
tar -czf evidence.tar.gz evidence RESULTS-W2b.md
sha256sum evidence.tar.gz > evidence.sha256
