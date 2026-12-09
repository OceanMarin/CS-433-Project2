#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

cp "$combo/runner/report.py" "$root/shared/combo_reference.py"
ids=$(paste -sd, "$root/train-job-id" "$root/sft-job-id" | paste -sd,)
sacct -X -P -j "$ids" --format=JobID,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocTRES > "$root/scheduler.psv"
"$python" "$runner/report.py" "$root" "$root/shared" > "$root/RESULTS.md.tmp"
mv -T "$root/RESULTS.md.tmp" "$root/RESULTS.md"
cd "$root"
tar -czf compact-evidence.tar.gz RESULTS.md prep-job-id train-job-id sft-job-id scheduler.psv jed.psv \
    capacity.json preflight.json source.sha256 outputs.sha256 fineweb-reference-bpb.json \
    selection/{selection.json,data-config.json} {rule,model}/{base,bpb}.json \
    {rule,model}/results/B-s*-{75,100}.json \
    {rule,model}/nanochat/chatsft_checkpoints/B-s*/meta_{000075,000100}.json
