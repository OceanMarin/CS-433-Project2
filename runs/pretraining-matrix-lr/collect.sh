#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

job=$(cut -d ';' -f 1 "$runner/train-job-id")
sacct -j "$job" -X -P -o JobID,JobName,State,ExitCode,Start,End,Elapsed,NodeList,AllocTRES > "$runner/job-receipts.psv"
evidence_dirs=(runner logs)
for task in 0 1; do
    if [[ $task == 0 ]]; then arm=lr-001; rate=0.01; else arm=lr-004; rate=0.04; fi
    if [[ -d $scratch/$arm ]]; then evidence_dirs+=("$arm"); fi
    if ! grep -E "^${job}_${task}\|[^|]+\|COMPLETED\|0:0\|.*gres/gpu:nvidia_l40s=4" "$runner/job-receipts.psv"; then
        continue
    fi
    sha256sum --quiet -c "$scratch/$arm/checkpoints.sha256"
    for phase in base sft; do
        "$python" "$runner/verify.py" training "$control" "$scratch/$arm" "$phase" "$rate"
        "$python" "$runner/verify.py" evaluation "$control" "$scratch/$arm" "$phase"
    done
done
"$python" "$runner/summarize.py" "$scratch" "$control" "$factorial/runner/control"

cd "$scratch"
find "${evidence_dirs[@]}" -type f \
    ! -name '*.pt' ! -name '*.lock' ! -name 'results.sha256' -print0 \
    | sort -z | xargs -0 sha256sum > "$runner/results.sha256"
sha256sum --quiet -c "$runner/results.sha256"
for item in RESULTS.md comparison.json job-receipts.psv results.sha256; do
    ln -sTfn "$runner/$item" "$index/$item"
done
