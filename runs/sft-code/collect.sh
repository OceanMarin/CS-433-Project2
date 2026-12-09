#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
prep=$(cat "$root/prep-job-id")
job=$(cat "$root/job-id")
ids=$prep,$job
if [[ -s $root/magicoder-job-id ]]; then
    ids=$ids,$(cat "$root/rebuilt-prep-job-id"),$(cat "$root/magicoder-job-id")
fi
sacct -X -j "$ids" --format=JobID,JobName,State,ExitCode,Elapsed,AllocTRES,NodeList -P > "$root/job-receipts.psv"
sha256sum -c "$root/runner.sha256"
sha256sum -c "$root/catalog-sha256.txt"
sha256sum -c "$runner/protected.sha256" > "$root/protected-check.txt"
"$python" "$runner/report.py" "$root" "$control" "$base" > "$root/RESULTS.md.tmp"
mv "$root/RESULTS.md.tmp" "$root/RESULTS.md"
cp "$NANOCHAT_BASE_DIR/data/sft/magicoder_code/manifest.json" "$root/magicoder-manifest.json"
(
    cd "$root"
    sha256sum RESULTS.md prediction-sha256.json job-receipts.psv protected-check.txt \
        catalog-sha256.txt magicoder-manifest.json runner/report.py runner/collect.sh \
        results/*.json results/*.predictions.jsonl > results.sha256
)
