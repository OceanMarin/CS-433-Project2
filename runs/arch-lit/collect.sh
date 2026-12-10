#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
for f in "$root/"*-job-id; do
    test -f "$f" || continue
    printf '%s: %s\n' "$(basename "$f")" "$(cat "$f")"
done
sacct -n -P -X -u bche --name=w47-pilot,w47-gate,w47-full-w2,w47-full-gated-attn,w47-full-canon,w47-full-bigram-hash,w47-sft-w2,w47-sft-gated-attn,w47-sft-canon,w47-sft-bigram-hash,w47-sft-gate,w47-sft-ext-w2,w47-sft-ext-canon,w47-sft-ext-bigram-hash \
    --format=JobID,JobName,State,ExitCode,Elapsed,NodeList || true
"$python" "$runner/report.py" "$root"
