#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$root/gpu.txt"
"$python" "$runner/diagnose.py" generate "$root"
"$python" "$runner/diagnose.py" analyze "$root" > "$root/analysis.tmp"
mv "$root/analysis.tmp" "$root/analysis.md"
touch "$root/done"
