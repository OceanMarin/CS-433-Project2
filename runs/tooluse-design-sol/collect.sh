#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
"$python" "$runner/report.py" collect "$root" | tee "$root/report.md"
