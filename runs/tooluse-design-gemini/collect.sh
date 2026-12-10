#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
"$python" "$runner/report.py" markdown "$root" > "$root/report.md"
cat "$root/report.md"
