#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/plan.sha256"
"$python" "$runner/report.py" markdown "$root"
