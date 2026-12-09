#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/source.sha256" >&2
"$python" "$runner/report.py" "$root" | tee "$root/results.md"
