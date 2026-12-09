#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
"$python" "$runner/magicoder_report.py" collect "$root" "$control"
