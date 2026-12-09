#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/inputs.sha256"
exec "$python" "$runner/report.py" "$root"
