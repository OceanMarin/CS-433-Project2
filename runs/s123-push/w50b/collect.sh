#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/collect.lock"
flock 8
bash "$w50/runner/collect.sh" >/dev/null
"$python" "$runner/study.py" collect "$root" > "$root/report.tmp"
mv "$root/report.tmp" "$root/results.md"
cat "$root/results.md"
