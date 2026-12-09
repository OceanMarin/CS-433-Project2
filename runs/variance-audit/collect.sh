#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
options=(--inventory "$root/archive-inventory.tsv" --gpu)
if [[ -s $root/local-catalog-inventory.tsv ]]; then
    options+=(--additional-inventory "$root/local-catalog-inventory.tsv")
fi
"$python" "$runner/report.py" "$root" "${options[@]}"
