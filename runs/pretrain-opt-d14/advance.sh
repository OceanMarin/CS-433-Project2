#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

for phase in extend replicate; do
    eligible=$("$python" "$runner/select_arms.py" "$root" "$phase")
    if [[ -n $eligible ]]; then
        read -r -a tags <<< "$eligible"
        bash "$runner/submit.sh" "$phase" "${tags[@]}"
    fi
done

temporary=$(mktemp "$root/results.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"$python" "$runner/select_arms.py" "$root" report > "$temporary"
mv -T "$temporary" "$root/RESULTS.md"
