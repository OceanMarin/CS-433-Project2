#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{branches,logs,results} "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints}
exec 8>"$root/prepare.lock"
flock -n 8
case ${1:?Pass curve or budget} in
    curve)
        test ! -e "$root/curve.json"
        sha256sum --quiet -c "$w42/source.sha256"
        sha256sum --quiet -c "$w41/source.sha256"
        ln -sT "$w42/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
        ln -sT "$w42/nanochat/data" "$NANOCHAT_BASE_DIR/data"
        if [[ ! -d $archive ]]; then mkdir -m 750 "$archive"; fi
        test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
        sha256sum "$runner/"*.{py,sh} "$w41/runner/"{report,soup}.py "$w42/source.sha256" > "$root/source.sha256"
        "$python" "$runner/design.py" "$root" curve
        sha256sum "$root/curve.json" > "$root/curve.sha256"
        ;;
    budget)
        test -s "$root/curve.job-id"
        test ! -e "$root/budget.json"
        sha256sum --quiet -c "$root/source.sha256"
        "$python" "$runner/design.py" "$root" budget
        sha256sum "$root/budget.json" > "$root/budget.sha256"
        ;;
    *) exit 2 ;;
esac
