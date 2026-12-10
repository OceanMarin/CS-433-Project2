#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/source.sha256"
sha256sum --quiet -c "$w42/source.sha256"
mkdir -p "$root"/{logs,results,runs,shared,selection} "$NANOCHAT_BASE_DIR"
for name in tokenizer data base_checkpoints; do
    link=$NANOCHAT_BASE_DIR/$name
    [[ -L $link ]] || ln -sT "$w38/nanochat/$name" "$link"
    test "$(readlink "$link")" = "$w38/nanochat/$name"
done
test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
[[ -L $root/shared/w5-trainer.py ]] || ln -sT "$w42/shared/w5-trainer.py" "$root/shared/w5-trainer.py"
TRUNK_OFFSET=400 "$python" "$runner/fork.py" --preflight
TRUNK_OFFSET=700 "$python" "$runner/fork.py" --preflight
"$python" "$runner/trunk.py" "$root" prepare
sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$root/panel.json" "$root/selection/512.json" \
    "$w42/source.sha256" "$w41b/runner/design.py" "$w41/runner/"{report,soup}.py \
    "$audit/runner/analyze.py" > "$root/source.sha256"
