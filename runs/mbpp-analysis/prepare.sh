#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/preflight.lock"
flock -n 8
if [[ -s $root/source.sha256 ]]; then
    sha256sum --quiet -c "$root/source.sha256"
    exit
fi
mkdir -p "$root"/{logs,results,nanochat}
ln -sfnT "$w50/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sfnT "$w50/nanochat/data" "$NANOCHAT_BASE_DIR/data"
if [[ -d $w50/nanochat/task_data && ! -e $NANOCHAT_BASE_DIR/task_data ]]; then
    cp -r "$w50/nanochat/task_data" "$NANOCHAT_BASE_DIR/task_data"
fi
"$python" "$runner/diagnose.py" prepare "$root" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
sha256sum "$runner/"*.{sh,py} "$root/preflight.json" "$root/mbpp_train.jsonl" \
    "$repo"/scripts/evaluate.py "$repo"/solvers/default.py \
    "$repo"/tasks/eval_suite.py "$repo"/nanochat/{execution,inference}.py > "$root/source.sha256"
for script in "$runner/"*.sh; do bash -n "$script"; done
