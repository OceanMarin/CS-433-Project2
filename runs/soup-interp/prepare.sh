#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{logs,results,tmp_eval,cache,hf-cache} "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints}
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/plan.json"
ln -sfn "$w42/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sfn "$w42/nanochat/data" "$NANOCHAT_BASE_DIR/data"
sha256sum "$runner/"*.{py,sh} > "$root/source.sha256"
"$python" "$runner/design.py" "$root" prepare
sha256sum "$root/plan.json" > "$root/plan.sha256"
echo "Prepared soup-interp at $root"
