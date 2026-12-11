#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/preflight.lock"
flock -n 8
test ! -e "$root/source.sha256"
mkdir -p "$root"/{logs,inputs/base_checkpoints,inputs/data}
diff --strip-trailing-cr -q uv.lock "$frozen/uv.lock"
diff --strip-trailing-cr -u "$package/experiment.sh" runs/experiment-split2-t50.sh > "$root/packaged-runner.diff" || test "$?" = 1
for name in fineweb finemath_fullbudget codeparrot_fullbudget; do
    ln -sT "$w2/corpus/data/$name" "$root/inputs/data/$name"
done
ln -sT "$historical/nanochat/data/sft" "$root/inputs/data/sft"
ln -sT "$w2/d14/nanochat/base_checkpoints/d14" "$root/inputs/base_checkpoints/w2"
ln -sT "$w2/corpus/tokenizer" "$root/inputs/tokenizer"
"$python" "$runner/report.py" "$root" prepare
bash -n "$root/sft-only.sh"
sha256sum "$runner/"*.{sh,py} "$root/sft-only.sh" "$root/inputs.json" "$root/repo.tar" > "$root/source.sha256"
