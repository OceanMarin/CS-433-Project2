#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$shared" "$root/logs" "$root/flop-checks"
exec 9>"$root/prepare.lock"
flock -n 9
sha256sum -c "$final/source.sha256"
sha256sum -c "$w10b/source.sha256"
cp "$final/shared/"*.py "$shared/"
cp "$w10b/shared/"{bpb,check_verify,initialize}.py "$shared/"
export NANOCHAT_BASE_DIR=$corpus
"$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
for arm in w2 swiglu shared-ve soft-qk; do
    "$python" "$runner/launch.py" "$arm" module scripts.check_flops --depth 4 --max-seq-len 256 \
        | tee "$root/flop-checks/$arm-d4.log"
    "$python" "$runner/launch.py" "$arm" module scripts.check_flops --depth 14 --max-seq-len 128 \
        | tee "$root/flop-checks/$arm-d14.log"
done
sha256sum "$repo/"{nanochat/gpt.py,nanochat/optim.py,scripts/base_train.py,scripts/check_flops.py,scripts/chat_sft.py,scripts/evaluate.py,solvers/default.py} \
    "$mixture" "$shared/"*.py "$runner/"*.sh "$runner/"*.py > "$root/source.sha256"
mv "$root/preflight.json.tmp" "$root/preflight.json"
