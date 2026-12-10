#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/sft_setup.sh"
mkdir -p "$shared" "$root/logs" "$root/runs" "$root/flop-checks"
exec 9>"$root/prepare.lock"
flock -n 9

sha256sum -c "$final/source.sha256"
sha256sum -c "$w10b/source.sha256"
cp "$final/shared/"*.py "$shared/"
cp "$w10b/shared/"{bpb,check_verify,initialize}.py "$shared/"
cp "$w38/runner/adapter.py" "$shared/adapter.py"

cat > "$root/base-weights.sha256" <<EOF
9e2f8541677139f64f27d06302319837c404de8e8bf5977cb5b182c568845e21  $bases_root/full/w2/nanochat/base_checkpoints/w2/model_004737.pt
0e6e7462de6d259230cde18439b54cf3f9ee916778471fc4f4d5bb3bb9cdedc2  $bases_root/full/soft-qk/nanochat/base_checkpoints/soft-qk/model_004737.pt
EOF
sha256sum -c "$root/base-weights.sha256"

export NANOCHAT_BASE_DIR=$corpus
for arm in w2 soft-qk; do
    "$python" "$runner/launch.py" "$arm" module scripts.check_flops --depth 4 --max-seq-len 256 \
        | tee "$root/flop-checks/$arm-d4.log"
done

"$python" "$runner/sft_report.py" preflight "$root" "$bases_root" > "$root/preflight.json.tmp"
mv "$root/preflight.json.tmp" "$root/preflight.json"

sha256sum "$repo/"{nanochat/gpt.py,nanochat/engine.py,nanochat/optim.py,scripts/chat_sft.py,scripts/check_flops.py,scripts/evaluate.py,solvers/default.py} \
    "$shared/"*.py "$runner/"*.sh "$runner/"*.py "$root/base-weights.sha256" "$root/preflight.json" > "$root/source.sha256"
