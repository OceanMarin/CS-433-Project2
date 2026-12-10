#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$shared" "$root/logs" "$root/flop-checks" "$root/exactness" "$root/smoke"
exec 9>"$root/prepare.lock"
flock -n 9
sha256sum -c "$final/source.sha256"
sha256sum -c "$w10b/source.sha256"
cp "$final/shared/"*.py "$shared/"
cp "$w10b/shared/"{bpb,check_verify,initialize}.py "$shared/"
export NANOCHAT_BASE_DIR=$corpus
"$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
for arm in w2 gated-attn canon bigram-hash; do
    "$python" "$runner/launch.py" "$arm" module scripts.check_flops --depth 4 --max-seq-len 256 \
        | tee "$root/flop-checks/$arm-d4.log"
    "$python" "$runner/launch.py" "$arm" module scripts.check_flops --depth 14 --max-seq-len 128 \
        | tee "$root/flop-checks/$arm-d14.log"
    "$python" "$runner/prove_exactness.py" --arm "$arm" --device cpu --max-tokens 24 \
        | tee "$root/exactness/$arm-cpu.json"

    smoke_dir=$root/smoke/$arm
    mkdir -p "$smoke_dir/nanochat/chatsft_checkpoints/smoke"
    for item in data tokenizer; do
        ln -sT "$corpus/$item" "$smoke_dir/nanochat/$item" 2>/dev/null ||
            test "$(readlink "$smoke_dir/nanochat/$item")" = "$corpus/$item"
    done
    "$python" "$runner/smoke_test.py" "$arm" "$smoke_dir/nanochat/chatsft_checkpoints/smoke"
    NANOCHAT_BASE_DIR="$smoke_dir/nanochat" "$python" "$runner/launch.py" "$arm" path \
        "$shared/w5-capture.py" --model "sft:smoke:0" --batch-size 64 \
        --output "$smoke_dir/official.json" --save-outputs "$smoke_dir/official.predictions.jsonl" \
        --diagnostics "$smoke_dir/official.calls.json" \
        | tee "$smoke_dir/eval.log"
done
sha256sum "$repo/"{nanochat/gpt.py,nanochat/engine.py,nanochat/optim.py,scripts/base_train.py,scripts/check_flops.py,scripts/chat_sft.py,scripts/evaluate.py,solvers/default.py} \
    "$mixture" "$shared/"*.py "$runner/"*.sh "$runner/"*.py > "$root/source.sha256"
mv "$root/preflight.json.tmp" "$root/preflight.json"
