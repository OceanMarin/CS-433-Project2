#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phase=$1
case "$phase" in
    pilot)
        arms=(w2 swiglu shared-ve soft-qk)
        arm=${arms[SLURM_ARRAY_TASK_ID]}
        checks=(--eval-every=-1 --sample-every=-1 --save-every=-1)
        ;;
    full)
        # Both full allocations derive their arms from the same verified pilot receipt.
        (
            flock 8
            if [[ ! -s $root/selection.json ]]; then
                "$python" "$runner/verify.py" select "$root" > "$root/selection.json.tmp"
                mv "$root/selection.json.tmp" "$root/selection.json"
            fi
        ) 8>"$root/select.lock"
        arm=$(resolve_arm "$2")
        checks=(--eval-every=250 --sample-every=2000 --save-every=1000)
        ;;
    *) exit 2 ;;
esac
out=$root/$phase/$arm
mkdir -p "$out/nanochat"
exec 9>"$out/base.lock"
flock -n 9
sha256sum --quiet -c "$root/source.sha256"
for item in data tokenizer; do
    ln -sT "$corpus/$item" "$out/nanochat/$item" 2>/dev/null ||
        test "$(readlink "$out/nanochat/$item")" = "$corpus/$item"
done
export NANOCHAT_BASE_DIR=$out/nanochat
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
steps=$("$python" "$runner/verify.py" step "$root" "$phase" "$arm")
launch=("$venv/bin/torchrun" --standalone --nproc_per_node=4 "$runner/launch.py" "$arm")
if [[ ! -s $out/base.json ]]; then
    "${launch[@]}" module scripts.base_train --depth=14 --aspect-ratio=64 --head-dim=128 \
        --max-seq-len=1024 --window-pattern=L --mixture="$mixture" --model-tag="$arm" \
        --num-iterations="$steps" --device-batch-size=32 --batch-size=512 --warmdown-ratio=0.25 \
        "${checks[@]}" 2>&1 | tee "$out/base.log"
    "$python" "$runner/verify.py" base "$root" "$phase" "$arm" > "$out/base.json.tmp"
    mv "$out/base.json.tmp" "$out/base.json"
fi
"${launch[@]}" path "$runner/bpb.py" "base:$arm:$steps" "$out/bpb.json" "$root" "$phase"
if [[ $phase == pilot ]]; then
    # Full official suite as a checkpoint-loading and generation integration check.
    "$python" "$runner/launch.py" "$arm" path "$shared/w5-capture.py" --model "base:$arm:$steps" \
        --output "$out/official.json" --save-outputs "$out/official.predictions.jsonl" \
        --diagnostics "$out/official.calls.json"
fi
touch "$out/base.done"
