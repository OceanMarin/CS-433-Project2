#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
launch=("$base_python" -m torch.distributed.run --standalone --nproc_per_node=4)
base_args=(--depth=14 --max-seq-len=1024 --window-pattern=L --mixture="$mixture"
           --batch-size=512 --device-batch-size=32 --warmdown-ratio=0.25)

# The full pair is gated on the actual compiled path at W2's batch shape.
export NANOCHAT_BASE_DIR=$root/pilot/nanochat
"$base_python" "$runner/check_mask.py" cuda
pilot_args=(--num-iterations=16 --warmup-steps=4 --sample-every=-1 --eval-tokens=1048576 --model-tag=pilot)
"${launch[@]}" "$runner/document_train.py" "${base_args[@]}" "${pilot_args[@]}" 2>&1 | tee "$root/pilot/train.log"
"$base_python" "$runner/verify.py" pilot "$root"

for arm in "${arms[@]}"; do
    out=$root/$arm
    export NANOCHAT_BASE_DIR=$out/nanochat
    test ! -e "$NANOCHAT_BASE_DIR/base_checkpoints/$arm"
    case "$arm" in
        control) entry=(-m scripts.base_train --) ;;
        document) entry=("$runner/document_train.py") ;;
        packing) entry=("$runner/packing_train.py") ;;
        *) exit 2 ;;
    esac
    "${launch[@]}" "${entry[@]}" "${base_args[@]}" --model-tag="$arm" --num-iterations="$steps" --save-every=1000 2>&1 | tee "$out/train.log"
    "$python" "$runner/verify.py" base "$root" "$arm" > "$out/base.json"
    "${launch[@]}" "$runner/bpb.py" "base:$arm:$steps" "$out/bpb.json"
    touch "$out/base.done"
done
