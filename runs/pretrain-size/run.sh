#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
case "${SLURM_ARRAY_TASK_ID:?}" in
    0) depth=d10; comparison=d12 ;;
    1) depth=d16; comparison=d14 ;;
    *) exit 2 ;;
esac
out=$root/$depth
export NANOCHAT_BASE_DIR=$out/nanochat
exec 9>"$out/base.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
steps=$("$base_python" "$runner/report.py" step "$root" "$depth")
launch=("$base_python" -m torch.distributed.run --standalone --nproc_per_node=4)
base_args=(--depth="${depth#d}" --max-seq-len=1024 --window-pattern=L
           --mixture="$root/fullbudget-pretrain.json" --batch-size=512
           --num-iterations="$steps" --model-tag="$depth" --warmdown-ratio=0.25 --save-every=1000)

if [[ ! -e $out/base.done ]]; then
    if ! "${launch[@]}" -m scripts.base_train -- "${base_args[@]}" --device-batch-size=32 2>&1 | tee "$out/base.log"; then
        # Retry a startup OOM before any update, preserving the global batch.
        grep -qi 'out of memory' "$out/base.log"
        ! grep -Eq 'step [0-9]{5}/[0-9]{5}.*\| loss:' "$out/base.log"
        test ! -d "$NANOCHAT_BASE_DIR/base_checkpoints/$depth"
        "${launch[@]}" -m scripts.base_train -- "${base_args[@]}" --device-batch-size=16 2>&1 | tee "$out/base-b16.log"
    fi
    "$base_python" "$runner/report.py" base "$root" "$depth"
    touch "$out/base.done"
fi

probe() {
    local tag=$1 step=$2
    test -s "$root/$tag-bpb.json" || "${launch[@]}" "$runner/bpb.py" \
        "base:$tag:$step" "$root/$tag-bpb.json" "$root/budget-preflight.json"
}
probe "$depth" "$steps"

comparison_step=$("$base_python" "$runner/report.py" step "$root" "$comparison")
# Compare W2 on the same four ranks and held-out streams without another allocation.
# Wait only when its base is still on track to finish within this allocation.
for ((attempt = 0; attempt < 30; attempt++)); do
    [[ -e $w2/$comparison/base.done ]] && break
    sleep 30
done
if [[ -e $w2/$comparison/base.done ]]; then
    target=$w2/$comparison/nanochat/base_checkpoints/$comparison
    link=$NANOCHAT_BASE_DIR/base_checkpoints/$comparison
    ln -sT "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
    probe "$comparison" "$comparison_step"
else
    printf 'W2 %s base was pending at the end of the BPB window.\n' "$comparison" >&2
fi
