#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/plan.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
slot=${SLURM_ARRAY_TASK_ID:?Set SLURM_ARRAY_TASK_ID}
exec 9>"$root/logs/slot-$slot.lock"
flock -n 9
slot_root=$root/tmp_eval/slot-$slot
slot_nc=$slot_root/nanochat
rm -rf "$slot_root"
mkdir -p "$slot_nc/chatsft_checkpoints" "$slot_nc/base_checkpoints"
ln -sfn "$w42/nanochat/tokenizer" "$slot_nc/tokenizer"
ln -sfn "$w42/nanochat/data" "$slot_nc/data"
export NANOCHAT_BASE_DIR=$slot_nc
"$python" "$runner/design.py" "$root" run "$slot" "$slot_nc"
rm -rf "$slot_root"
