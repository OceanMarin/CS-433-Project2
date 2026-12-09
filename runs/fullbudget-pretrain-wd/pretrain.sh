#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

export NANOCHAT_BASE_DIR=$root/nanochat
nvidia-smi --query-gpu=name,memory.total --format=csv
"$python" -m torch.distributed.run --standalone --nproc_per_node=4 -m scripts.base_train -- \
    --depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/baseline.json \
    --batch-size=512 --num-iterations=6977 --model-tag=d12 --warmdown-ratio=0.25 \
    --save-every=1000 --device-batch-size=32
"$python" "$runner/verify_base.py" post "$root" "$full" "$control_base"
