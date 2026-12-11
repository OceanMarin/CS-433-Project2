#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
python=$repo/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONPATH=$repo
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME=$root/cache TORCHINDUCTOR_CACHE_DIR=$root/inductor TRITON_CACHE_DIR=$root/triton
cd "$repo"
sha256sum --quiet -c "$root/inputs.sha256"
mkdir "$NANOCHAT_BASE_DIR"
for item in data tokenizer; do
    ln -sT "$w2/corpus/$item" "$NANOCHAT_BASE_DIR/$item"
done
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv | tee "$root/gpu.csv"
date -Is
"$python" -m torch.distributed.run --standalone --nproc_per_node=4 -m scripts.base_train -- \
    --depth 14 --max-seq-len 1024 --window-pattern L --model-tag w2 --num-iterations 4737 \
    --batch-size 512 --device-batch-size 32 --matrix-lr 0.02 --warmdown-ratio 0.25 \
    --mixture "$runner/fullbudget-pretrain.json" --save-every 1000 2>&1 | tee "$root/base.log"
bash "$runner/collect.sh"
date -Is
