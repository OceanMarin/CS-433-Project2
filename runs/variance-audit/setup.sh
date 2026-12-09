#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
w2=$scratch/cs433-sft-final-d14-9796ab9
check=$scratch/cs433-pretrain-d14-check-e7eaaba
audit=$scratch/cs433-d14-cold-audit-ctx_8effedc19836
cold=$scratch/cs433-d14-cold-d7ad205.bbnP6B
repo=$scratch/cs433-marin-integration-9796ab9/repo
python=$repo/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONPATH="$repo"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
cd "$repo"

tail_dir() {
    local cohort=$1 seed=$2
    case "$cohort" in
        w2) echo "$w2/nanochat/chatsft_checkpoints/t-s$seed" ;;
        s123) echo "$check/mixed-s123/nanochat/chatsft_checkpoints/t-s$seed" ;;
        cold) echo "$audit/cold-s$seed/nanochat/chatsft_checkpoints/t-s$seed" ;;
    esac
}
