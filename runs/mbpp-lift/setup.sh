#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
final=/scratch/bche/cs433-sft-final-d14-9796ab9
strict=/scratch/bche/cs433-deterministic-training-621a6aed/runner/adapter.py
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
parent_root=$final
parent_prefix=double
parent_seq=192
parent_horizon=2220
if [[ -e $root/stacked ]]; then
    parent_root=/scratch/bche/cs433-sft-parent-d14b-w28b
    parent_prefix=stacked-parent
    parent_seq=256
    parent_horizon=1416
fi
corpus=$w2/corpus
base=$w2/d14/nanochat/base_checkpoints/d14
venv=$repo/.venv
python=$venv/bin/python
seeds=(1 2 42)
base_arms=(base-control base-code50)
parent_mix=gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1
tail_mix=gsm8k:16,mbpp:8,tinygsm:0.125
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$repo:$final/shared"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
test -x "$python"
cd "$repo"

mixture() {
    case "$1" in
        base-control) echo 'fineweb:0.2,finemath_fullbudget:0.4,codeparrot_fullbudget:0.4' ;;
        base-code50) echo 'fineweb:0.1,finemath_fullbudget:0.4,codeparrot_fullbudget:0.5' ;;
        *) return 2 ;;
    esac
}
