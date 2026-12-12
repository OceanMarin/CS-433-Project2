#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
repo=$root/repo
frozen=/scratch/bche/cs433-marin-integration-9796ab9/repo
venv=$frozen/.venv
python=$venv/bin/python
w2=$scratch/cs433-fullbudget-pretrain-a5c7c4a
w52=$scratch/cs433-weight-averaging-0d48585-w52
w51=$scratch/cs433-weight-averaging-6a85a28-w51
w41b=$scratch/cs433-weight-averaging-6a85a28-w41b
w38=$scratch/cs433-sft-redesign-e4c296a-w38
w42=$scratch/cs433-stack512-confirm-w42-bfcd01
w14=$scratch/cs433-rl-scout-f9839b8
sft_final=$scratch/cs433-sft-final-d14-9796ab9
w59=$scratch/cs433-repro-split2-t50-05d4dc2
archive=$scratch/results/checkpoints/rl/rl-code-split2-t50
export W56_W2=$w2 W56_W52=$w52 W56_W51=$w51 W56_W41B=$w41b W56_W38=$w38 W56_W42=$w42
export W56_W14=$w14 W56_SFT_FINAL=$sft_final W56_W59=$w59 W56_ARCHIVE=$archive W56_REPO=$repo
export PATH="$venv/bin:$PATH"
export PYTHONPATH="$runner:$repo:$repo/runs/sft-redesign:$repo/runs/weight-averaging"
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
cd "$repo"
