#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
corpus=$w2/corpus
marin=/scratch/bche/cs433-marin-integration-9796ab9
final=/scratch/bche/cs433-sft-final-d14-9796ab9
d14check=/scratch/bche/cs433-pretrain-d14-check-e7eaaba
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
steps=4737
mixture=fineweb:0.2,finemath_fullbudget:0.4,codeparrot_fullbudget:0.4
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$repo:$root/shared"
export HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache UV_CACHE_DIR=$root/uv-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
test -x "$python"
cd "$repo"

link_read_only_input() {
    local source=$1 link=$2
    ln -sT "$source" "$link" 2>/dev/null || test "$(readlink "$link")" = "$source"
}
