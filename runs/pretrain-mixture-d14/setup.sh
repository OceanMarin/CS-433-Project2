#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
marin=/scratch/bche/cs433-marin-integration-9796ab9
final=/scratch/bche/cs433-sft-final-d14-9796ab9
corpus=$w2/corpus
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
steps=4737
arms=(control web40 targeted45)
check=/scratch/bche/cs433-pretrain-d14-check-e7eaaba
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$repo:$root/shared"
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
test -x "$python"
cd "$repo"

mixture_for() {
    case "$1" in
        control) echo 'fineweb:0.2,finemath_fullbudget:0.4,codeparrot_fullbudget:0.4' ;;
        web40) echo 'fineweb:0.4,finemath_fullbudget:0.4,codeparrot_fullbudget:0.2' ;;
        targeted45) echo 'fineweb:0.1,finemath_fullbudget:0.45,codeparrot_fullbudget:0.45' ;;
        *) return 2 ;;
    esac
}
