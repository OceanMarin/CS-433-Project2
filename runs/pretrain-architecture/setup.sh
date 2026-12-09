#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
marin=/scratch/bche/cs433-marin-integration-9796ab9
final=/scratch/bche/cs433-sft-final-d14-9796ab9
w10b=/scratch/bche/cs433-pretrain-selection-d14-aa54e4a
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
corpus=$w2/corpus
mixture=$w2/runner/configs/mixtures/fullbudget-pretrain.json
shared=$root/shared
export PYTHONPATH="$runner:$repo:$shared" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"

resolve_arm() {
    case "$1" in
        w2|swiglu|shared-ve|soft-qk) printf '%s\n' "$1" ;;
        winner) "$python" "$runner/verify.py" winner "$root" ;;
        *) return 2 ;;
    esac
}
