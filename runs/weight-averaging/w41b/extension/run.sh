#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
w41=$scratch/cs433-weight-averaging-6a85a28-w41
w41b="${w41}b"
w52=$scratch/cs433-weight-averaging-0d48585-w52
w52b="${w52}b"
w42=$scratch/cs433-stack512-confirm-w42-bfcd01
w51=$scratch/cs433-weight-averaging-6a85a28-w51
repo=$scratch/cs433-marin-integration-9796ab9/repo
python=$repo/.venv/bin/python
archive=$scratch/results/checkpoints/sft/weight-averaging-w41b-extension
export PYTHONPATH="$runner:$repo:$w52b/runner:$w41b/runner:$w41/runner:$w42/shared"
export W52_W42=$w42 W52_ARCHIVE=$archive W52_REFERENCE=$w52 W52B_REFERENCE=$w52b W51_REFERENCE=$w51
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
cd "$repo"

case "${1:?Pass prepare, submit, train or collect}" in
    prepare)
        test ! -e "$root/plan.json"
        for manifest in "$w41b/source.sha256" "$w41b/budget.sha256" "$w52/inputs.sha256" "$w52b/source.sha256"; do
            sha256sum --quiet -c "$manifest"
        done
        mkdir -p "$root"/{runs,logs,results,nanochat} "$archive"
        test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
        for name in tokenizer data base_checkpoints; do
            ln -sT "$w52/nanochat/$name" "$root/nanochat/$name"
        done
        "$python" "$runner/extension.py" "$root" prepare
        sha256sum "$runner/extension.py" "$runner/run.sh" "$root/plan.json" "$w52b/source.sha256" > "$root/source.sha256"
        bash -n "$runner/run.sh"
        ;;
    submit)
        sha256sum --quiet -c "$root/source.sha256"
        exec 8>"$root/submit.lock"
        flock -n 8
        test ! -e "$root/extension.job-id"
        opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --gres=gpu:1 --mem=40G
              --time=01:45:00 --array=0-2%3 --job-name=w41b-extension
              --output="$root/logs/extension-%A_%a.out" --error="$root/logs/extension-%A_%a.err"
              --wrap="bash $runner/run.sh train")
        sbatch --test-only "${opts[@]}"
        job=$(sbatch --parsable "${opts[@]}")
        [[ ${job%%;*} =~ ^[0-9]+$ ]]
        printf '%s\n' "${job%%;*}" | tee "$root/extension.job-id"
        ;;
    train)
        sha256sum --quiet -c "$root/source.sha256"
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        slot=$SLURM_ARRAY_TASK_ID
        exec 9>"$root/runs/$slot.lock"
        flock -n 9
        "$python" "$runner/extension.py" "$root" train "$slot"
        ;;
    collect)
        sha256sum --quiet -c "$root/source.sha256"
        sacct -X -j "$(cat "$root/extension.job-id")" -o JobID%24,State,ExitCode,Elapsed,NodeList
        "$python" "$runner/extension.py" "$root" collect | tee "$root/results/REPORT.md"
        ;;
    *) exit 2 ;;
esac
