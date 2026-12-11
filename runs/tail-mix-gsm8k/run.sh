#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
repro=$scratch/cs433-repro-split2-t50-05d4dc2
repo=$repro/repo
venv=$scratch/cs433-marin-integration-9796ab9/repo/.venv
python=$venv/bin/python
w41=$scratch/cs433-weight-averaging-6a85a28-w41
archive=$scratch/results/checkpoints/sft/tail-mix-gsm8k
export W59_ROOT=$repro W41_ROOT=$w41 TAIL_MIX_ARCHIVE=$archive
export PATH="$venv/bin:$PATH" PYTHONPATH="$runner:$repo:$repo/runs/sft-redesign:$w41/runner"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export TORCHINDUCTOR_CACHE_DIR=$root/inductor TRITON_CACHE_DIR=$root/triton XDG_CACHE_HOME=$root/cache
cd "$repo"

submit() {
    local kind=$1 job
    shift
    test ! -s "$root/$kind.job-id"
    job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 \
        --job-name=tail-mix-gsm8k-"$kind" --output="$root/logs/$kind-%A_%a.out" \
        --error="$root/logs/$kind-%A_%a.err" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" | tee "$root/$kind.job-id"
}

case "${1:?Pass prepare, submit, train, gate or collect}" in
    prepare)
        test ! -e "$root/plan.json"
        sha256sum --quiet -c "$repro/source.sha256"
        mkdir -p "$root"/{logs,results,references,runs} "$archive"
        test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"
        "$python" "$runner/study.py" "$root" prepare
        sha256sum "$runner/"*.{py,sh} "$root/plan.json" "$repro/source.sha256" \
            "$repo/runs/weight-averaging/"{export_split2,soup}.py "$w41/runner/report.py" > "$root/source.sha256"
        bash -n "$runner/run.sh"
        ;;
    submit)
        sha256sum --quiet -c "$root/source.sha256"
        exec 8>"$root/submit.lock"
        flock -n 8
        sbatch --test-only -A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=36G \
            --array=0-1%2 --time=00:55:00 --wrap="bash $runner/run.sh train"
        if [[ ! -s $root/screen.job-id ]]; then
            submit screen -c8 --mem=36G --time=00:55:00 --array=0-1%2 --wrap="bash $runner/run.sh train"
        fi
        submit gate -c2 --mem=6G --time=00:10:00 --dependency="afterok:$(cat "$root/screen.job-id")" \
            --wrap="bash $runner/run.sh gate"
        ;;
    train)
        sha256sum --quiet -c "$root/source.sha256"
        nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
        slot=$SLURM_ARRAY_TASK_ID
        exec 9>"$root/runs/$slot.lock"
        flock -n 9
        "$python" "$runner/study.py" "$root" train "$slot"
        ;;
    gate)
        sha256sum --quiet -c "$root/source.sha256"
        exec 8>"$root/submit.lock"
        flock -n 8
        eligible=$("$python" "$runner/study.py" "$root" gate)
        if [[ -n $eligible && ! -s $root/extension.job-id ]]; then
            submit extension -c8 --mem=36G --time=00:55:00 --array=2-4%3 --wrap="bash $runner/run.sh train"
        fi
        touch "$root/gate.done"
        ;;
    collect)
        sha256sum --quiet -c "$root/source.sha256"
        for kind in screen gate extension; do
            if [[ -s $root/$kind.job-id ]]; then
                sacct -X -j "$(cat "$root/$kind.job-id")" -o JobID%26,State,ExitCode,Elapsed,NodeList
            fi
        done
        "$python" "$runner/study.py" "$root" collect | tee "$root/results/REPORT.md"
        ;;
    *) exit 2 ;;
esac
