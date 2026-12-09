#!/usr/bin/env bash
set -euo pipefail
umask 077

scratch=/scratch/bche/cs433-pretraining-matrix-lr-a5c7c4a
runner=$scratch/runner
work=/work/cs-433/team_test/bche
index=$work/pretraining-matrix-lr-a5c7c4a
factorial=/scratch/bche/cs433-pretraining-factorial-a5c7c4a
mixture=/scratch/bche/cs433-pretraining-mixture-a5c7c4a
historical_repo=/scratch/bche/cs433-allocation-a5c7c4a/repo
control=$factorial/60-40-0
repo=$scratch/repo
python=$work/CS433-project-build-your-own-llm/.venv/bin/python

export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1
export HF_HOME=$scratch/hf-cache XDG_CACHE_HOME=$scratch/cache
export TORCHINDUCTOR_CACHE_DIR=$scratch/cache/torchinductor TRITON_CACHE_DIR=$scratch/cache/triton
export PYTHONPATH=$repo

# Snapshot the historical runner environment once. Caches with generated code stay local.
if [[ ${1:-} == preflight ]]; then
    mkdir -p "$scratch"/{logs,repo} "$runner/manifests"
    [[ $(git -C "$historical_repo" rev-parse HEAD) == a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0 ]]
    git -C "$historical_repo" diff --quiet HEAD -- . ':(exclude)scripts/chat_sft.py'
    git -C "$historical_repo" diff -- scripts/chat_sft.py | cmp - "$work/allocation-sweep-a5c7c4a/fixed-sft.patch"
    git -C "$historical_repo" archive HEAD | tar -xf - -C "$repo"
    cp "$historical_repo/scripts/chat_sft.py" "$repo/scripts/chat_sft.py"
    cp "$factorial/runner/"{60-40-0.json,data.json,fineweb_bpb.py} "$runner/"
    ln -sTfn "$factorial/runner/control" "$runner/control"
    (
        cd "$factorial/runner"
        sha256sum --quiet -c results.sha256
    )
    (
        cd "$mixture/runner"
        sha256sum --quiet -c results.sha256
    )
    sha256sum --quiet -c "$control/checkpoints.sha256"
    sacct -j 5225114_0,5184157_147,5221211_2 -X -n -P -o JobID,State,ExitCode,AllocTRES > "$runner/control-job-receipts.psv"
    for job in 5225114_0 5184157_147 5221211_2; do
        grep -E "^$job\|COMPLETED\|0:0\|.*gres/gpu=4" "$runner/control-job-receipts.psv"
    done
    grep -E 'Inherited .*_lr=|Loaded optimizer state|Training mixture:' "$factorial/logs/slurm-5225114_0.log" > "$runner/control-sft-log.txt"
    grep -F 'Loaded optimizer state from pretrained checkpoint' "$runner/control-sft-log.txt"
    cd "$repo"
    "$python" "$mixture/runner/verify.py" inputs "$mixture/corpus" "$runner"
    cmp "$runner/fingerprints.json" "$factorial/runner/fingerprints.json"
    cmp "$runner/fingerprints.json" "$mixture/runner/fingerprints.json"
    find . -type f -print0 | sort -z | xargs -0 sha256sum > "$runner/source.sha256"
    "$python" "$runner/lr_check.py" "$control" "$runner/sft-lr-preflight.json"
    mkdir -p "$index"
    for item in runner logs lr-001 lr-004; do ln -sTfn "$scratch/$item" "$index/$item"; done
fi
cd "$repo"
