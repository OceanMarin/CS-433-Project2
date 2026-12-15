#!/usr/bin/env bash
set -euo pipefail
umask 027
root=/scratch/bche/cs433-seed-search-cdac593-w69
replay=/scratch/bche/cs433-repro-rl-code-b4df3a0
archive=/scratch/bche/results/submission/w53-rl-code-r02
venv=/scratch/bche/cs433-marin-integration-9796ab9/repo/.venv
repo=$root/repo
export PATH="$venv/bin:$PATH" PYTHONPATH="$repo:$repo/runs/sft-redesign"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export TZ=Europe/Zurich
cd "$repo"

verify() { sha256sum --quiet -c "$root/source.sha256"; }

case "$1" in
    prepare)
        test ! -e "$root/source.sha256"
        mkdir -p "$root"/{logs,runs,jobs,inputs/base_checkpoints}
        cmp runs/experiment.sh "$archive/experiment.sh"
        ln -sT "$(readlink -f "$replay/inputs/base_checkpoints/w2")" "$root/inputs/base_checkpoints/w2"
        for item in tokenizer data; do
            ln -sT "$(readlink -f "$replay/inputs/$item")" "$root/inputs/$item"
        done
        printf '%s  %s\n' bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e \
            "$root/inputs/base_checkpoints/w2/model_004737.pt" | sha256sum -c -
        cp "$archive/evaluation.json" "$root/reference-evaluation.json"
        cp "$replay/selection.sha256" "$root/selection.sha256"
        python "$root/study.py" prepare "$root"
        bash -n "$root/policy.sh"
        find "$repo" -type f -print0 | sort -z | xargs -0 sha256sum > "$root/source.sha256"
        sha256sum "$root"/{run.sh,study.py,policy.sh,reference-evaluation.json,selection.sha256} >> "$root/source.sha256"
        ;;
    refill)
        exec 8>"$root/refill.lock"
        flock -n 8
        verify
        deadline=2026-12-16T18:00:00
        cutoff=$(date -d '2026-12-16 12:00:00 +0100' +%s)
        if (( $(date +%s) >= cutoff )); then
            touch "$root/cutoff"
            exit
        fi
        shopt -s nullglob
        jobs=("$root/jobs/"*.job-id)
        job_count=${#jobs[@]}
        active=0
        if (( job_count > 0 )); then
            user_jobs=$(squeue --noheader -u "$USER" --format="%i")
            active=$(awk 'NR==FNR{if(NF) seen[$1]=1; next} (NF && ($1 in seen)){n++} END{print n+0}' \
                <(cat "${jobs[@]}") <(printf '%s\n' "$user_jobs"))
        fi
        # An active scheduler allocation may be pending or running. Counting
        # both limits W69 to three allocations, even across repeated refill calls.
        while (( active < 3 && $(date +%s) < cutoff )); do
            slot=$((job_count + 1))
            label=$(printf '%02d' "$slot")
            opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --gres=gpu:1 --mem=40G
                  --time=05:00:00 "--deadline=$deadline" --job-name="w69-pair-$label"
                  --output="$root/logs/pair-$label-%j.out" --error="$root/logs/pair-$label-%j.err"
                  --wrap="bash $root/run.sh policy $slot")
            job=$(sbatch --parsable "${opts[@]}")
            [[ ${job%%;*} =~ ^[0-9]+$ ]]
            printf '%s\n' "${job%%;*}" > "$root/jobs/$label.job-id"
            printf 'pair %s job %s\n' "$label" "${job%%;*}"
            active=$((active + 1))
            job_count=$((job_count + 1))
        done
        ;;
    policy)
        verify
        slot=$2
        label=$(printf '%02d' "$slot")
        out=$root/runs/$label
        mkdir "$out" "$out/nanochat"
        first=$((69001 + 100 * slot))
        second=$((first + 1))
        export SEEDS="$first $second"
        export NANOCHAT_BASE_DIR=$out/nanochat SUBMISSION_DIR=$out/submission
        export TORCHINDUCTOR_CACHE_DIR=$out/inductor TRITON_CACHE_DIR=$out/triton XDG_CACHE_HOME=$out/cache
        printf '%s\n' "$SLURMD_NODENAME" > "$out/node"
        for item in base_checkpoints data tokenizer; do
            ln -sT "$root/inputs/$item" "$NANOCHAT_BASE_DIR/$item"
        done
        printf '%s  %s\n' bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e \
            "$NANOCHAT_BASE_DIR/base_checkpoints/w2/model_004737.pt" | sha256sum -c -
        # The staged runner defaults to this job's seed pair if run again.
        export W69_RUNNER=$out/experiment.sh
        python "$root/study.py" runner "$root" "$slot"
        source "$W69_RUNNER"
        run_policy
        printf '%s  %s\n' "$(cat "$root/selection.sha256")" "$NANOCHAT_BASE_DIR/w53-parent-view/selection/512.json" |
            sha256sum -c -
        python "$root/study.py" verify "$root" "$slot"
        touch "$out/done"
        ;;
    collect)
        verify
        python "$root/study.py" collect "$root" | tee "$root/REPORT.md"
        ;;
    *) exit 2 ;;
esac
