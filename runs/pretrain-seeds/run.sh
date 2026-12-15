#!/usr/bin/env bash
set -euo pipefail
umask 027
root=/scratch/bche/cs433-pretrain-seeds-5377434-w68
repo=$root/repo
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
replay=/scratch/bche/cs433-repro-rl-code-b4df3a0
cold=/scratch/bche/cs433-repro-rl-code-cold-356db031
w2replay=/scratch/bche/cs433-repro-w2-pretrain-797556a
frozen=/scratch/bche/cs433-marin-integration-9796ab9/repo
venv=$frozen/.venv
export PATH="$venv/bin:$PATH" PYTHONPATH="$repo:$repo/runs/sft-redesign"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$repo"

verify() {
    sha256sum --quiet -c "$root/source.sha256"
}

submit() {
    local stage=$1 seed=$2 gpus=$3 cpus=$4 mem=$5 limit=$6
    shift 6
    local id job="$root/$stage-$seed.job-id"
    if [[ -s $job ]]; then return; fi
    local opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 "--gres=gpu:$gpus" "-c$cpus"
                "--mem=$mem" "--time=$limit" "--job-name=w68-$stage-$seed"
                "--output=$root/logs/$stage-$seed-%j.out" "--error=$root/logs/$stage-$seed-%j.err"
                "--wrap=bash $root/run.sh $stage $seed")
    id=$(sbatch --parsable "${opts[@]}" "$@")
    [[ ${id%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${id%%;*}" > "$job"
    printf '%s %s %s\n' "$stage" "$seed" "${id%%;*}"
}

case "$1" in
    prepare)
        test ! -e "$root/source.sha256"
        mkdir -p "$root/logs"
        cmp runs/experiment.sh "$cold/repo/runs/experiment.sh"
        cmp scripts/base_train.py "$frozen/scripts/base_train.py"
        diff --strip-trailing-cr -q configs/mixtures/fullbudget-pretrain.json "$w2replay/runner/fullbudget-pretrain.json"
        bash -n "$root/run.sh"
        python "$root/study.py" references "$root"
        find "$repo" -type f -print0 | sort -z | xargs -0 sha256sum > "$root/source.sha256"
        sha256sum "$root"/{run.sh,seeded.py,study.py,references.json} \
            "$w2/corpus/tokenizer/"{tokenizer.pkl,token_bytes.pt} \
            "$w2/corpus/data/"{fineweb,finemath_fullbudget,codeparrot_fullbudget}/manifest.json >> "$root/source.sha256"
        ;;
    submit)
        exec 8>"$root/submit.lock"
        flock -n 8
        verify
        sbatch --test-only -A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:4 -c32 --mem=184G \
            --time=04:00:00 --wrap="bash $root/run.sh pretrain 1"
        sbatch --test-only -A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G \
            --time=06:00:00 --wrap="bash $root/run.sh policy 1"
        previous=()
        for seed in 1 2 3; do
            submit pretrain "$seed" 4 32 184G 04:00:00 "${previous[@]}"
            job=$(cat "$root/pretrain-$seed.job-id")
            submit policy "$seed" 1 8 40G 06:00:00 --dependency="afterok:$job"
            previous=(--dependency="afterok:$job")
        done
        ;;
    pretrain)
        verify
        seed=$2
        out=$root/seed-$seed/pretrain
        mkdir -p "$out/nanochat"
        export W68_SEED=$seed NANOCHAT_BASE_DIR=$out/nanochat
        export XDG_CACHE_HOME=$out/cache TORCHINDUCTOR_CACHE_DIR=$out/inductor TRITON_CACHE_DIR=$out/triton
        for item in data tokenizer; do
            ln -sT "$w2/corpus/$item" "$NANOCHAT_BASE_DIR/$item"
        done
        nvidia-smi --query-gpu=name,driver_version --format=csv | tee "$out/gpu.csv"
        torchrun --standalone --nproc_per_node=4 -- "$root/seeded.py" \
            --depth 14 --max-seq-len 1024 --window-pattern L --model-tag w2 --num-iterations 4737 \
            --batch-size 512 --device-batch-size 32 --matrix-lr 0.02 --warmdown-ratio 0.25 \
            --mixture configs/mixtures/fullbudget-pretrain.json --save-every 1000 2>&1 | tee "$out/base.log"
        python "$root/study.py" verify-base "$root" "$seed"
        touch "$out/done"
        ;;
    policy)
        verify
        seed=$2
        pre=$root/seed-$seed/pretrain
        test -f "$pre/done"
        out=$root/seed-$seed/policy
        mkdir "$out" "$out/nanochat"
        export NANOCHAT_BASE_DIR=$out/nanochat SUBMISSION_DIR=$out/submission
        export XDG_CACHE_HOME=$out/cache TORCHINDUCTOR_CACHE_DIR=$out/inductor TRITON_CACHE_DIR=$out/triton
        printf '%s\n' "$SLURMD_NODENAME" > "$out/node"
        nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
        ln -sT "$pre/nanochat/base_checkpoints" "$NANOCHAT_BASE_DIR/base_checkpoints"
        for item in data tokenizer; do
            ln -sT "$(readlink -f "$replay/inputs/$item")" "$NANOCHAT_BASE_DIR/$item"
        done
        source runs/experiment.sh
        run_policy
        printf '%s  %s\n' "$(cat "$replay/selection.sha256")" "$NANOCHAT_BASE_DIR/w53-parent-view/selection/512.json" |
            sha256sum -c -
        python runs/repro-rl-code/audit.py verify "$out"
        touch "$out/done"
        ;;
    collect)
        verify
        ids=$(paste -sd, "$root/"*.job-id | paste -sd,)
        sacct -X -j "$ids" -o JobID,JobName%22,State,ExitCode,Elapsed,NodeList
        python "$root/study.py" collect "$root" | tee "$root/REPORT.md"
        ;;
    *) exit 2 ;;
esac
