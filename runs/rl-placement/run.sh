#!/usr/bin/env bash
set -euo pipefail
umask 027

runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
w53=$scratch/cs433-rl-soup-0d48585-w53
w53_archive=$scratch/results/checkpoints/rl/rl-soup
w42=$scratch/cs433-stack512-confirm-w42-bfcd01
w14=$scratch/cs433-rl-scout-f9839b8
sft_final=$scratch/cs433-sft-final-d14-9796ab9
marin=$scratch/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
archive=$scratch/results/checkpoints/rl/rl-placement

export W70_W53=$w53
export W70_W53_ARCHIVE=$w53_archive
export W70_CAPTURE=$sft_final/shared/w5-capture.py
export W70_ARCHIVE=$archive
export PYTHONPATH="$runner:$repo"
export NANOCHAT_BASE_DIR=$root/nanochat
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
export TZ=Europe/Zurich

test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"

verify() {
    sha256sum --quiet -c "$root/source.sha256"
}

check_cutoff() {
    local cutoff
    cutoff=$(date -d '2026-12-17 04:00:00 +0100' +%s)
    if (( $(date +%s) >= cutoff )); then
        echo "Refusing to submit new jobs after cutoff (2026-12-17 04:00:00 CET)." >&2
        exit 1
    fi
}

submit_job() {
    local name=$1
    shift
    local job
    job=$(sbatch --parsable "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    job=${job%%;*}
    printf '%s\n' "$job" > "$root/jobs/${name}.job-id"
    printf '%s %s\n' "$name" "$job" >&2
    printf '%s\n' "$job"
}

branch_opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --gres=gpu:1 --mem=40G --time=03:00:00)
soup_opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --gres=gpu:1 --mem=40G --time=00:25:00)

case "${1:?Pass prepare, submit, branch, soup, collect, resubmit-branch, or resubmit-soup}" in
    prepare)
        mkdir -p "$root"/{logs,results,runs,jobs,nanochat/data} "$archive"
        exec 9>"$root/prepare.lock"
        flock -n 9
        test ! -e "$root/source.sha256"
        test ! -e "$root/plan.json"
        test "$(stat -c %d "$root")" = "$(stat -c %d "$archive")"

        # Verify read-only W53 inputs integrity without writing to W53.
        sha256sum --quiet -c "$w53/inputs.sha256"

        # Symlink shared read-only tokenizer and RL data.
        ln -sT "$w42/nanochat/tokenizer" "$root/nanochat/tokenizer"
        ln -sT "$w14/nanochat/data/rl" "$root/nanochat/data/rl"

        # Pin all read-only inputs: W53 SFT branches, RL code data, tokenizer, and W53 paired results.
        : > "$root/inputs.sha256"
        for rep in 1 2 3; do
            for b in 1 2; do
                sha256sum \
                    "$w53/branches/r0${rep}-b${b}/ready.json" \
                    "$w53/branches/r0${rep}-b${b}/nanochat/chatsft_checkpoints/tail/model_000025.pt" \
                    "$w53/branches/r0${rep}-b${b}/nanochat/chatsft_checkpoints/tail/meta_000025.json" \
                    >> "$root/inputs.sha256"
            done
        done
        for src in tinygsm mbpp; do
            sha256sum "$w14/nanochat/data/rl/$src/"{manifest.json,train.jsonl,val.jsonl} >> "$root/inputs.sha256"
        done
        find "$w42/nanochat/tokenizer" -maxdepth 1 -type f | sort | xargs sha256sum >> "$root/inputs.sha256"
        for arm in no-rl-control soup-then-rl-code soup-then-rl-mix rl-then-soup; do
            for rep in 1 2 3; do
                sha256sum \
                    "$w53/results/${arm}-r0${rep}.json" \
                    "$w53/results/${arm}-r0${rep}.predictions.jsonl" \
                    "$w53/results/${arm}-r0${rep}.calls.json" \
                    "$w53_archive/${arm}-r0${rep}/ingredients.json" \
                    >> "$root/inputs.sha256"
            done
        done
        sha256sum --quiet -c "$root/inputs.sha256"

        "$python" "$runner/study.py" "$root" prepare

        # Pin all runner scripts, plan, inputs manifest, capture helper, and fixed repo files.
        sha256sum \
            "$runner/run.sh" \
            "$runner/study.py" \
            "$root/plan.json" \
            "$root/inputs.sha256" \
            "$sft_final/shared/w5-capture.py" \
            "$repo/scripts/"{chat_rl,evaluate,plan_budget}.py \
            "$repo/nanochat/"{rl.py,rl_exclude.json,compute.py,engine.py,inference.py,gpt.py} \
            "$repo/solvers/default.py" \
            "$repo/data/val/"{math,code}_val.jsonl \
            > "$root/source.sha256"
        sha256sum --quiet -c "$root/source.sha256"
        bash -n "$runner/run.sh"
        echo "W70 prepare complete and source.sha256 pinned."
        ;;

    submit)
        exec 8>"$root/submit.lock"
        flock -n 8
        verify
        check_cutoff
        test ! -e "$root/jobs/b0.job-id"

        # Dry-run scheduler checks before real submission.
        sbatch --test-only "${branch_opts[@]}" --job-name="w70-test-b" --wrap="bash $runner/run.sh branch 0"
        sbatch --test-only "${soup_opts[@]}" --job-name="w70-test-s" --wrap="bash $runner/run.sh soup 1"

        # DAG strictly capped at <= 4 concurrent GPUs at all times:
        #   Lane 1+2: b0 (r01-b1), b1 (r01-b2) -> soup1 (r01) -> b4 (r03-b1) -\
        #                                                                       -> soup3 (r03)
        #   Lane 3+4: b2 (r02-b1), b3 (r02-b2) -> soup2 (r02) -> b5 (r03-b2) -/
        j_b0=$(submit_job b0 "${branch_opts[@]}" --job-name="w70-r01-b1" \
            --output="$root/logs/b0-%j.out" --error="$root/logs/b0-%j.err" \
            --wrap="bash $runner/run.sh branch 0")
        j_b1=$(submit_job b1 "${branch_opts[@]}" --job-name="w70-r01-b2" \
            --output="$root/logs/b1-%j.out" --error="$root/logs/b1-%j.err" \
            --wrap="bash $runner/run.sh branch 1")
        j_b2=$(submit_job b2 "${branch_opts[@]}" --job-name="w70-r02-b1" \
            --output="$root/logs/b2-%j.out" --error="$root/logs/b2-%j.err" \
            --wrap="bash $runner/run.sh branch 2")
        j_b3=$(submit_job b3 "${branch_opts[@]}" --job-name="w70-r02-b2" \
            --output="$root/logs/b3-%j.out" --error="$root/logs/b3-%j.err" \
            --wrap="bash $runner/run.sh branch 3")

        j_s1=$(submit_job soup1 "${soup_opts[@]}" --job-name="w70-soup-r01" \
            --dependency="afterok:${j_b0}:${j_b1}" \
            --output="$root/logs/soup1-%j.out" --error="$root/logs/soup1-%j.err" \
            --wrap="bash $runner/run.sh soup 1")
        j_s2=$(submit_job soup2 "${soup_opts[@]}" --job-name="w70-soup-r02" \
            --dependency="afterok:${j_b2}:${j_b3}" \
            --output="$root/logs/soup2-%j.out" --error="$root/logs/soup2-%j.err" \
            --wrap="bash $runner/run.sh soup 2")

        j_b4=$(submit_job b4 "${branch_opts[@]}" --job-name="w70-r03-b1" \
            --dependency="afterok:${j_s1}" \
            --output="$root/logs/b4-%j.out" --error="$root/logs/b4-%j.err" \
            --wrap="bash $runner/run.sh branch 4")
        j_b5=$(submit_job b5 "${branch_opts[@]}" --job-name="w70-r03-b2" \
            --dependency="afterok:${j_s2}" \
            --output="$root/logs/b5-%j.out" --error="$root/logs/b5-%j.err" \
            --wrap="bash $runner/run.sh branch 5")

        j_s3=$(submit_job soup3 "${soup_opts[@]}" --job-name="w70-soup-r03" \
            --dependency="afterok:${j_b4}:${j_b5}" \
            --output="$root/logs/soup3-%j.out" --error="$root/logs/soup3-%j.err" \
            --wrap="bash $runner/run.sh soup 3")

        echo "Submitted W70 DAG: b0=$j_b0 b1=$j_b1 b2=$j_b2 b3=$j_b3 soup1=$j_s1 soup2=$j_s2 b4=$j_b4 b5=$j_b5 soup3=$j_s3"
        ;;

    branch)
        verify
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        slot=${2:?Pass branch slot 0..5}
        exec 9>"$root/logs/branch-${slot}.lock"
        flock -n 9
        "$python" "$runner/study.py" "$root" branch "$slot"
        ;;

    soup)
        verify
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        rep=${2:?Pass replicate 1..3}
        exec 9>"$root/logs/soup-r0${rep}.lock"
        flock -n 9
        "$python" "$runner/study.py" "$root" soup "$rep"
        ;;

    collect)
        verify
        "$python" "$runner/study.py" "$root" collect | tee "$root/REPORT.md"
        ;;

    resubmit-branch)
        exec 8>"$root/submit.lock"
        flock -n 8
        verify
        check_cutoff
        slot=${2:?Pass branch slot 0..5}
        name="b${slot}"
        if [[ -f "$root/jobs/${name}.job-id" ]]; then
            cp "$root/jobs/${name}.job-id" "$root/jobs/${name}.job-id.prev"
        fi
        dep_arg=()
        if [[ -n ${3:-} ]]; then
            dep_arg=(--dependency="$3")
        fi
        j=$(submit_job "$name" "${branch_opts[@]}" "${dep_arg[@]}" --job-name="w70-${name}-r" \
            --output="$root/logs/${name}-%j.out" --error="$root/logs/${name}-%j.err" \
            --wrap="bash $runner/run.sh branch $slot")
        echo "Resubmitted $name -> $j"
        ;;

    resubmit-soup)
        exec 8>"$root/submit.lock"
        flock -n 8
        verify
        check_cutoff
        rep=${2:?Pass replicate 1..3}
        name="soup${rep}"
        if [[ -f "$root/jobs/${name}.job-id" ]]; then
            cp "$root/jobs/${name}.job-id" "$root/jobs/${name}.job-id.prev"
        fi
        dep_arg=()
        if [[ -n ${3:-} ]]; then
            dep_arg=(--dependency="$3")
        fi
        j=$(submit_job "$name" "${soup_opts[@]}" "${dep_arg[@]}" --job-name="w70-soup-r0${rep}-r" \
            --output="$root/logs/${name}-%j.out" --error="$root/logs/${name}-%j.err" \
            --wrap="bash $runner/run.sh soup $rep")
        echo "Resubmitted $name -> $j"
        ;;

    *)
        echo "Unknown command: $1" >&2
        exit 2
        ;;
esac
