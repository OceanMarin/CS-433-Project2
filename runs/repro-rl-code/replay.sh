#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
repo=$root/repo
scratch=/scratch/bche
historical=$scratch/cs433-rl-soup-0d48585-w53
package=$scratch/results/submission/w53-rl-code-r02
frozen=$scratch/cs433-marin-integration-9796ab9/repo
w42=$scratch/cs433-stack512-confirm-w42-bfcd01
export PATH="$frozen/.venv/bin:$PATH"
export PYTHONPATH="$repo:$repo/runs/sft-redesign"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
cd "$repo"

case "${1:?Pass prepare, submit, run or collect}" in
    prepare)
        test ! -e "$root/reference.json"
        mkdir -p "$root"/{logs,inputs/base_checkpoints,inputs/data}
        sha256sum --quiet -c "$historical/source.sha256"
        for file in scripts/chat_rl.py nanochat/{rl,engine,inference,common,compute,gpt,optim}.py \
            scripts/evaluate.py solvers/default.py; do
            cmp "$repo/$file" "$frozen/$file"
        done
        for file in data/val/{math,code}_val.jsonl; do
            cmp <(sed 's/\r$//' "$repo/$file") <(sed 's/\r$//' "$frozen/$file")
        done
        cmp runs/repro-rl-code/compat/scripts/chat_sft.py "$frozen/scripts/chat_sft.py"
        for file in adapter.py boundaries.py parent_rows.py; do
            cmp "runs/sft-redesign/$file" "$w42/shared/$file"
        done
        cmp runs/sft-combo/trainer.py "$w42/shared/trainer.py"
        cmp runs/sft-calculator/trainer.py "$w42/shared/w5-trainer.py"
        ln -sT "$(readlink -f "$historical/nanochat/base_checkpoints/w2")" "$root/inputs/base_checkpoints/w2"
        ln -sT "$(readlink -f "$historical/nanochat/tokenizer")" "$root/inputs/tokenizer"
        # Resolve each original data source before linking so replay does not
        # need the W53 study directory once these inputs are frozen.
        mkdir "$root/inputs/data/sft"
        for source in gsm8k mbpp tinygsm metamathqa; do
            ln -sT "$(readlink -f "$historical/nanochat/data/sft/$source")" "$root/inputs/data/sft/$source"
        done
        ln -sT "$(readlink -f "$historical/nanochat/data/rl")" "$root/inputs/data/rl"
        sha256sum "$w42/selection/512.json" | cut -d ' ' -f 1 > "$root/selection.sha256"
        python runs/repro-rl-code/audit.py reference "$root" "$historical" "$package"
        find "$repo" -type f -print0 | sort -z | xargs -0 sha256sum > "$root/source.sha256"
        sha256sum "$root"/{replay.sh,reference.json,selection.sha256} >> "$root/source.sha256"
        bash -n runs/experiment-rl-code.sh
        ;;
    submit)
        exec 8>"$root/submit.lock"
        flock -n 8
        sha256sum --quiet -c "$root/source.sha256"
        mapfile -t nodes < <(sinfo -p l40s -N -h -o '%N' | sort -u)
        test "${#nodes[@]}" -ge 2
        left=() right=()
        for i in "${!nodes[@]}"; do
            if (( i % 2 == 0 )); then left+=("${nodes[i]}"); else right+=("${nodes[i]}"); fi
        done
        for rep in a b; do
            if [[ -s $root/$rep.job-id ]]; then continue; fi
            pool=("${left[@]}")
            if [[ $rep == b ]]; then pool=("${right[@]}"); fi
            excluded=$(IFS=,; printf '%s' "${pool[*]}")
            opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --gres=gpu:1
                  --mem=40G --time=06:00:00 --exclude="$excluded" --job-name="w53-repro-$rep"
                  --output="$root/logs/$rep-%j.out" --error="$root/logs/$rep-%j.err"
                  --wrap="bash $root/replay.sh run $rep")
            sbatch --test-only "${opts[@]}"
            job=$(sbatch --parsable "${opts[@]}")
            [[ ${job%%;*} =~ ^[0-9]+$ ]]
            printf '%s\n' "${job%%;*}" | tee "$root/$rep.job-id"
        done
        ;;
    run)
        sha256sum --quiet -c "$root/source.sha256"
        rep=$2
        [[ $rep == a || $rep == b ]]
        out=$root/$rep
        mkdir "$out" "$out/nanochat"
        export NANOCHAT_BASE_DIR=$out/nanochat SUBMISSION_DIR=$out/submission
        export TORCHINDUCTOR_CACHE_DIR=$out/inductor TRITON_CACHE_DIR=$out/triton XDG_CACHE_HOME=$out/cache
        printf '%s\n' "$SLURMD_NODENAME" > "$out/node"
        nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$out/gpu.csv"
        for name in base_checkpoints data tokenizer; do
            ln -sT "$root/inputs/$name" "$NANOCHAT_BASE_DIR/$name"
        done
        source runs/experiment-rl-code.sh
        run_policy
        actual=$(sha256sum "$NANOCHAT_BASE_DIR/w53-parent-view/selection/512.json" | cut -d ' ' -f 1)
        test "$(cat "$root/selection.sha256")" = "$actual"
        python runs/repro-rl-code/audit.py verify "$out"
        touch "$out/done"
        ;;
    collect)
        sha256sum --quiet -c "$root/source.sha256"
        sacct -X -j "$(cat "$root/a.job-id"),$(cat "$root/b.job-id")" -o JobID,State,ExitCode,Elapsed,NodeList
        python runs/repro-rl-code/audit.py collect "$root" | tee "$root/REPORT.md"
        ;;
    *) exit 2 ;;
esac
