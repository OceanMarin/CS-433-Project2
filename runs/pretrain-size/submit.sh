#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
slurm=(-A cs-433 --qos=academic -p l40s -N1 -n1)

submit() {
    local receipt=$1 job
    shift
    if [[ ! -s $receipt ]]; then
        sbatch --test-only "${slurm[@]}" "$@" >&2
        job=$(sbatch --parsable "${slurm[@]}" "$@")
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    cat "$receipt"
}

# W2 has two pretraining arms, so keep only one W8 arm running at a time.
base_job=$(submit "$root/train-job-id" --gres=gpu:4 -c32 -t 05:00:00 \
    --array=0-1%1 --job-name=pretrain-size --output="$root/logs/base-%A_%a.log" \
    --wrap="bash $runner/run.sh")
printf 'Pretraining array %s\n' "$base_job"
for i in 0 1; do
    depths=(d10 d16)
    depth=${depths[i]}
    job=$(submit "$root/$depth/sft-job-id" --gres=gpu:1 -c8 --mem=40G -t 01:30:00 \
        --array=0-2%3 --dependency="afterok:${base_job}_$i" --kill-on-invalid-dep=yes \
        --job-name="size-combo-$depth" --output="$root/logs/$depth-sft-%A_%a.log" \
        --wrap="bash $runner/sft.sh $depth")
    printf '%s Combo B array %s\n' "$depth" "$job"
done
