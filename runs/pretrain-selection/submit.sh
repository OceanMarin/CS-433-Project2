#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

work=/work/cs-433/team_test/bche
transfer=$work/$(basename "$root")-transfer
mkdir -p "$root/logs" "$root/shared"
exec 9>"$root/submit.lock"
flock -n 9
if [[ ! -s $root/preflight.json ]]; then
    (cd "$transfer" && sha256sum -c corpus.tar.sha256)
    tar -xf "$transfer/corpus.tar" -C "$root"
    (cd "$root" && sha256sum -c outputs.sha256)
    for item in tokenizer data/fineweb data/finemath_fullbudget data/codeparrot_fullbudget data/sft; do
        target=$w2/corpus/$item
        test -e "$target"
        ln -sT "$target" "$corpus/$item" 2>/dev/null || test "$(readlink "$corpus/$item")" = "$target"
    done
    sha256sum -c "$combo/trainer.sha256"
    sha256sum -c "$schedule/runner/protected.sha256"
    cp "$combo/runner/trainer.py" "$combo/w5-trainer.py" "$schedule/seeded_sft.py" "$root/shared/"
    cp /scratch/bche/cs433-pretrain-mixture-full-b151a71/runner/bpb.py "$root/shared/"
    printf '%s  %s\n' fe963e0248af37afeea5c571f251a264b08dfe724c15d478e03be5acf0efda14 \
        "$root/shared/bpb.py" | sha256sum -c -
    sha256sum "$root/shared/"*.py "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" \
        "$runner/run.sh" "$runner/sft.sh" "$runner/verify.py" > "$root/source.sha256"
    NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
    mv -T "$root/preflight.json.tmp" "$root/preflight.json"
fi

common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
if [[ ! -s $root/train-job-id ]]; then
    train=("${common[@]}" --gres=gpu:4 -c32 -t 04:00:00 --array=0-1%1 --job-name=w10-select-pre
           --output="$root/logs/pre-%A_%a.log" --wrap="bash $runner/run.sh")
    sbatch --test-only "${train[@]}"
    job=$(sbatch --parsable "${train[@]}")
    printf '%s\n' "${job%%;*}" | tee "$root/train-job-id"
fi
if [[ ! -s $root/sft-job-id ]]; then
    train_job=$(cat "$root/train-job-id")
    sft=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:00:00 --array=0-5%3 --job-name=w10-select-sft
         --dependency="afterok:$train_job" --kill-on-invalid-dep=yes
         --output="$root/logs/sft-%A_%a.log" --wrap="bash $runner/sft.sh")
    sbatch --test-only "${sft[@]}"
    job=$(sbatch --parsable "${sft[@]}")
    printf '%s\n' "${job%%;*}" | tee "$root/sft-job-id"
fi
