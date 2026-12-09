#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared" "$corpus/data"
exec 9>"$root/submit.lock"
flock -n 9
if [[ ! -s $root/preflight.json ]]; then
    sha256sum -c "$final/source.sha256"
    sha256sum -c "$check/source.sha256"
    sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
    cp "$check/shared/"*.py "$root/shared/"
    cp "$check/runner/verify.py" "$root/shared/check_verify.py"
    cp "$check/runner/"{bpb,initialize}.py "$root/shared/"
    cp "$check/w2-d14/bpb.json" "$root/shared/w2-bpb.json"
    sed 's/^from verify import /from check_verify import /' "$check/runner/report.py" > "$root/shared/reference_report.py"
    for item in tokenizer data/fineweb data/finemath_fullbudget data/codeparrot_fullbudget data/sft; do
        target=$w2/corpus/$item
        link=$corpus/$item
        test -e "$target"
        ln -sT "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
    done
    NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
    NANOCHAT_BASE_DIR=$corpus "$python" "$runner/resume.py" "$repo/scripts/base_train.py" --smoke
    sha256sum "$repo/scripts/base_train.py" "$repo/nanochat/dataloader.py" "$repo/scripts/chat_sft.py" \
        "$repo/nanochat/gpt.py" "$root/shared/"*.py "$runner/"{setup,run,sft,submit,collect,stage}.sh \
        "$runner/"{verify,report,resume}.py "$root/shared/w2-bpb.json" > "$root/source.sha256"
    mv "$root/preflight.json.tmp" "$root/preflight.json"
fi
if [[ ${1:-} == preflight ]]; then
    exit 0
fi
[[ ${1:-} == screen ]]
when=()
if [[ ${2:-} ]]; then
    when=(--begin="$2")
else
    bash "$runner/stage.sh"
fi
common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
if [[ ! -s $root/train-job-id ]]; then
    # The shared four-GPU user limit permits one W2-sized base at a time.
    # The control and both candidates use the identical node and GPUs.
    jobs=("${common[@]}" "${when[@]}" --gres=gpu:4 -c32 -t 16:00:00 --requeue --job-name=w24-three-pre
          --output="$root/logs/paired-base-%j.log"
          --wrap="set -e; bash $runner/stage.sh; for arm in control quality fresh; do W24_ARM=\$arm bash $runner/run.sh; done")
    sbatch --test-only "${jobs[@]}"
    job=$(sbatch --parsable "${jobs[@]}")
    printf '%s\n' "${job%%;*}" | tee "$root/train-job-id"
fi
for arm in "${arms[@]}"; do
    out=$root/$arm
    mkdir -p "$out"
    exports="ALL,W24_ARM=$arm"
    if [[ ! -s $out/sft-job-id ]]; then
        jobs=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%3
              --dependency="afterok:$(cat "$root/train-job-id")" --kill-on-invalid-dep=yes
              --job-name="w24-$arm-sft" --export="$exports" --output="$root/logs/$arm-sft-%A_%a.log"
              --wrap="bash $runner/sft.sh")
        sbatch --test-only "${jobs[@]}"
        job=$(sbatch --parsable "${jobs[@]}")
        printf '%s\n' "${job%%;*}" | tee "$out/sft-job-id"
    fi
done
