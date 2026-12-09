#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phase=${1:?screen or sweep}
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/$phase-job-id"
if [[ $phase == screen ]]; then
    mkdir -p "$root"/{logs,results} "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
    link() {
        ln -sT -- "$2" "$1" 2>/dev/null || test "$(readlink "$1")" = "$2"
    }
    for name in data tokenizer; do
        link "$NANOCHAT_BASE_DIR/$name" "$original/nanochat/$name"
    done
    for seed in 1 2 42; do
        for tag in seed-$seed calculator-tail-s$seed regular-tail-s$seed; do
            link "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag" "$original/nanochat/chatsft_checkpoints/$tag"
        done
    done
    "$python" "$runner/preflight.py" "$root" "$original" > "$root/preflight.json"
    sha256sum "$runner/"{run.sh,capture.py,preflight.py} "$original/runner/trainer.py" \
        scripts/{chat_sft,evaluate}.py solvers/default.py > "$root/source.sha256"
    array=0-8%6
elif [[ $phase == sweep ]]; then
    test -s "$root/sweep-arm"
    array=0-2%3
else
    exit 2
fi
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 00:26:00 --time-min=00:14:00 --array="$array" --job-name="sft-calc-$phase" \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh $phase")
printf '%s\n' "${job%%;*}" | tee "$root/$phase-job-id"
