#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
transfer=$HOME/.cs433-transfer/$(basename "$root")
final=/scratch/bche/cs433-sft-final-d14-9796ab9
shared_w2=/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e/d14
mkdir -p "$transfer/predictions"
for arm in W2 "$@"; do
    mkdir -p "$transfer/predictions/$arm"
    for seed in 1 2 42 3 4; do
        out=$root/$arm
        if [[ $arm == W2 ]]; then
            out=$final
            if [[ $seed == 3 || $seed == 4 ]]; then
                out=$shared_w2
            fi
        fi
        for tail in 50 75 100; do
            filename=t-s$seed-$tail.predictions.jsonl
            target=$transfer/predictions/$arm/$filename
            test -s "$out/results/$filename"
            cp "$out/results/$filename" "$target.partial"
            mv -T "$target.partial" "$target"
        done
    done
done
