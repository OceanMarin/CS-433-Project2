#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
destination=$root/followup
mkdir -p "$destination"
w17=/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e
w18=/scratch/bche/cs433-pretrain-code-select-ctx_407bd4bf4c9a
for arm in a b; do
    bash "$runner/run.sh" single "$w17/$arm/nanochat/base_checkpoints/$arm/model_004737.pt" \
        "$destination/w17-$arm.json" --id "W17 ${arm^^}"
done
for arm in A-s42 B-s42; do
    bash "$runner/run.sh" single "$w18/$arm/nanochat/base_checkpoints/$arm/model_004737.pt" \
        "$destination/w18-$arm.json" --id "W18 ${arm%-s42}"
done
