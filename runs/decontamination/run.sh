#!/usr/bin/env bash
# CPU-only reproduction of the W58 decontamination audit on Kuma login node (no GPU).
set -euo pipefail

PY=/scratch/bche/cs433-marin-integration-9796ab9/repo/.venv/bin/python
OUT_DIR=/scratch/bche/cs433-decontamination-w58
SUITE=/scratch/bche/cs433-marin-integration-9796ab9/repo/data/val
W41B=/scratch/bche/cs433-weight-averaging-6a85a28-w41b/results

mkdir -p "$OUT_DIR"

"$PY" -u runs/decontamination/scan.py \
    --suite "$SUITE" \
    --only gsm8k,mbpp,tinygsm,metamathqa,magicoder,rl_gsm8k,rl_mbpp,rl_tinygsm \
    --workers 32 \
    --out "$OUT_DIR/sft_rl_scan.json"

"$PY" -u runs/decontamination/scan.py --suite "$SUITE" --only codeparrot_fullbudget --workers 16 --out "$OUT_DIR/codeparrot_scan.json"
"$PY" -u runs/decontamination/scan.py --suite "$SUITE" --only finemath_fullbudget --workers 16 --out "$OUT_DIR/finemath_scan.json"
"$PY" -u runs/decontamination/scan.py --suite "$SUITE" --only fineweb --workers 16 --out "$OUT_DIR/fineweb_scan.json"

"$PY" runs/decontamination/report.py \
    --scan "$OUT_DIR/fineweb_scan.json" "$OUT_DIR/finemath_scan.json" "$OUT_DIR/codeparrot_scan.json" "$OUT_DIR/sft_rl_scan.json" \
    --w38-s42 results/pretraining/bases/d14-check/d14-20-40-40-s123/d14-20-40-40-s123_w38-stack512-short-s42-t100_outputs.jsonl \
    --w38-s1 results/pretraining/bases/d14-check/d14-20-40-40-s123/d14-20-40-40-s123_w38-stack512-short-s1-t100_outputs.jsonl \
    --w38-s2 results/pretraining/bases/d14-check/d14-20-40-40-s123/d14-20-40-40-s123_w38-stack512-short-s2-t100_outputs.jsonl \
    --soup-preds "split2-r01=$W41B/split2-r01.predictions.jsonl" "split2-r02=$W41B/split2-r02.predictions.jsonl" "split2-r03=$W41B/split2-r03.predictions.jsonl" \
    --out "$OUT_DIR/consolidated_report.json"
