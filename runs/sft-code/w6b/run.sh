#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export HF_HUB_OFFLINE=1
arm=$1
seeds=(1 2 42)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
tag=$arm-s$seed
mix=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5
if [[ $arm == magicoder-broad ]]; then
    epochs=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["broad_epochs"])' "$root/dose.json")
    mix+=,magicoder_broad:$epochs
fi
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag"
"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/fixed_sft.py" --seed "$seed" \
    --source base --model-tag "$base_tag" --model-step 6977 --output-tag "$tag" \
    --mixture "$mix" --load-optimizer 0 --num-iterations 1120 --fixed-steps 939 \
    --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --val-every 0 --save-every 100 --run dummy
for entry in final:939 mid:700; do
    "$python" -m scripts.evaluate --model "sft:$tag:${entry#*:}" \
        --output "$root/results/$tag-${entry%:*}.json" \
        --save-outputs "$root/results/$tag-${entry%:*}.predictions.jsonl"
done

diagnose() {
    local tag=$1
    local reference=$2
    "$python" "$diagnosis/raw.py" --model "sft:$tag:939" --reference "$reference" \
        --output "$root/results/$tag.raw.jsonl" > "$root/results/$tag.audit.json"
    "$python" "$diagnosis/analyze_raw.py" "$root/results/$tag.raw.jsonl" "$root/results/$tag.diagnostics.json"
}
diagnose "$tag" "$root/results/$tag-final.predictions.jsonl"
if [[ $arm == control-939 ]]; then
    diagnose "magicoder-64-s$seed" "$previous/results/magicoder-64-s$seed-final.predictions.jsonl"
fi
