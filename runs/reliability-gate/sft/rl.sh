#!/usr/bin/env bash
# Sourced after selecting one saved RL start and taking its task lock.
"$python" "$runner/verify_rl.py" start "$root" "$arm" "$seed"
stem=$root/results/$tail-25
"$python" -m scripts.evaluate --model "sft:$tail:25" \
    --output "$stem.json" --save-outputs "$stem.predictions.jsonl"
"$python" -m scripts.chat_rl --model-tag "$tail" --model-step 25 \
    --math-tokens 0 --code-tokens 5000000 --save-every 25
"$python" "$runner/verify_rl.py" select "$root" "$arm" "$seed" > "$root/results/$tail.selection.tmp"
mv -T "$root/results/$tail.selection.tmp" "$root/results/$tail.selection.tsv"
while read -r label step; do
    stem=$root/results/$tail-$label
    "$python" -m scripts.evaluate --model "rl:$tail:$step" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl"
done < "$root/results/$tail.selection.tsv"
touch "$root/results/$tail.done"
