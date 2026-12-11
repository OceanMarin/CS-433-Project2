#!/usr/bin/env bash
set -euo pipefail
source /scratch/bche/cs433-rl-soup-0d48585-w53/runner/setup.sh
pkg=/scratch/bche/cs433-rl-soup-0d48585-w53/pkg
sub=/scratch/bche/results/submission/w53-rl-code-r02
rm -rf "$pkg/nanochat" "$sub"
mkdir -p "$pkg/nanochat/data" "$pkg/nanochat/chatrl_checkpoints" /scratch/bche/results/submission
ln -sT "$w42/nanochat/tokenizer" "$pkg/nanochat/tokenizer"
for p in fineweb finemath_fullbudget codeparrot_fullbudget; do
    ln -sT "/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/corpus/data/$p" "$pkg/nanochat/data/$p"
done
ln -sT "$w42/nanochat/data/sft" "$pkg/nanochat/data/sft"
ln -sT "$w14/nanochat/data/rl" "$pkg/nanochat/data/rl"
ln -sT "$archive/soup-then-rl-code-r02" "$pkg/nanochat/chatrl_checkpoints/soup-then-rl-code-r02"
export NANOCHAT_BASE_DIR="$pkg/nanochat"
"$python" -m scripts.make_submission --model rl:soup-then-rl-code-r02:841 \
    --runner "$pkg/experiment.sh" --data-card "$pkg/data_card.json" --out "$sub" \
    2>&1 | tee "$pkg/make_submission.log"
"$python" "$pkg/verify_package.py" "$root" "$sub" 2>&1 | tee "$pkg/verify-ledger.log"
"$python" -m scripts.check_flops --depth 14 2>&1 | tee "$pkg/check_flops.log"
eval_job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G --time=00:05:00 \
    --job-name=w53-pkg-eval --output="$pkg/eval-%j.out" --error="$pkg/eval-%j.err" \
    --wrap="cd $repo && $python -m scripts.evaluate --submission $sub --output $sub/evaluation.json 2>&1 | tee $pkg/evaluate.log")
eval_job=${eval_job%%;*}
echo "$eval_job" > "$pkg/eval.job-id"
echo "pkg_eval_job=$eval_job"
