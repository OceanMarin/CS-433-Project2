#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
mkdir -p "$root"/{logs,results} "$NANOCHAT_BASE_DIR"

submission=${1:?Use pretrain, sft, or sft-retry}
stage=$submission
case "$submission" in
pretrain)
    test ! -e "$root/pretrain-job-id"
    for item in data tokenizer; do
        link=$NANOCHAT_BASE_DIR/$item
        ln -sT "$w2/corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$w2/corpus/$item"
    done
    cp "$schedule/seeded_sft.py" "$root/seeded_sft.py"
    cp "$combo/runner/trainer.py" "$root/tail_trainer.py"
    cp "$combo/runner/report.py" "$root/combo_report.py"
    cp "$calculator/runner/trainer.py" "$root/w5-trainer.py"
    sha256sum --quiet -c "$schedule/runner/protected.sha256"
    sha256sum "$repo"/{scripts/base_train.py,scripts/chat_sft.py,nanochat/dataloader.py,nanochat/gpt.py} \
        "$w2/inputs.json" "$w2/runner/configs/mixtures/fullbudget-pretrain.json" \
        "$root"/{seeded_sft.py,tail_trainer.py,w5-trainer.py,combo_report.py} \
        "$runner"/{run.sh,setup.sh,schedule_train.py,bpb.py,verify.py} > "$root/inputs.sha256"
    "$python" "$runner/verify.py" preflight "$root" "$w2"
    args=(--gres=gpu:4 -c32 -t 05:00:00 --job-name=w11-anneal --output="$root/logs/pretrain-%j.log")
    ;;
sft|sft-retry)
    test ! -e "$root/$submission-job-id"
    if [[ $submission == sft-retry ]]; then
        test -s "$root/sft-job-id"
        test -s "$root/first-sft-receipts.psv"
        test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
        "$python" "$runner/verify.py" base "$root"
    fi
    stage=sft
    args=(--gres=gpu:1 -c8 --mem=40G -t 01:00:00 --array=0-2%3 --job-name=w11-combo
          --output="$root/logs/combo-%A_%a.log")
    if [[ $submission == sft ]]; then
        pretrain=$(cat "$root/pretrain-job-id")
        args+=(--dependency="afterok:$pretrain" --kill-on-invalid-dep=yes)
    fi
    ;;
*) exit 2 ;;
esac

args+=(-A cs-433 --qos=academic -p l40s -N1 -n1 --wrap="bash $runner/run.sh $stage")
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/$submission-job-id"
