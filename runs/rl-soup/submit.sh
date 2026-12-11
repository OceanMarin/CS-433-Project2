#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
if [[ ${1:-screen} != recover-ctrl && ${1:-screen} != recover-rl ]]; then
    sha256sum --quiet -c "$root/source.sha256"
fi
exec 8>"$root/submit.lock"
flock -n 8

submit() {
    local stage=$1 job
    shift
    test ! -e "$root/$stage.job-id"
    local opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 --job-name="w53-$stage"
                --output="$root/logs/$stage-%A_%a.out" --error="$root/logs/$stage-%A_%a.err")
    job=$(sbatch --parsable "${opts[@]}" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$root/$stage.job-id"
    printf '%s %s\n' "$stage" "${job%%;*}"
}

sft_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=00:45:00)
ctrl_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=00:15:00)
rl_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=03:30:00)
gate_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c2 --mem=6G --time=00:10:00
           --wrap="bash $runner/submit.sh gate")

case ${1:-screen} in
    screen)
        sbatch --test-only "${sft_opts[@]}" --array=0-3%6 --wrap="bash $runner/run.sh sft"
        sbatch --test-only "${ctrl_opts[@]}" --array=0-1%6 --wrap="bash $runner/run.sh ctrl"
        sbatch --test-only "${rl_opts[@]}" --array=0-7%6 --wrap="bash $runner/run.sh rl"
        sbatch --test-only "${gate_opts[@]}"
        submit sft-screen "${sft_opts[@]}" --array=0-3%6 --wrap="bash $runner/run.sh sft"
        submit ctrl-screen "${ctrl_opts[@]}" --array=0-1%6 --wrap="bash $runner/run.sh ctrl" \
            --dependency="afterok:$(cat "$root/sft-screen.job-id")"
        submit rl-screen "${rl_opts[@]}" --array=0-7%6 --wrap="bash $runner/run.sh rl" \
            --dependency="afterok:$(cat "$root/ctrl-screen.job-id")"
        submit gate "${gate_opts[@]}" --dependency="afterok:$(cat "$root/rl-screen.job-id")"
        ;;
    gate)
        slots=$("$python" "$runner/study.py" "$root" gate)
        if [[ -n $slots ]]; then
            array_spec=$slots
            if [[ $slots == *,* ]]; then array_spec="$slots%6"; fi
            submit sft-r03 "${sft_opts[@]}" --array=4-5%6 --wrap="bash $runner/run.sh sft"
            submit ctrl-r03 "${ctrl_opts[@]}" --wrap="bash $runner/run.sh ctrl 2" \
                --dependency="afterok:$(cat "$root/sft-r03.job-id")"
            submit rl-r03 "${rl_opts[@]}" --array="$array_spec" --wrap="bash $runner/run.sh rl" \
                --dependency="afterok:$(cat "$root/ctrl-r03.job-id")"
        else
            echo "No RL arm cleared the W53 gate (mean >= 47.0% or delta vs control >= +1.0 pp)"
        fi
        ;;
    recover-ctrl)
        sed -i 's/\r$//' "$runner/"*.{sh,py}
        sha256sum --quiet -c "$root/inputs.sha256"
        test -f "$root/results/no-rl-control-r01.done"
        (cd "$archive/no-rl-control-r01" && sha256sum --quiet -c SHA256SUMS)
        sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$w41b/runner/design.py" \
            "$w41/runner/"{soup,report}.py "$w42/shared/"{trainer,adapter,parent_rows,boundaries,w5-trainer}.py \
            "$w42/selection/512.json" "$sft_final/shared/w5-capture.py" \
            "$repo/scripts/"{chat_rl,evaluate,plan_budget,chat_sft}.py \
            "$repo/nanochat/"{rl.py,rl_exclude.json,compute.py,engine.py,inference.py} \
            "$repo/solvers/default.py" "$repo/data/val/"{math,code}_val.jsonl \
            "$root/inputs.sha256" > "$root/source.sha256"
        sha256sum --quiet -c "$root/source.sha256"
        for script in "$runner/"*.sh; do bash -n "$script"; done
        scancel 5264673 5264674 || true
        for s in ctrl-screen rl-screen gate; do
            if [[ -f "$root/$s.job-id" ]]; then
                mv "$root/$s.job-id" "$root/$s.job-id.superseded"
            fi
        done
        sbatch --test-only "${ctrl_opts[@]}" --array=1 --wrap="bash $runner/run.sh ctrl"
        sbatch --test-only "${rl_opts[@]}" --array=0-7%6 --wrap="bash $runner/run.sh rl"
        sbatch --test-only "${gate_opts[@]}"
        submit ctrl-screen "${ctrl_opts[@]}" --array=1 --wrap="bash $runner/run.sh ctrl"
        submit rl-screen "${rl_opts[@]}" --array=0-7%6 --wrap="bash $runner/run.sh rl" \
            --dependency="afterok:$(cat "$root/ctrl-screen.job-id")"
        submit gate "${gate_opts[@]}" --dependency="afterok:$(cat "$root/rl-screen.job-id")"
        ;;
    recover-rl)
        sed -i 's/\r$//' "$runner/"*.{sh,py}
        sha256sum --quiet -c "$root/inputs.sha256"
        for done_tag in no-rl-control-r01 no-rl-control-r02 soup-then-rl-code-r01 soup-then-rl-code-r02 soup-then-rl-mix-r01 soup-then-rl-mix-r02; do
            test -f "$root/results/$done_tag.done"
            (cd "$archive/$done_tag" && sha256sum --quiet -c SHA256SUMS)
        done
        rm -rf "$root/runs/soup-then-rl-math-r01" "$root/runs/soup-then-rl-math-r02" \
               "$root/runs/rl-then-soup-r01" "$root/runs/rl-then-soup-r02" \
               "$root/results/soup-then-rl-math-r0"* "$root/results/rl-then-soup-r0"*
        "$python" -c '
import json
from pathlib import Path
root = Path("'"$root"'")
plan = json.loads((root / "plan.json").read_text())
unit = plan["unit_flops"]
for slot in plan["rl_runs"]:
    if slot["arm"] == "soup-then-rl-math":
        slot["math"], slot["code"], slot["total_rl_tokens"] = 39_000_000, 0, 39_000_000
    elif slot["arm"] == "rl-then-soup":
        slot["math"], slot["code"], slot["total_rl_tokens"] = 9_750_000, 9_750_000, 39_000_000
    slot["planned_rl_flops"] = round(slot["total_rl_tokens"] * 1.35 * unit)
    slot["planned_total_flops"] = slot["start_flops"] + slot["planned_rl_flops"]
(root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
'
        sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$w41b/runner/design.py" \
            "$w41/runner/"{soup,report}.py "$w42/shared/"{trainer,adapter,parent_rows,boundaries,w5-trainer}.py \
            "$w42/selection/512.json" "$sft_final/shared/w5-capture.py" \
            "$repo/scripts/"{chat_rl,evaluate,plan_budget,chat_sft}.py \
            "$repo/nanochat/"{rl.py,rl_exclude.json,compute.py,engine.py,inference.py} \
            "$repo/solvers/default.py" "$repo/data/val/"{math,code}_val.jsonl \
            "$root/inputs.sha256" > "$root/source.sha256"
        sha256sum --quiet -c "$root/source.sha256"
        for script in "$runner/"*.sh; do bash -n "$script"; done
        scancel 5274587 || true
        for s in rl-screen gate; do
            if [[ -f "$root/$s.job-id" ]]; then
                mv "$root/$s.job-id" "$root/$s.job-id.superseded-rl"
            fi
        done
        sbatch --test-only "${rl_opts[@]}" --array=0,3,4,7%6 --wrap="bash $runner/run.sh rl"
        sbatch --test-only "${gate_opts[@]}"
        submit rl-screen "${rl_opts[@]}" --array=0,3,4,7%6 --wrap="bash $runner/run.sh rl"
        submit gate "${gate_opts[@]}" --dependency="afterok:$(cat "$root/rl-screen.job-id")"
        ;;
    *) exit 2 ;;
esac
