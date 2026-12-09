#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
snapshot=$(mktemp -d "$root/snapshot.XXXXXX")
archive=$(mktemp "$root/archive.XXXXXX")
trap 'rm -rf -- "$snapshot"; rm -f -- "$archive"' EXIT

copy_pair() {
    local source=$1 dest=$2
    if [[ -s $source.json && -s $source.predictions.jsonl ]]; then
        cp -- "$source.json" "$source.predictions.jsonl" "$dest/"
    fi
}

cd "$snapshot"
mkdir w17a w17b w21 w24 w29 w31 w25b w25b-stacked w28b w32 w21-factorial
arith=$(dirname "$w17")
w25b=/scratch/bche/cs433-rl-in-budget-w25b-a71e30b4
stacked=/scratch/bche/cs433-rl-in-budget-w25b-stacked-b3686a9d
original=/scratch/bche/cs433-attribution-ctx_e6d3fb22bca5
w21_factorial=/scratch/bche/cs433-attribution-w21-ctx_3b7e303f9f86
for seed in 1 2 42; do
    for step in 50 75 100; do
        for arm in a b; do
            r=$arith/$arm/results
            if [[ -f $r/completed-$seed ]]; then
                copy_pair "$r/t-s$seed-$step" "w17$arm"
            fi
        done
        for arm in control sl256 stacked; do
            if [[ -f $w28b/results/$arm-s$seed.done ]]; then
                copy_pair "$w28b/results/$arm-s$seed-$step" w28b
            fi
        done
    done
    for arm in control stacked; do
        tag=$arm-s$seed
        if [[ -f $stacked/results/$tag.complete ]]; then
            for step in start step-25 step-50 final; do
                copy_pair "$stacked/results/$tag-$step" w25b-stacked
            done
        fi
    done
    for arm in control large-code large-mixed; do
        tag=$arm-s$seed
        if [[ -f $w25b/results/$tag.complete ]]; then
            copy_pair "$w25b/results/$tag-final" w25b
        fi
    done
    for fixture in \
        w21:cs433-pretrain-anneal-d14-24da165 \
        w24:cs433-pretrain-data-budget-w24-8228aa97 \
        w29:cs433-pretrain-doc-packing-w29-d261b9 \
        w31:cs433-pretrain-mixture-d14-w31-86676bb; do
        label=${fixture%%:*}
        source=/scratch/bche/${fixture#*:}/control/results
        if [[ -f $source/completed-$seed ]]; then
            copy_pair "$source/t-s$seed-75" "$label"
        fi
    done
    for base in w2 a; do
        for recipe in original sl256 stacked; do
            stem=$original/results/$base-$recipe-s$seed
            if [[ -f $stem.done ]]; then
                cp -- "$stem.rl.json" w32/
                for step in t25 t75 rl25 rl50 rlfinal; do
                    copy_pair "$stem-$step" w32
                done
            fi
        done
    done
    for base in control math60; do
        for recipe in original stacked; do
            stem=$w21_factorial/results/$base-$recipe-s$seed
            if [[ -f $stem.done ]]; then
                audit=w21-factorial/$(basename "$stem").rl.json
                "$python" "$w21_factorial/runner/verify.py" finish \
                    "$w21_factorial" "$base" "$recipe" "$seed" > "$audit"
                cmp "$stem.rl.json" "$audit"
                step=$("$python" "$w21_factorial/runner/verify.py" endpoints "$audit" |
                    awk '$1 == "rlfinal" {print $2}')
                tag=t-s$seed
                [[ $recipe != stacked ]] || tag=stacked-tail-s$seed
                if [[ -n $step ]]; then
                    printf -v meta 'meta_%06d.json' "$step"
                    cp -- "$w21_factorial/$base/nanochat/chatrl_checkpoints/$tag/$meta" \
                        "w21-factorial/$(basename "$stem")-rlfinal-meta.json"
                fi
                for step in t25 rl25 rl50 rlfinal; do
                    copy_pair "$stem-$step" w21-factorial
                done
            fi
        done
    done
done
tar -czf "$archive" -- *
mv -T "$archive" "$root/snapshot.tar.gz"
printf '%s\n' "$root/snapshot.tar.gz"
