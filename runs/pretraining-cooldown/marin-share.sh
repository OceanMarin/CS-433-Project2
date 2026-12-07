#!/usr/bin/env bash
set -euo pipefail

source_root=/scratch/bche/cs433-pretraining-cooldown-a5c7c4a
checkpoint=$source_root/20-40-40/base_checkpoints/d12
runner=$source_root/runner
parent=/scratch/bche/results/checkpoints
dest=$parent/bche_fm40_cp40_cd25_pre2457

python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); assert m["step"]==2457 and m["user_config"]["warmdown_ratio"]==0.25; stages=m["compute_ledger"]["stages"]; assert [s["stage"] for s in stages]==["base_train"]; assert stages[0]["mixture"]=={"fineweb":0.2,"finemath":0.4,"codeparrot":0.4}; print(m["compute_ledger"]["train_flops"])' "$checkpoint/meta_002457.json"
grep -E '/base_checkpoints/d12/(model_002457.pt|meta_002457.json)$' "$runner/20-40-40/checkpoints.sha256" | sha256sum -c -
for person in mollagno bozkurt; do
    getfacl -cp "$parent" | grep -Fx "user:$person:r-x"
done

if [[ ! -e $dest ]]; then
    staging=$(mktemp -d "$parent/.cooldown-stage.XXXXXX")
    mkdir "$staging/tokenizer"
    install -m 0600 "$checkpoint/"{model_002457.pt,meta_002457.json} "$staging/"
    install -m 0600 "$source_root/20-40-40/tokenizer/"{tokenizer.pkl,token_bytes.pt} "$staging/tokenizer/"
    install -m 0600 "$runner/RESULTS.md" "$staging/RESULTS.md"
    (cd "$staging" && sha256sum model_002457.pt meta_002457.json tokenizer/{tokenizer.pkl,token_bytes.pt} RESULTS.md > SHA256SUMS)
    setfacl -m u:mollagno:r-x,u:bozkurt:r-x,g::---,o::---,m::r-x "$staging" "$staging/tokenizer"
    setfacl -m u:mollagno:r--,u:bozkurt:r--,g::---,o::---,m::r-- "$staging/"{model_002457.pt,meta_002457.json,RESULTS.md,SHA256SUMS} "$staging/tokenizer/"{tokenizer.pkl,token_bytes.pt}
    mv -nT -- "$staging" "$dest"
    test ! -e "$staging"
fi

(cd "$dest" && sha256sum -c SHA256SUMS)
cmp "$dest/meta_002457.json" "$checkpoint/meta_002457.json"
for name in model_002457.pt tokenizer/tokenizer.pkl tokenizer/token_bytes.pt RESULTS.md; do
    case "$name" in
        model_002457.pt) source=$checkpoint/$name ;;
        RESULTS.md) source=$runner/$name ;;
        *) source=$source_root/20-40-40/$name ;;
    esac
    cmp "$dest/$name" "$source"
done
for person in mollagno bozkurt; do
    for d in "$dest" "$dest/tokenizer"; do
        getfacl -cp "$d" | grep -Fx "user:$person:r-x"
        getfacl -cp "$d" | grep -Fx 'mask::r-x'
    done
    for file in "$dest/"{model_002457.pt,meta_002457.json,RESULTS.md,SHA256SUMS} "$dest/tokenizer/"{tokenizer.pkl,token_bytes.pt}; do
        getfacl -cp "$file" | grep -Fx "user:$person:r--"
        getfacl -cp "$file" | grep -Fx 'mask::r--'
    done
done
printf '%s\n' "$dest"
