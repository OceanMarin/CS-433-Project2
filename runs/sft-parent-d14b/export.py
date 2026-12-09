"""Export verified W28b evaluations and the paired incremental stacking contrast."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

from report import ARMS, SEEDS, STEPS, compare, evaluation, read, verified_parent, verified_tail


def scored_runs(directory, arm, step, config, total):
    runs = []
    for seed in SEEDS:
        stem = directory / "results" / f"{arm}-s{seed}-{step}"
        runs.append(evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"), config, total))
    return runs


def export(root, historical_root, destination):
    plan = read(root / "preflight.json")
    receipts = (root / "job-receipts.psv").read_text().splitlines()
    assert len(receipts) == len(ARMS) * len(SEEDS)
    assert all(row.split("|")[1:3] == ["COMPLETED", "0:0"] for row in receipts)
    assert "Pending lineages — none." in (root / "results.md").read_text()
    entries = {}
    for arm in ARMS:
        for seed in SEEDS:
            tag = f"{arm}-s{seed}"
            assert (root / "results" / f"{tag}.tail25-ready").is_file()
            checkpoint_dir = root / "nanochat/chatsft_checkpoints" / tag
            parent = verified_parent(root, plan, arm, seed)
            for step in (25, *STEPS):
                verified_tail(root, plan, arm, seed, step, parent)
                assert (checkpoint_dir / f"model_{step:06}.pt").stat().st_size > 0
                if step == 25:
                    continue
                stem = root / "results" / f"{tag}-{step}"
                prefix = f"catalog/d14-20-40-40-s42_w28b-{tag}-t{step}"
                entries[prefix + ".json"] = stem.with_suffix(".json")
                entries[prefix + "_outputs.jsonl"] = stem.with_suffix(".predictions.jsonl")
                entries[prefix + "-meta.json"] = checkpoint_dir / f"meta_{step:06}.json"
    assert len(entries) == 81
    contrasts = {}
    for step in STEPS:
        config, total = plan["eval_config"], plan["exact_flops"][str(step)]
        sl256 = scored_runs(root, "sl256", step, config, total)
        stacked = scored_runs(root, "stacked", step, config, total)
        historical = scored_runs(historical_root, "t", step, config, total)
        contrasts[step] = {"stacked_vs_sl256": compare(stacked, sl256),
                           "sl256_vs_archive": compare(sl256, historical),
                           "stacked_vs_archive": compare(stacked, historical)}
    contrasts_path = root / "additional-contrasts.json"
    contrasts_path.write_text(json.dumps(contrasts, indent=2) + "\n", encoding="utf-8")
    for name in ("results.md", "job-receipts.psv", "additional-contrasts.json"):
        entries[name] = root / name
    with tarfile.open(destination, "w:gz") as bundle:
        for name, source in entries.items():
            bundle.add(source, arcname=name, recursive=False)
    print(hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__ == "__main__":
    export(*(Path(arg) for arg in sys.argv[1:]))
