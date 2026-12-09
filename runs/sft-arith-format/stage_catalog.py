"""Verify all saved W26 checkpoints and package the catalog files."""

import hashlib
from pathlib import Path
import sys
import tarfile

from report import SEEDS, STEPS, checkpoint, read


RECIPES = {"c": "w26-control", "g": "w26-gsm8k-structured", "m": "w26-metamathqa-short"}
BASE = "d14-20-40-40-s42"


def stage(root):
    plan = read(root / "preflight.json")
    results = read(root / "collected.json")
    assert not results["missing"] and len(results["rows"]) == 27
    files = {}
    totals = {}
    for arm, recipe in RECIPES.items():
        for seed in SEEDS:
            tag = f"{arm}-s{seed}"
            checkpoints = root / "nanochat" / "chatsft_checkpoints" / tag
            assert {p.name for p in checkpoints.glob("meta_*.json")} == {
                f"meta_{step:06}.json" for step in (25, *STEPS)
            }
            for step in (25, *STEPS):
                flops, _ = checkpoint(root, plan, arm, seed, step)
                totals.setdefault(step, set()).add(flops)
                if step not in STEPS:
                    continue
                assert flops == results["rows"][f"{tag}-{step}"]["flops"]
                stem = f"{BASE}_{recipe}-s{seed}-t{step}"
                source = root / "results" / f"{tag}-{step}"
                files[f"catalog/{stem}.json"] = source.with_suffix(".json")
                files[f"catalog/{stem}_outputs.jsonl"] = source.with_suffix(".predictions.jsonl")
                files[f"catalog/{stem}-meta.json"] = checkpoints / f"meta_{step:06}.json"
    assert len(files) == 81 and all(len(values) == 1 for values in totals.values())
    files["evidence/REPORT.md"] = root / "report.md"
    for path in files.values():
        assert path.is_file() and path.stat().st_size
    archive = root / "w26-catalog.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for name, path in sorted(files.items()):
            output.add(path, arcname=name)
    print(f"Verified 36 checkpoint ledgers and archived 81 catalog files plus the paired report.")
    for step, (flops,) in sorted(totals.items()):
        print(f"Tail {step}: {flops:.15e} FLOPs")
    print(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive}")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
