"""Stage the twelve W21 terminal RL evaluations under their frozen catalog bases."""

import shutil
import sys
from pathlib import Path

from report import load, suite_groups
from verify import CAP, DOSE, SEEDS, read


def stage(repo, snapshot):
    groups = suite_groups(repo)
    files = []
    largest = count = 0
    print("Base\tRecipe\tSeed\tRL step\tCode tokens\tTerminal FLOPs\tScore")
    for base in ("control", "math60"):
        folder = repo / "results/pretraining/bases/anneal-d14" / base
        pretrain, = read(folder / "base-meta.json")["compute_ledger"]["stages"]
        for recipe in ("original", "stacked"):
            for seed in SEEDS:
                stem = snapshot / f"{base}-{recipe}-s{seed}"
                audit = read(stem.with_suffix(".rl.json"))
                step = audit["terminal_step"]
                assert step == max(map(int, audit["checkpoints"])), stem
                ledgers = list(audit["checkpoints"].values())
                assert all(0 < row["flops"] <= CAP for row in ledgers), stem
                largest = max(largest, *(int(row["flops"]) for row in ledgers))
                count += len(ledgers)
                terminal = audit["checkpoints"][str(step)]
                summary = stem.with_name(stem.name + "-rlfinal.json")
                predictions = stem.with_name(stem.name + "-rlfinal.predictions.jsonl")
                metadata = stem.with_name(stem.name + "-rlfinal-meta.json")
                tag = f"t-s{seed}" if recipe == "original" else f"stacked-tail-s{seed}"
                parts, flops = load(summary, predictions, groups, model=f"rl:{tag}:{step}")
                ledger = read(metadata)["compute_ledger"]
                stages = ledger["stages"]
                assert stages[0] == pretrain, metadata
                assert [entry["stage"] for entry in stages] == ["base_train", "sft", "sft", "rl"], metadata
                assert [entry["step"] for entry in stages[1:3]] == [1416, 25], metadata
                rl = stages[-1]
                assert rl["step"] == step and rl["parent"] == f"sft:{tag}:25", metadata
                assert rl["math_tokens"] == 0 and rl["code_tokens"] == terminal["tokens"] >= DOSE, metadata
                assert flops == ledger["train_flops"] == terminal["flops"] <= CAP, metadata
                prefix = f"{base}_w32-w21-{recipe}-rl5m-s{seed}-t{step}"
                for src, suffix in ((summary, ".json"), (predictions, "_outputs.jsonl"),
                                    (metadata, "-meta.json")):
                    dest = folder / (prefix + suffix)
                    if dest.exists() and dest.read_bytes() != src.read_bytes():
                        raise ValueError(f"Catalog entry already exists with different contents: {dest}")
                    files.append((src, dest))
                score = 25 * sum(part.mean() for part in parts)
                print(f"{base}\t{recipe}\t{seed}\t{step}\t{terminal['tokens']:.0f}\t{flops:.0f}\t{score:.2f}%")
    for src, dest in files:
        if not dest.exists():
            shutil.copyfile(src, dest)
    print(f"Verified {count} saved RL ledgers, maximum {largest:,} FLOPs. Staged {len(files)} catalog files.")


if __name__ == "__main__":
    stage(Path.cwd(), Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "snapshot/w21-factorial")
