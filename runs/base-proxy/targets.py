"""Extract fixed, three-seed SFT panels from the local catalog and pin item IDs."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re


SEEDS = (1, 2, 42)
EXPECTED = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def suite_items(suite):
    items = [row for family in ("math", "code") for row in read_jsonl(suite / f"{family}_val.jsonl")]
    assert len(items) == len({row["id"] for row in items}) == 638
    assert {subset: sum(row["subset"] == subset for row in items) for subset in EXPECTED} == EXPECTED
    return sorted((row["id"], row["subset"]) for row in items)


def vector(path, items):
    rows = read_jsonl(path)
    lookup = {row["id"]: row for row in rows}
    assert len(lookup) == len(rows) == len(items), path
    assert set(lookup) == {item_id for item_id, _ in items}, path
    assert all(lookup[item_id]["subset"] == subset and type(lookup[item_id]["correct"]) is bool
               for item_id, subset in items), path
    return "".join(str(int(lookup[item_id]["correct"])) for item_id, _ in items)


def contract(meta):
    phases = tuple((stage["step"], stage["tokens"], stage["mixture"])
                   for stage in meta["compute_ledger"]["stages"] if stage["stage"] == "sft")
    config = meta["user_config"]
    knobs = tuple(config.get(key) for key in (
        "num_iterations", "max_seq_len", "load_optimizer", "matrix_lr",
        "embedding_lr", "unembedding_lr", "init_lr_frac", "warmup_ratio", "warmdown_ratio", "final_lr_frac",
    ))
    return str((phases, knobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = args.repo
    index = repo / "results/pretraining"
    bases = {row["base_id"]: row for row in csv.DictReader((index / "checkpoints.csv").open(encoding="utf-8"))}
    items = suite_items(repo / "data/val")
    groups = defaultdict(dict)
    for row in csv.DictReader((index / "runs.csv").open(encoding="utf-8")):
        tag = row["sft_recipe"]
        match = re.fullmatch(r"(final-tlr04|comboB|sl192)-s(1|2|42)-t(50|75|100|871)", tag)
        if not match or row["base_id"] not in bases:
            continue
        recipe, seed, tail = match.groups()
        if float(row["training_flops"]) > 3e18:
            continue
        key = (row["base_id"], recipe, int(tail))
        assert int(seed) not in groups[key], row["run_id"]
        groups[key][int(seed)] = row
    panels = []
    for (base_id, recipe, tail), by_seed in sorted(groups.items()):
        if set(by_seed) != set(SEEDS):
            continue
        base = bases[base_id]
        correctness, paths, contracts = [], [], set()
        for seed in SEEDS:
            row = by_seed[seed]
            paths.append(row["predictions_path"])
            archive = vector(repo / paths[-1], items)
            archive_pct = sum(
                sum(int(bit) for bit, (_, subset) in zip(archive, items) if subset == part) / count
                for part, count in EXPECTED.items()
            ) * 25
            assert abs(archive_pct - float(row["overall_pct"])) < 1e-7, row["run_id"]
            summary = repo / row["summary_path"]
            meta = json.loads(summary.with_name(summary.stem + "-meta.json").read_text(encoding="utf-8"))
            stages = meta["compute_ledger"]["stages"]
            assert stages[0]["uid"] == base["ledger_uid"] and stages[-1]["step"] == tail
            assert abs(sum(stage["flops"] for stage in stages) - float(row["training_flops"])) < 1e4
            contracts.add(contract(meta))
            correctness.append(archive)
        assert len(contracts) == 1, (base_id, recipe, tail)
        scale = round(float(base["pretrain_flops"]) / 1e17) / 10
        panels.append({"base_id": base_id, "recipe": recipe, "step": tail, "depth": int(base["depth"]),
                       "compute_e18": scale, "contract": contracts.pop(), "correctness": correctness, "paths": paths})
    args.output.write_text(json.dumps({"items": items, "panels": panels}, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {len(panels)} three-seed panels across {len({p['base_id'] for p in panels})} catalog bases")


if __name__ == "__main__":
    main()
