"""Export one policy from the two independently trained split2 branches."""

import argparse
from pathlib import Path

import torch

from soup import CAP, average, metadata, read, sha, stages, union_stage_records, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs=2, type=Path)
    parser.add_argument("--out", type=Path, required=True, help="output checkpoint directory")
    parser.add_argument("--expected-flops", type=int, default=2_999_941_072_080_076_800)
    args = parser.parse_args()

    metas = [read(metadata(path)) for path in args.inputs]
    left, right = [stages(meta) for meta in metas]
    if any([stage["stage"] for stage in branch] != ["base_train", "sft", "sft"]
           for branch in (left, right)):
        raise ValueError("Each branch must contain one base, one SFT parent, and one SFT tail")
    if left[0] != right[0] or left[1]["data"] != right[1]["data"] or left[2]["data"] != right[2]["data"]:
        raise ValueError("The branches must share their base and data fingerprints")
    if metas[0]["model_config"] != metas[1]["model_config"]:
        raise ValueError("The branches must have the same model configuration")
    records = union_stage_records(metas, snapshots=False)
    total = sum(int(stage["flops"]) for stage in records)
    if len(records) != 5 or total != args.expected_flops or total > CAP:
        raise ValueError(f"Expected one shared base and four distinct SFT stages at {args.expected_flops:,} FLOPs, got {total:,}")

    args.out.mkdir(parents=True, exist_ok=False)
    weights = args.out / "model_000000.pt"
    temporary = weights.with_suffix(".pt.tmp")
    torch.save(average(args.inputs), temporary)
    temporary.replace(weights)
    write(metadata(weights), {
        "step": 0,
        "model_config": metas[0]["model_config"],
        "compute_ledger": {"stages": records, "train_flops": total},
        "weight_average": {
            "recipe": "split2",
            "sha256": sha(weights),
            "train_flops_exact": total,
            "ingredients": [
                {"path": str(path), "sha256": sha(path), "weight_numerator": 1, "weight_denominator": 2}
                for path in args.inputs
            ],
        },
    })
    print(f"{weights}: {total:,} training FLOPs across {len(records)} unique stages")


if __name__ == "__main__":
    main()
