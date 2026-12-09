"""Average three states of one tail and retain the final state's training ledger."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

STEPS = (50, 75, 100)
BUDGET = 3e18


def checkpoint(directory, prefix, step, suffix):
    return directory / f"{prefix}_{step:06d}.{suffix}"


def check(directory):
    metadata = [json.loads(checkpoint(directory, "meta", step, "json").read_text())
                for step in STEPS]
    final = metadata[-1]
    final_ledger = final["compute_ledger"]
    for step, data in zip(STEPS, metadata, strict=True):
        ledger = data["compute_ledger"]
        tail = ledger["stages"][-1]
        final_tail = final_ledger["stages"][-1]
        if (data["step"] != step or tail["step"] != step
                or tail["stage"] != "sft" or len(ledger["stages"]) != 3
                or data["model_config"] != final["model_config"]
                or data["user_config"] != final["user_config"]
                or ledger["stages"][:-1] != final_ledger["stages"][:-1]
                or any(tail[key] != final_tail[key] for key in ("parent", "model_tag", "data", "mixture"))
                or not 0 < ledger["train_flops"] <= BUDGET):
            raise ValueError(f"Checkpoint {directory}:{step} has inconsistent lineage")
        if checkpoint(directory, "model", step, "pt").stat().st_size == 0:
            raise ValueError(f"Empty weights: {directory}:{step}")
    return copy.deepcopy(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    metadata = check(args.source)
    if args.check:
        return
    if args.output is None:
        parser.error("output is required when averaging")

    import torch

    paths = [checkpoint(args.source, "model", step, "pt") for step in STEPS]
    digests = {}
    for path in paths:
        with path.open("rb") as stream:
            digests[str(path.resolve())] = sha256_stream(stream)
    states = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in paths]
    if any(state.keys() != states[0].keys() for state in states[1:]):
        raise ValueError("Checkpoint keys differ")
    result = {}
    for key, first in states[0].items():
        later = [state[key] for state in states[1:]]
        if any(t.shape != first.shape or t.dtype != first.dtype for t in later):
            raise ValueError(f"Mismatched tensor: {key}")
        if not first.is_floating_point():
            if any(not torch.equal(first, t) for t in later):
                raise ValueError(f"Mismatched non-floating tensor: {key}")
            result[key] = first.clone()
            continue
        total = first.to(dtype=torch.float32, copy=True)
        for tensor in later:
            total.add_(tensor)
        result[key] = total.div_(len(states)).to(dtype=first.dtype)

    metadata.pop("val_bpb", None)
    metadata["weight_average"] = {"steps": STEPS, "coefficients": [1 / 3] * 3,
                                  "source_sha256": digests}
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(result, checkpoint(args.output, "model", STEPS[-1], "pt"))
    checkpoint(args.output, "meta", STEPS[-1], "json").write_text(json.dumps(metadata, indent=2) + "\n")


def sha256_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
