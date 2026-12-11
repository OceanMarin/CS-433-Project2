"""Check the fresh four-rank W2 replay against the archived step-4737 weights."""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys


W2 = Path("/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a")
EXPECTED = "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e"
FLOPS = 2_830_116_177_932_451_840


def digest(path):
    sha = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_text())


def main(root):
    archived = W2 / "d14/nanochat/base_checkpoints/d14"
    rebuilt = root / "nanochat/base_checkpoints/w2"
    model = "model_004737.pt"
    meta = "meta_004737.json"
    if not (rebuilt / model).exists():
        print("W2 replay checkpoint pending.")
        return
    old, new = [read(directory / meta) for directory in (archived, rebuilt)]
    assert old["model_config"] == new["model_config"] and new["step"] == 4737
    for candidate in (old, new):
        (stage,) = candidate["compute_ledger"]["stages"]
        assert stage["step"] == 4737 and stage["stage"] == "base_train"
        assert stage["tokens"] == 4737 * 524_288 and int(stage["flops"]) == FLOPS
    assert old["compute_ledger"]["stages"][0]["data"] == new["compute_ledger"]["stages"][0]["data"]
    assert digest(archived / model) == EXPECTED
    actual = digest(rebuilt / model)
    print(f"Archived step-4737 SHA-256: {EXPECTED}")
    print(f"Rebuilt step-4737 SHA-256:  {actual}")
    print(f"Byte identical: {actual == EXPECTED}")
    print(f"Training FLOPs: {FLOPS:,}")
    print(f"Final loader cursor identical: {old['dataloader_state_dict'] == new['dataloader_state_dict']}")
    print(f"Final validation BPB: archived {old['val_bpb']:.8f}, rebuilt {new['val_bpb']:.8f}")
    pattern = re.compile(r"step (\d+)/04737 .*?loss: ([0-9.]+)")
    traces = [dict(pattern.findall(path.read_text(encoding="utf-8", errors="replace")))
              for path in (W2 / "d14/base.log", root / "base.log")]
    first = next(((step, traces[0][step], traces[1][step]) for step in traces[0]
                  if step in traces[1] and traces[0][step] != traces[1][step]), None)
    print(f"First differing logged loss: {first}")
    if actual != EXPECTED:
        import torch

        from math import sqrt

        old_weights, new_weights = [torch.load(directory / model, map_location="cpu", weights_only=True, mmap=True)
                                    for directory in (archived, rebuilt)]
        assert old_weights.keys() == new_weights.keys()
        max_abs = delta_norm2 = old_norm2 = 0.0
        for key in old_weights:
            for a, b in zip(old_weights[key].flatten().split(1_048_576),
                            new_weights[key].flatten().split(1_048_576), strict=True):
                a, b = a.double(), b.double()
                delta = a - b
                max_abs = max(max_abs, delta.abs().max().item())
                delta_norm2 += delta.dot(delta).item()
                old_norm2 += a.dot(a).item()
        print(f"Weight max abs {max_abs:.9g}; relative L2 {sqrt(delta_norm2 / old_norm2):.9g}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
