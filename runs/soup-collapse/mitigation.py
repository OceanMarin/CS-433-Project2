"""Construct the two fixed nonuniform diagnostics for the W51b r05 case."""

import json
from pathlib import Path
import sys

import torch

from analyze import ARCHIVE, ROOTS, read


def sha(path):
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(root):
    tag = "w51-s123-split2-r05"
    frozen = ARCHIVE / "weight-averaging" / tag
    meta = read(frozen / "meta_000000.json")
    info = meta["weight_average"]
    assert info["train_flops_exact"] == 2_999_941_072_080_076_800
    paths = [Path(i["path"]) for i in info["ingredients"]]
    assert all(path.is_relative_to(ROOTS["W51b"]) for path in paths)
    assert [sha(p) for p in paths] == [i["sha256"] for i in info["ingredients"]]
    left, right = [torch.load(p, weights_only=True, map_location="cpu", mmap=True) for p in paths]
    assert left.keys() == right.keys()
    for label, numerator in (("r05-left75", 3), ("r05-right75", 1)):
        result = {}
        for name, a in left.items():
            b = right[name]
            assert a.shape == b.shape and a.dtype == b.dtype
            if a.is_floating_point():
                result[name] = (a.double().mul_(numerator).add_(b, alpha=4 - numerator).div_(4)).to(a.dtype)
            else:
                assert torch.equal(a, b)
                result[name] = a.clone()
        out = root / "mitigation" / label
        out.mkdir(parents=True, exist_ok=False)
        weight = out / "model_000000.pt"
        torch.save(result, weight)
        diag = dict(info, sha256=sha(weight),
                    selection="post-hoc diagnostic on the observed r05 collapse",
                    ingredients=[dict(ingredient, weight_numerator=n, weight_denominator=4)
                                 for ingredient, n in zip(info["ingredients"], (numerator, 4 - numerator), strict=True)])
        (out / "meta_000000.json").write_text(json.dumps(dict(meta, weight_average=diag), indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
