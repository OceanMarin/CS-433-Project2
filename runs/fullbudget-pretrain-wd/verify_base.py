"""Verify the FineWeb schedule control against the stored d12 base configurations."""

import hashlib
import json
from pathlib import Path
import sys

STEPS = 6977
TAG = "d12"
MIXTURE = "configs/mixtures/baseline.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(mode, root, full, control_base):
    old = read(control_base / "meta_006977.json")
    mixed = read(full / "d12/verified.json")["base_metadata"]
    inputs = read(full / "inputs.json")
    fineweb = read(root / "nanochat/data/fineweb/manifest.json")
    digest = fineweb["fingerprint"]
    assert digest == inputs["pretrain"]["fineweb"] == old["compute_ledger"]["stages"][0]["data"]["pretrain"]["fineweb"]
    for name, expected in inputs["tokenizer"].items():
        for directory in (control_base / "tokenizer", root / "nanochat/tokenizer"):
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected
    assert read(Path(MIXTURE))["sources"] == {"fineweb": 1.0}
    assert old["model_config"] == mixed["model_config"]
    expected_args = dict(mixed["user_config"], mixture=MIXTURE)
    differences_from_old = {key for key, value in expected_args.items() if old["user_config"][key] != value}
    assert differences_from_old == {"warmdown_ratio", "save_every"}
    assert (old["user_config"]["warmdown_ratio"], expected_args["warmdown_ratio"]) == (0.65, 0.25)
    preflops = mixed["compute_ledger"]["train_flops"]
    upper = read(full / "budget-preflight.json")["d12"]["total_flops_upper_bound"]
    assert old["compute_ledger"]["train_flops"] == preflops < upper <= 3e18
    if mode == "pre":
        write(root / "preflight.json", {"pretraining_flops": preflops, "training_upper_bound": upper,
                                      "tokenizer_sha256": inputs["tokenizer"], "fineweb_fingerprint": digest,
                                      "expected_pretraining_args": expected_args})
        return
    assert mode == "post"
    base = root / "nanochat/base_checkpoints" / TAG
    for step in [*range(1000, STEPS, 1000), STEPS]:
        suffix = f"{step:06d}"
        for name in [f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(4))]:
            assert (base / name).stat().st_size > 0
        meta = read(base / f"meta_{suffix}.json")
        stage, = meta["compute_ledger"]["stages"]
        assert meta["user_config"] == expected_args and meta["model_config"] == mixed["model_config"]
        assert stage["data"]["pretrain"] == {"fineweb": digest} and stage["mixture"] == {"fineweb": 1.0}
        assert stage["step"] == step and stage["tokens"] == 524_288 * step
    assert meta["compute_ledger"]["train_flops"] == stage["flops"] == preflops
    write(root / "base-verified.json", meta)


if __name__ == "__main__":
    mode, *paths = sys.argv[1:]
    main(mode, *map(Path, paths))
