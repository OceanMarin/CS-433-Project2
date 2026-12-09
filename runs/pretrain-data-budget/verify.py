"""Forecast W24 compute and verify the actual base and SFT checkpoint chain."""

import json
from pathlib import Path
import sys

from check_verify import POSITIONS, STEPS, W2_BASE, parent, plan, read

ARMS = ("control", "quality", "fresh")
W2_SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
VARIANTS = ("finemath_w24_fresh", "codeparrot_w24_fresh", "finemath_w24_quality")
MIXTURES = {
    "control": dict(zip(W2_SOURCES, (0.2, 0.4, 0.4))),
    "quality": dict(zip(("fineweb", VARIANTS[2], W2_SOURCES[2]), (0.2, 0.4, 0.4))),
    "fresh": dict(zip(("fineweb", *VARIANTS[:2]), (0.2, 0.4, 0.4))),
}


def variants(root):
    from nanochat.datapipe import fingerprints

    expected = fingerprints(VARIANTS, "pretrain")
    for name in VARIANTS:
        receipt = read(root / "selection" / f"{name}.json")
        manifest = read(root / "corpus/data" / name / "manifest.json")
        assert receipt["capacity"]["fingerprint"] == expected[name]
        assert receipt["membership_verified"] == {k: manifest["counts"][k] for k in ("train", "val")}
        assert receipt["parts"] == manifest["inputs"][0]["catalog_parts"]
        assert receipt["capacity"]["bpe_with_bos"] > 0 and manifest["data_flops"] == 0
    return expected


def verify_base(root, arm):
    expected = read(root / "preflight.json")
    mixture = MIXTURES[arm]
    data = expected["pretrain"]
    if arm != "control":
        data = {**data, **read(root / "variants.json")}
    directory = root / arm / "nanochat/base_checkpoints" / arm
    for step in (1000, 2000, 3000, 4000, STEPS):
        suffix = f"{step:06}"
        for name in (f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(4))):
            assert (directory / name).stat().st_size > 0, name
        meta = read(directory / f"meta_{suffix}.json")
        original = read(W2_BASE / f"meta_{suffix}.json")
        assert meta["model_config"] == original["model_config"] == expected["model_config"]
        configs = [{k: v for k, v in row["user_config"].items()
                    if k not in {"mixture", "model_tag", "resume_from_step"}}
                   for row in (meta, original)]
        assert configs[0] == configs[1]
        ledger = meta["compute_ledger"]
        stage, = ledger["stages"]
        assert stage["stage"] == "base_train" and stage["init_from"] is None
        assert stage["step"] == meta["step"] == step and stage["tokens"] == step * POSITIONS
        assert stage["mixture"] == mixture
        assert stage["data"]["pretrain"] == {name: data[name] for name in mixture}
        assert stage["flops"] == ledger["train_flops"] == original["compute_ledger"]["train_flops"]
        if arm == "control":
            assert meta["dataloader_state_dict"] == original["dataloader_state_dict"]
    return meta


if __name__ == "__main__":
    action, path, *args = sys.argv[1:]
    root = Path(path)
    if action == "parent-cap":
        print(read(root / "preflight.json")["parent_stop_cap"])
    elif action == "parent-step":
        print(parent(root, *args)[0])
    elif action == "mixture":
        print(",".join(f"{name}:{weight}" for name, weight in MIXTURES[args[0]].items()))
    else:
        print(json.dumps({"plan": plan, "base": verify_base, "variants": variants}[action](root, *args), indent=2))
