"""Verify matched pretraining and delegate historical SFT checks to W10b."""

import json
from pathlib import Path
import sys

from check_verify import W2_BASE, STEPS, POSITIONS, parent, read, plan as check_plan


SELECTED = "codeparrot_w18_selected"
UNFILTERED = "codeparrot_w18_unfiltered"
PROXY_SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
MIXTURES = {
    "A": dict(zip((*PROXY_SOURCES[:2], SELECTED), (0.2, 0.4, 0.4))),
    "B": dict(zip((*PROXY_SOURCES[:2], SELECTED, UNFILTERED), (0.2, 0.4, 0.2, 0.2))),
}
CHECK = Path("/scratch/bche/cs433-pretrain-d14-check-e7eaaba")


def plan(root):
    from nanochat.datapipe import fingerprints

    protocol = check_plan(root)
    variants = fingerprints([SELECTED, UNFILTERED], "pretrain")
    capacity = read(root / "selection/capacity.json")
    selection = read(root / "selection/selection.json")
    assert selection["data_flops"] == 0
    assert len(selection["shard_sha256"]) == 8
    manifest = read(root / "corpus/data/codeparrot_fullbudget/manifest.json")
    assert selection["counts"]["raw_rows"] == manifest["counts"]["raw"]
    for short_name, source in (("selected", SELECTED), ("unfiltered", UNFILTERED)):
        entry = capacity[short_name]
        assert entry["fingerprint"] == variants[source]
        assert entry["data_flops"] == 0 and entry["excluded_matches"] == 0
        assert entry["splits"]["train"]["documents"] > 0
        stream, = entry["inputs"]
        assert [part["url"] for part in stream["catalog_parts"]] == [part["url"] for part in manifest["inputs"]]
    return {**protocol, "code_variants": variants}


def base(root, arm):
    expected = read(root / "preflight.json")
    mix, seed = arm.split("-s")
    mixture = MIXTURES[mix]
    directory = root / arm / "nanochat/base_checkpoints" / arm
    original = W2_BASE if seed == "42" else CHECK / "mixed-s123/nanochat/base_checkpoints/mixed-s123"
    for step in (*range(1000, STEPS, 1000), STEPS):
        suffix = f"{step:06}"
        for name in (f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(4))):
            assert (directory / name).stat().st_size > 0, name
        meta = read(directory / f"meta_{suffix}.json")
        reference = read(original / f"meta_{suffix}.json")
        for key in ("model_config", "user_config"):
            observed = {k: v for k, v in meta[key].items() if k not in {"mixture", "model_tag"}}
            expected_config = {k: v for k, v in reference[key].items() if k not in {"mixture", "model_tag"}}
            assert observed == expected_config, (key, observed, expected_config)
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["init_from"] is None
        assert stage["step"] == meta["step"] == step and stage["tokens"] == step * POSITIONS
        assert stage["mixture"] == mixture
        fingerprints = {**expected["pretrain"], **expected["code_variants"]}
        assert stage["data"]["pretrain"] == {name: fingerprints[name] for name in mixture}
        assert stage["flops"] == meta["compute_ledger"]["train_flops"] == float(
            stage["tokens"] * expected["flops_per_position"])
    if seed == "123":
        for rank in range(4):
            suffix = f"initialization/first-update-rank{rank}.json"
            audit = read(root / arm / suffix)
            reference = read(CHECK / "mixed-s123" / suffix)
            for field in ("seed42_parameters", "initial_parameters", "reference_post_init_rng",
                          "restored_post_init_rng"):
                assert audit[field] == reference[field]
            assert audit["first_forward_parameters"] == audit["initial_parameters"]
            assert audit["first_update_parameters"] != audit["initial_parameters"]
    return meta


if __name__ == "__main__":
    action, path, *args = sys.argv[1:]
    root = Path(path)
    if action == "parent-cap":
        print(read(root / "preflight.json")["parent_stop_cap"])
    elif action == "parent-step":
        print(parent(root, *args)[0])
    elif action == "mixture":
        print(",".join(f"{name}:{weight}" for name, weight in MIXTURES[args[0].split("-s")[0]].items()))
    else:
        print(json.dumps({"plan": plan, "base": base}[action](root, *args), indent=2))
