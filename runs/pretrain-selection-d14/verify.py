"""Extend the d14 check's protocol to the fixed W10 rule-selected corpus."""

import json
from pathlib import Path
import sys

from check_verify import FINAL, STEPS, POSITIONS, parent, read, verify_sft, plan as check_plan


SCRATCH = Path("/scratch/bche")
CHECK = SCRATCH / "cs433-pretrain-d14-check-e7eaaba"
W10 = SCRATCH / "cs433-pretrain-selection-b151a71"
SELECTED = "fineweb_selection_rule"
SELECTION_FINGERPRINT = "8a8bf3e246f7e8d4997b7937df36b57c2e32dbcf76eefe683d873e4579ea1193"
MIXTURE = {SELECTED: 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
ARMS = {"rule-s42": "42", "rule-s123": "123"}


def plan(root):
    from nanochat.datapipe import fingerprints

    protocol = check_plan(root)
    selected = fingerprints([SELECTED], "pretrain")
    assert selected == {SELECTED: SELECTION_FINGERPRINT}
    w10 = read(W10 / "capacity.json")["rule"]
    assert w10["fingerprint"] == SELECTION_FINGERPRINT and w10["data_flops"] == 0
    assert w10["protected_matches"] == 0
    return {**protocol, "selected": selected}


def base(root, arm):
    expected = read(root / "preflight.json")
    directory = root / arm / "nanochat/base_checkpoints" / arm
    seed = ARMS[arm]
    if seed == "42":
        from check_verify import W2_BASE
        original = W2_BASE
    else:
        original = CHECK / "mixed-s123/nanochat/base_checkpoints/mixed-s123"
    for step in (*range(1000, STEPS, 1000), STEPS):
        suffix = f"{step:06}"
        for name in (f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(4))):
            assert (directory / name).stat().st_size > 0
        meta = read(directory / f"meta_{suffix}.json")
        reference = read(original / f"meta_{suffix}.json")
        assert meta["model_config"] == reference["model_config"] == expected["model_config"]
        assert {k: v for k, v in meta["user_config"].items() if k not in {"mixture", "model_tag"}} == {
            k: v for k, v in reference["user_config"].items() if k not in {"mixture", "model_tag"}}
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["init_from"] is None
        assert stage["step"] == meta["step"] == step and stage["tokens"] == step * POSITIONS
        assert stage["mixture"] == MIXTURE
        data = {**expected["pretrain"], **expected["selected"]}
        assert stage["data"]["pretrain"] == {name: data[name] for name in MIXTURE}
        assert stage["flops"] == meta["compute_ledger"]["train_flops"] == float(stage["tokens"] * expected["flops_per_position"])
    if seed == "123":
        for rank in range(4):
            name = f"first-update-rank{rank}.json"
            audit = read(root / arm / "initialization" / name)
            reference = read(CHECK / "mixed-s123/initialization" / name)
            for field in ("seed42_parameters", "initial_parameters", "reference_post_init_rng", "restored_post_init_rng"):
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
    else:
        print(json.dumps({"plan": plan, "base": base}[action](root, *args), indent=2))
