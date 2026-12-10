"""Freeze mixtures from audited capacity, then verify trained checkpoint ledgers."""

import json
import math
from pathlib import Path
import sys

from check_verify import POSITIONS, STEPS, W2_BASE, read
from nanochat.datapipe import fingerprints
from nanochat.dataset import load_mixture


def plan(root):
    reference = read(root / "preflight.json")
    selection = read(root / "selection/selection.json")
    assert selection["rule"] == "arithmetic-context-v3"
    audit = read(root / "selection/audit.json")
    names = ("fineweb_arith", "finemath_arith", "finemath_arith_half")
    selected = fingerprints(names, "pretrain")
    assert all(audit["sources"][name]["fingerprint"] == selected[name] for name in names)
    assert all(not (counts.get("overlap_documents") or counts.get("forbidden_marker_documents")
                    or counts.get("generator_marker_documents") or counts.get("nonmember_documents"))
               for source in audit["sources"].values() for counts in source["splits"].values())
    assert fingerprints(reference["pretrain"], "pretrain") == reference["pretrain"]
    web_tokens, math_tokens = [audit["sources"][name]["splits"]["train"]["bpe_tokens_with_bos"] for name in names[:2]]
    web_share = 0.2 * web_tokens / (web_tokens + math_tokens)
    return {
        "selected": selected,
        "mixtures": {
            "a": {"fineweb_arith": web_share, "finemath_arith": 0.2 - web_share,
                  "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4},
            "b": {"fineweb": 0.1, "finemath_arith_half": 0.5, "codeparrot_fullbudget": 0.4},
        },
    }


def verify(root, arm):
    mixture = dict(load_mixture(mixture_spec(root, arm)))
    ref = read(root / "preflight.json")
    inputs = read(root / "arms.json")
    directory = root / arm / "nanochat/base_checkpoints" / arm
    seed = 123 if arm.endswith("-s123") else 42
    for step in (*range(1000, STEPS, 1000), STEPS):
        suffix = f"{step:06}"
        for name in (f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(4))):
            assert (directory / name).stat().st_size > 0
        meta = read(directory / f"meta_{suffix}.json")
        baseline = read(W2_BASE / f"meta_{suffix}.json")
        excluded = {"mixture", "model_tag", "init_seed"}
        assert {k: v for k, v in meta["user_config"].items() if k not in excluded} == {
            k: v for k, v in baseline["user_config"].items() if k not in excluded}
        assert meta["user_config"].get("init_seed", 42) == seed
        assert meta["model_config"] == baseline["model_config"] == ref["model_config"]
        ledger = meta["compute_ledger"]
        stage, = ledger["stages"]
        assert stage["stage"] == "base_train" and stage["init_from"] is None
        assert stage["step"] == meta["step"] == step and stage["tokens"] == step * POSITIONS
        assert stage["flops"] == ledger["train_flops"] == baseline["compute_ledger"]["train_flops"]
        assert stage["mixture"].keys() == mixture.keys()
        assert all(math.isclose(stage["mixture"][name], mixture[name], rel_tol=1e-12) for name in mixture)
        expected_data = ref["pretrain"] | inputs["selected"]
        assert stage["data"]["pretrain"] == {name: expected_data[name] for name in mixture}
    if seed == 123:
        directory = root / arm / "initialization"
        initial = set()
        for rank in range(4):
            audit = read(directory / f"first-update-rank{rank}.json")
            assert audit["init_seed"] == seed and audit["rank"] == rank
            assert audit["first_forward_parameters"] == audit["initial_parameters"]
            assert len({audit["initial_parameters"], audit["seed42_parameters"], audit["first_update_parameters"]}) == 3
            assert audit["restored_post_init_rng"] == audit["reference_post_init_rng"]
            initial.add(audit["initial_parameters"])
        assert len(initial) == 1
    return meta


def mixture_spec(root, arm):
    return json.dumps(read(root / "arms.json")["mixtures"][arm.removesuffix("-s123")])


if __name__ == "__main__":
    action, root, *args = sys.argv[1:]
    result = {"plan": plan, "verify": verify, "mixture": mixture_spec}[action](Path(root), *args)
    print(result if isinstance(result, str) else json.dumps(result, indent=2))
