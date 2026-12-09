"""Verify the selected corpora, checkpoint lineage, and per-checkpoint budget."""

import hashlib
import json
import math
from pathlib import Path
import sys

from membership import ARMS

SCRATCH = Path("/scratch/bche")
W2 = SCRATCH / "cs433-fullbudget-pretrain-a5c7c4a"
COMBO = SCRATCH / "cs433-sft-combo-9796ab9"
STEPS = 6977
PARENT_STEPS = 1742
PARENT_MIXTURE = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIXTURE = "gsm8k:16,mbpp:8,tinygsm:0.125"
SEEDS = (1, 2, 42)
BUDGET = 3_000_000_000_000_000_000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(root):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from tasks.registry import mixture_sources

    old = read(W2 / "inputs.json")
    reference = read(COMBO / "preflight.json")
    capacity = read(root / "capacity.json")
    selection = read(root / "selection/selection.json")
    original = read(root / "runner/upstream/w10-selection.json")
    assert selection["w10_rule"]["membership_sha256"] == original["arms"]["rule"]["membership_sha256"]
    assert selection["unique_eligible"] == original["unique_eligible"]
    assert selection["unique_kept_per_arm"] == original["unique_kept_per_arm"]
    selected = {f"fineweb_selection_{arm}": capacity[arm]["fingerprint"] for arm in ARMS}
    source_fingerprints = {**old["pretrain"], **selected}
    assert fingerprints(source_fingerprints, "pretrain") == source_fingerprints
    assert fingerprints(mixture_sources(PARENT_MIXTURE), "sft") == old["sft"]
    assert all(parent["ledger"]["stages"][-1]["data"]["sft"] == old["sft"] for parent in reference["parents"].values())
    tail_data = fingerprints(mixture_sources(TAIL_MIXTURE), "sft")
    assert tail_data == reference["tail_data"]["B"]
    for name, digest in old["tokenizer"].items():
        assert hashlib.sha256((root / "corpus/tokenizer" / name).read_bytes()).hexdigest() == digest
    for name, digest in old["validation"].items():
        assert hashlib.sha256((Path("data/val") / name).read_bytes()).hexdigest() == digest
    for arm in ARMS:
        assert capacity[arm]["protected_matches"] == 0
        assert capacity[arm]["data_flops"] == selection["arms"][arm]["data_flops"] == 0
        assert selection["arms"][arm]["unique_docs"] == selection["unique_kept_per_arm"]
        spec = read(root / f"corpus/data/fineweb_selection_{arm}/manifest.json")
        assert spec["decontamination"]["removed"] == capacity[arm]["counts"]["contaminated"]
        assert spec["counts"]["raw"] == sum(shard["raw"] for shard in selection["inputs"])
        assert [i["url"] for i in spec["inputs"]] == [i["url"] for i in selection["inputs"]]

    w2 = read(W2 / "d12/nanochat/base_checkpoints/d12/meta_001000.json")
    config = w2["model_config"]
    with torch.device("meta"):
        model = GPT(GPTConfig(**config))
    per_position = int(model.estimate_flops())
    pretrain = per_position * STEPS * 524_288
    sft_update = per_position * 98_304
    # Preserve the reference learning-rate horizon and enforce its actual update count.
    max_total = pretrain + (PARENT_STEPS + 100) * sft_update
    assert pretrain == read(W2 / "budget-preflight.json")["d12"]["pretrain_flops"]
    assert max_total <= BUDGET
    return {**old, "pretrain": source_fingerprints, "tail_data": tail_data, "model_config": config,
            "w2_pretrain_config": w2["user_config"], "per_position": per_position,
            "pretrain_flops": pretrain, "sft_per_update": sft_update, "max_train_flops": max_total}


def checkpoint(root, arm, tag, step, folder):
    path = root / arm / "nanochat" / folder / tag
    assert (path / f"model_{step:06}.pt").stat().st_size > 0
    return read(path / f"meta_{step:06}.json")


def base(root, arm):
    expected = read(root / "preflight.json")
    mix = {f"fineweb_selection_{arm}": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
    directory = root / arm / "nanochat/base_checkpoints" / arm
    for step in (*range(1000, STEPS, 1000), STEPS):
        meta = checkpoint(root, arm, arm, step, "base_checkpoints")
        for rank in range(4):
            assert (directory / f"optim_{step:06}_rank{rank}.pt").stat().st_size > 0
        assert meta["model_config"] == expected["model_config"]
        args = meta["user_config"]
        assert all(args[k] == v for k, v in expected["w2_pretrain_config"].items() if k not in {"mixture", "model_tag"})
        ledger = meta["compute_ledger"]
        stage, = ledger["stages"]
        assert stage["stage"] == "base_train" and stage["init_from"] is None
        assert meta["step"] == stage["step"] == step
        assert stage["mixture"] == mix and stage["data"]["pretrain"] == {k: expected["pretrain"][k] for k in mix}
        assert stage["tokens"] == step * 524_288
        assert ledger["train_flops"] == stage["flops"] == float(stage["tokens"] * expected["per_position"])
    return meta


def verify_sft(expected, meta, prior, parent_spec, mixture, data, step):
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    assert meta["model_config"] == expected["model_config"] and meta["step"] == step
    assert ledger["stages"][:-1] == prior["stages"] and stage["stage"] == "sft"
    assert (stage["step"], stage["tokens"], stage["parent"]) == (step, step * 98_304, parent_spec)
    assert stage["mixture"] == mixture and stage["data"]["sft"] == data
    assert stage["flops"] == float(step * expected["sft_per_update"])
    assert math.isclose(ledger["train_flops"], prior["train_flops"] + stage["flops"], rel_tol=1e-14)
    assert ledger["train_flops"] <= BUDGET
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (192, 32, 512)
    args = meta["user_config"]
    assert (args["load_optimizer"], args["init_lr_frac"], args["warmdown_ratio"], args["final_lr_frac"]) == (0, 0.8, 0.5, 0.0)
    return ledger


def parent(root, arm, seed):
    expected = read(root / "preflight.json")
    base_meta = read(root / arm / "base.json")
    meta = checkpoint(root, arm, f"double-s{seed}", PARENT_STEPS, "chatsft_checkpoints")
    assert (meta["user_config"]["num_iterations"], meta["user_config"]["stop_after"]) == (2220, PARENT_STEPS)
    return verify_sft(expected, meta, base_meta["compute_ledger"], f"base:{arm}:{STEPS}",
                      PARENT_MIXTURE, expected["sft"], PARENT_STEPS)


def tail(root, arm, seed, step):
    step = int(step)
    expected = read(root / "preflight.json")
    prior = parent(root, arm, seed)
    meta = checkpoint(root, arm, f"B-s{seed}", step, "chatsft_checkpoints")
    args = meta["user_config"]
    assert (args["num_iterations"], args["stop_after"], args["save_every"]) == (150, 100, 25)
    assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    assert meta["consumed_assistant_targets"]["tinygsm"] > 0
    return verify_sft(expected, meta, prior, f"sft:double-s{seed}:{PARENT_STEPS}",
                      TAIL_MIXTURE, expected["tail_data"], step)


if __name__ == "__main__":
    action, directory, *options = sys.argv[1:]
    result = {"plan": plan, "base": base, "parent": parent, "tail": tail}[action](Path(directory), *options)
    print(json.dumps(result, indent=2))
