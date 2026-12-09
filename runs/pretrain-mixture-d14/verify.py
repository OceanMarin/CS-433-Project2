"""Verify the frozen W2 corpus, budget, and checkpoint lineage."""

import hashlib
import json
from pathlib import Path
import sys

from combo_reference import read


SCRATCH = Path("/scratch/bche")
W2 = SCRATCH / "cs433-fullbudget-pretrain-a5c7c4a"
FINAL = SCRATCH / "cs433-sft-final-d14-9796ab9"
W2_BASE = W2 / "d14/nanochat/base_checkpoints/d14"
STEPS = 4737
PARENT_CAP = 1416
POSITIONS = 524_288
SFT_POSITIONS = 98_304
BUDGET = 3_000_000_000_000_000_000
PARENT = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL = "gsm8k:16,mbpp:8,tinygsm:0.125"


def plan(root, *mixtures):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from tasks.registry import mixture_sources
    from trainer import adapted_source
    from nanochat.dataset import load_mixture

    adapted_source(Path("scripts/chat_sft.py"))
    expected = read(W2 / "inputs.json")
    assert fingerprints(expected["pretrain"], "pretrain") == expected["pretrain"]
    assert fingerprints(mixture_sources(PARENT), "sft") == expected["sft"]
    tail_data = fingerprints(mixture_sources(TAIL), "sft")
    checkpoints = FINAL / "nanochat/chatsft_checkpoints"
    for seed in (1, 2, 42):
        parent = read(checkpoints / f"double-s{seed}/meta_001416.json")["compute_ledger"]["stages"][-1]
        tail = read(checkpoints / f"t-s{seed}/meta_000100.json")["compute_ledger"]["stages"][-1]
        assert expected["sft"] == parent["data"]["sft"] and parent["mixture"] == PARENT
        assert tail_data == tail["data"]["sft"] and tail["mixture"] == TAIL
    for name, digest in expected["tokenizer"].items():
        assert hashlib.sha256((W2 / "corpus/tokenizer" / name).read_bytes()).hexdigest() == digest
    for name, digest in expected["validation"].items():
        assert hashlib.sha256((Path("data/val") / name).read_bytes()).hexdigest() == digest
    reference = read(W2_BASE / "meta_004737.json")
    config = reference["model_config"]
    control, *candidates = [dict(load_mixture(mixture)) for mixture in mixtures]
    assert control == reference["compute_ledger"]["stages"][0]["mixture"]
    assert all(set(mix) == set(expected["pretrain"]) for mix in [control, *candidates])
    assert all(sum(mix.values()) == 1.0 and all(value > 0 for value in mix.values())
               for mix in [control, *candidates])
    assert len({tuple(mix.items()) for mix in [control, *candidates]}) == len(mixtures)
    bpb = read(root / "shared/w2-bpb.json")
    assert {name: entry["fingerprint"] for name, entry in bpb["sources"].items()} == expected["pretrain"]
    with torch.device("meta"):
        model = GPT(GPTConfig(**config))
    per_position = int(model.estimate_flops())
    pretrain_flops = per_position * STEPS * POSITIONS
    assert pretrain_flops == read(W2 / "budget-preflight.json")["d14"]["pretrain_flops"]
    sft_update = per_position * SFT_POSITIONS
    cap = min(2220, (BUDGET - pretrain_flops) // sft_update - 100)
    assert cap == PARENT_CAP
    assert reference["compute_ledger"]["train_flops"] == float(pretrain_flops)
    return {**expected, "tail_data": tail_data, "model_config": config, "flops_per_position": per_position,
            "pretrain_flops": pretrain_flops, "sft_flops_per_update": sft_update, "parent_stop_cap": cap,
            "training_flops_at_cap": pretrain_flops + (cap + 100) * sft_update,
            "arm_mixtures": [control, *candidates]}


def base(root, arm, mixture):
    from nanochat.dataset import load_mixture

    expected = read(root / "preflight.json")
    mixture = dict(load_mixture(mixture))
    directory = root / arm / "nanochat/base_checkpoints" / arm
    for step in (*range(1000, STEPS, 1000), STEPS):
        suffix = f"{step:06}"
        for name in (f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(4))):
            assert (directory / name).stat().st_size > 0, name
        meta = read(directory / f"meta_{suffix}.json")
        w2 = read(W2_BASE / f"meta_{suffix}.json")
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["init_from"] in (None, "")
        assert meta["step"] == stage["step"] == step
        assert meta["model_config"] == expected["model_config"] == w2["model_config"]
        config = {k: v for k, v in meta["user_config"].items() if k not in {"mixture", "model_tag"}}
        original = {k: v for k, v in w2["user_config"].items() if k not in {"mixture", "model_tag"}}
        assert config == original
        if arm == "control":
            assert meta["dataloader_state_dict"] == w2["dataloader_state_dict"]
        assert stage["tokens"] == step * POSITIONS
        assert stage["flops"] == float(stage["tokens"] * expected["flops_per_position"])
        assert stage["data"]["pretrain"] == {k: expected["pretrain"][k] for k in mixture}
        assert stage["mixture"] == mixture
    return meta


def verify_sft(meta, previous, expected, mixture, data, source, horizon, cap, initial_lr):
    args = meta["user_config"]
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    step = meta["step"]
    assert ledger["stages"][:-1] == previous["stages"]
    assert meta["model_config"] == expected["model_config"]
    assert stage["stage"] == "sft" and stage["step"] == step and stage["tokens"] == step * SFT_POSITIONS
    assert stage["flops"] == float(step * expected["sft_flops_per_update"])
    assert stage["parent"] == source and stage["mixture"] == mixture and stage["data"]["sft"] == data
    assert ledger["train_flops"] == previous["train_flops"] + stage["flops"] <= BUDGET
    assert (meta["max_seq_len"], meta["batch_size"], meta["device_batch_size"]) == (192, 512, 32)
    assert (args["num_iterations"], args["stop_after"], args["load_optimizer"]) == (horizon, cap, 0)
    assert (args["init_lr_frac"], args["warmdown_ratio"], args["final_lr_frac"]) == (initial_lr, 0.5, 0.0)
    return ledger


def parent(root, arm, seed):
    expected = read(root / "preflight.json")
    out = root / arm
    base_ledger = read(out / "base.json")["compute_ledger"]
    directory = out / "nanochat/chatsft_checkpoints" / f"double-s{seed}"
    metadata, = directory.glob("meta_*.json")
    meta = read(metadata)
    step = meta["step"]
    assert (directory / f"model_{step:06}.pt").stat().st_size > 0
    assert step == PARENT_CAP
    ledger = verify_sft(meta, base_ledger, expected, PARENT, expected["sft"],
                        f"base:{arm}:{STEPS}", 2220, expected["parent_stop_cap"], 0.8)
    assert ledger["train_flops"] + 100 * expected["sft_flops_per_update"] <= BUDGET
    return step, ledger


if __name__ == "__main__":
    action, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "parent-step":
        print(parent(root, *args)[0])
    elif action == "parent-cap":
        print(read(root / "preflight.json")["parent_stop_cap"])
    else:
        print(json.dumps({"base": base, "plan": plan}[action](root, *args), indent=2))
