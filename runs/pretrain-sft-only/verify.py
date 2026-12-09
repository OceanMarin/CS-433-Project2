"""Verify the shared d14 corpus, initialization audit, and checkpoint lineage."""

import hashlib
import json
import os
from pathlib import Path
import sys

from combo_reference import read
from initialize import digest_tensors, instrument
from schedule_train import ARMS, BATCH, CONTEXT, INITIAL, LANES, MICROBATCHES, STEPS, SWITCH, Annealing, phases, recipe, scheduled_loader


SCRATCH = Path("/scratch/bche")
W2 = SCRATCH / "cs433-fullbudget-pretrain-a5c7c4a"
FINAL = SCRATCH / "cs433-sft-final-d14-9796ab9"
W2_BASE = W2 / "d14/nanochat/base_checkpoints/d14"
PARENT_CAP = 1416
POSITIONS = 524_288
SFT_POSITIONS = 98_304
BUDGET = 3_000_000_000_000_000_000
PARENT = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL = "gsm8k:16,mbpp:8,tinygsm:0.125"


def plan(_root):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from tasks.registry import mixture_sources
    from trainer import adapted_source
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as native
    from nanochat.dataset import load_mixture
    from nanochat.tokenizer import get_tokenizer

    adapted_source(Path("scripts/chat_sft.py"))
    trainer = Path("scripts/base_train.py")
    compile(instrument(trainer.read_text(encoding="utf-8")), str(trainer), "exec")
    weights = load_mixture(str(W2 / "runner/configs/mixtures/fullbudget-pretrain.json"))
    assert weights == list(INITIAL.items())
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
    with torch.device("meta"):
        model = GPT(GPTConfig(**config))
    per_position = int(model.estimate_flops())
    pretrain_flops = per_position * STEPS * POSITIONS
    assert pretrain_flops == read(W2 / "budget-preflight.json")["d14"]["pretrain_flops"]
    sft_update = per_position * SFT_POSITIONS
    cap = min(2220, (BUDGET - pretrain_flops) // sft_update - 100)
    assert cap == PARENT_CAP
    assert reference["compute_ledger"]["train_flops"] == float(pretrain_flops)
    assert SWITCH == 3553
    tokenizer = get_tokenizer()
    checked = {name: [] for name in ARMS}
    adapted = scheduled_loader(native)
    for rank in range(LANES):
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(LANES))
        try:
            for name, (initial, final) in ARMS.items():
                assert set(initial) == set(final) == set(expected["pretrain"])
                loader_weights = load_mixture(initial)
                assert dict(loader_weights) == initial
                original = native(tokenizer, BATCH, CONTEXT, "train", loader_weights, device="cpu")
                events = []
                schedule = Annealing(MICROBATCHES, 2 * MICROBATCHES, initial, final,
                                    lambda label, tokens, _, buffer: events.append(
                                        (label, dict(tokens), len(buffer))))
                lane = adapted(tokenizer, BATCH, CONTEXT, "train", loader_weights, device="cpu", schedule=schedule)
                for microbatch in range(MICROBATCHES):
                    x, y, cursor = next(lane)
                    original_x, original_y, original_cursor = next(original)
                    assert torch.equal(x, original_x) and torch.equal(y, original_y) and cursor == original_cursor
                    if microbatch == 0:
                        checked[name].append(digest_tensors((("inputs", x), ("targets", y))))
                for _ in range(MICROBATCHES):
                    x, y, cursor = next(lane)
                    if initial == final:
                        original_x, original_y, original_cursor = next(original)
                        assert torch.equal(x, original_x) and torch.equal(y, original_y) and cursor == original_cursor
                assert [event[0] for event in events] == ["boundary", "final"]
                assert events[0][2] > 0
                assert schedule.offsets == (events[0][1] if initial != final else None)
        finally:
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                del os.environ[key]
    return {**expected, "tail_data": tail_data, "model_config": config, "flops_per_position": per_position,
            "pretrain_flops": pretrain_flops, "sft_flops_per_update": sft_update, "parent_stop_cap": cap,
            "training_flops_at_cap": pretrain_flops + (cap + 100) * sft_update,
            "warmdown_boundary": SWITCH, "first_update_digests_by_lane": checked,
            "arm_schedules": {name: phases(name, STEPS) for name in ARMS}, "init_seeds": [42, 123]}


def initialization(root, arm):
    directory = root / arm / "initialization"
    initial = [read(directory / f"initial-rank{rank}.json") for rank in range(LANES)]
    updated = [read(directory / f"first-update-rank{rank}.json") for rank in range(LANES)]
    name, seed = arm.rsplit("-s", 1)
    expected = read(root / "preflight.json")
    assert len({record["initial_parameters"] for record in initial}) == 1
    for rank, (start, after) in enumerate(zip(initial, updated)):
        assert start["rank"] == rank and (start["init_seed"], start["reference_init_seed"]) == (int(seed), 42)
        assert start["restored_post_init_rng"] == start["reference_post_init_rng"]
        assert start["initial_parameters"] == start["first_forward_parameters"]
        assert start["first_batch"] == expected["first_update_digests_by_lane"][name][rank]
        assert (start["seed42_parameters"] == start["initial_parameters"]) == (seed == "42")
        assert after["first_update_parameters"] not in {start["seed42_parameters"], start["initial_parameters"]}
        assert all(after[key] == value for key, value in start.items())
    return initial


def base(root, arm):
    expected = read(root / "preflight.json")
    initialization(root, arm)
    initial, final = recipe(arm)
    seed = int(arm.rsplit("-s", 1)[1])
    assert seed in expected["init_seeds"]
    directory = root / arm / "nanochat/base_checkpoints" / arm
    for step in (*range(1000, STEPS, 1000), STEPS):
        suffix = f"{step:06}"
        for name in (f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(LANES))):
            assert (directory / name).stat().st_size > 0, name
        meta = read(directory / f"meta_{suffix}.json")
        w2 = read(W2_BASE / f"meta_{suffix}.json")
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["init_from"] in (None, "")
        assert meta["step"] == stage["step"] == step
        assert meta["model_config"] == expected["model_config"] == w2["model_config"]
        assert meta["user_config"]["init_seed"] == seed
        config = {k: v for k, v in meta["user_config"].items() if k not in {"mixture", "model_tag", "init_seed"}}
        original = {k: v for k, v in w2["user_config"].items() if k not in {"mixture", "model_tag"}}
        assert config == original
        if initial == INITIAL and (initial == final or step <= SWITCH):
            assert meta["dataloader_state_dict"] == w2["dataloader_state_dict"]
        assert stage["tokens"] == step * POSITIONS
        assert stage["flops"] == float(stage["tokens"] * expected["flops_per_position"])
        assert stage["data"]["pretrain"] == expected["pretrain"]
        assert stage["mixture"] == initial and stage["mixture_schedule"] == phases(arm, step)
    assert meta["compute_ledger"]["train_flops"] == expected["pretrain_flops"]
    check_allocation(root, arm)
    return meta


def check_allocation(root, arm):
    stable = dict.fromkeys(INITIAL, 0)
    warmdown = dict.fromkeys(INITIAL, 0)
    for rank in range(LANES):
        before = read(root / arm / f"boundary-rank{rank}.json")["fetched_tokens"]
        after = read(root / arm / f"final-rank{rank}.json")["fetched_tokens"]
        for name in stable:
            stable[name] += before[name]
            warmdown[name] += after[name] - before[name]
    allocations = []
    for counts, targets in zip((stable, warmdown), recipe(arm)):
        total = sum(counts.values())
        shares = {name: count / total for name, count in counts.items()}
        for name, share in shares.items():
            assert abs(share - targets[name]) < 0.005, (arm, name, shares)
        allocations.append(shares)
    return allocations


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
    elif action == "mixture":
        print(json.dumps(recipe(args[0])[0]))
    else:
        print(json.dumps({"base": base, "plan": plan}[action](root, *args), indent=2))
