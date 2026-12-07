"""Exercise the historical SFT parser, inheritance, optimizer load and LR schedule."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from nanochat.gpt import GPT, GPTConfig


source = Path("scripts/chat_sft.py").read_text()
flags = (
    "--model-tag=d12 --output-tag=d12 --fixed-steps --num-iterations=147 "
    "--mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 --device-batch-size=32 --batch-size=512 "
    "--val-every=0"
).split()
pins = dict(matrix_lr=0.02, embedding_lr=0.3, unembedding_lr=0.008,
            init_lr_frac=0.8, warmup_ratio=0.0, warmdown_ratio=0.5, final_lr_frac=0.0,
            model_step=2457, load_optimizer=1, max_seq_len=1024)
pinned_flags = flags + [f"--{name.replace('_', '-')}={value}" for name, value in pins.items()]


def read(path):
    return json.loads(path.read_text())


def execute(start, stop, namespace):
    snippet = source.split(start, 1)[1].split(stop, 1)[0]
    exec(compile(snippet, "scripts/chat_sft.py", "exec"), namespace)


def snapshot(groups):
    return [{k: v for k, v in group.items() if k != "params"} for group in groups]


def sft_schedule(base, optimizer_state, argv):
    with torch.device("meta"):
        model = GPT(GPTConfig(**base["model_config"]))
    sys.argv = ["scripts.chat_sft", *argv]
    namespace = dict(argparse=argparse, meta=base, model=model, get_base_dir=lambda: ".",
                     device="meta", ddp_rank=0, load_optimizer_state=lambda *a, **kw: optimizer_state,
                     torch=torch, COMPUTE_DTYPE=torch.bfloat16, print0=lambda *a: None)
    execute("# CLI arguments\n", "# Compute init", namespace)
    execute("# Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value = override)\n",
            "\norig_model = model", namespace)
    execute("# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)\n",
            "# SFT data mixture and DataLoader", namespace)
    execute("# Learning rate schedule (linear warmup, constant, linear warmdown)\n",
            "# Momentum scheduler", namespace)
    optimizer = namespace["optimizer"]
    assert len(optimizer.state) == len(optimizer_state["state"]) > 0
    args = namespace["args"]
    return namespace["user_config"], snapshot(optimizer.param_groups), [
        namespace["get_lr_multiplier"](step / args.num_iterations) for step in range(args.num_iterations)
    ]


def load_shard(directory, step, rank):
    return torch.load(directory / f"optim_{step:06d}_rank{rank}.pt", weights_only=True,
                      map_location="cpu", mmap=True)


def verify_warm_start(control, output, treatment=None):
    base_dir = control / "base_checkpoints/d12"
    sft_dir = control / "chatsft_checkpoints/d12"
    base = read(base_dir / "meta_002457.json")
    sft = read(sft_dir / "meta_000147.json")
    assert base["user_config"]["matrix_lr"] == 0.02
    assert base["user_config"]["warmdown_ratio"] == 0.65
    assert base["user_config"]["save_every"] == sft["user_config"]["save_every"] == -1
    assert base["mixture"] == {"fineweb": 0.6, "finemath": 0.4}
    for model in (base, sft):
        assert (model["device_batch_size"], model["max_seq_len"], model["total_batch_size"]) == (32, 1024, 524288)

    evidence = {"sft_cli": pinned_flags, "checked_ranks": []}
    alternatives = (0.01, 0.04)
    if treatment:
        treatment_dir = treatment / "base_checkpoints/d12"
        candidate = read(treatment_dir / "meta_002457.json")
        alternatives = (candidate["user_config"]["matrix_lr"],)
        assert alternatives[0] in (0.01, 0.04)
    for rank in range(4):
        state = load_shard(base_dir, 2457, rank)
        reference_config, groups, schedule = sft_schedule(base, state, flags)
        assert reference_config == sft["user_config"]
        assert all(g["lr"] == g["initial_lr"] == 0.016 for g in groups if g["kind"] == "muon")
        final = snapshot(load_shard(sft_dir, 147, rank)["param_groups"])
        for group, last in zip(groups, final, strict=True):
            assert group["initial_lr"] == last["initial_lr"]
            assert group["initial_lr"] * schedule[-1] == last["lr"]

        for rate in alternatives:
            if treatment:
                payload = load_shard(treatment_dir, 2457, rank)
            else:
                # Simulate the candidate LR fields in an otherwise real rank shard.
                candidate = {**base, "user_config": {**base["user_config"], "matrix_lr": rate}}
                payload = {**state, "param_groups": [
                    {**group, "lr": rate * base["user_config"]["final_lr_frac"], "initial_lr": rate}
                    if group["kind"] == "muon" else group for group in state["param_groups"]
                ]}
            assert all(g["initial_lr"] == rate for g in payload["param_groups"] if g["kind"] == "muon")
            config, restored, candidate_schedule = sft_schedule(candidate, payload, pinned_flags)
            assert config == {**reference_config, **pins}
            assert restored == groups
            assert candidate_schedule == schedule
        evidence["checked_ranks"].append(rank)

    evidence.update(actual_candidate=treatment is not None, candidate_rates=alternatives,
                    group_settings_after_restore=groups, lr_multipliers=schedule)
    output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    _, control, output, *treatment = sys.argv
    with redirect_stdout(StringIO()):
        verify_warm_start(Path(control), Path(output), Path(treatment[0]) if treatment else None)
    print(f"Verified matched SFT optimizer and LR schedule on all four shards: {output}")
