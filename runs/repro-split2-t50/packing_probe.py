"""Compare the actual old and new packing generators over their first two updates."""

import ast
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from nanochat.tokenizer import get_tokenizer
from parent_rows import CompleteRows
from tasks import registry


def load_generator(source, namespace):
    tree = ast.parse(source)
    (generator,) = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "sft_data_generator_bos_bestfit"]
    module = ast.Module(body=[generator], type_ignores=[])
    exec(compile(module, "<frozen SFT packer>", "exec"), namespace)
    return namespace[generator.name]("train")


def collect(source, mixture, selection, args, seed, old_wrapper=None):
    original = registry.build_task

    def build_task(name, kind="sft"):
        train, val = original(name, kind)
        if selection:
            train = CompleteRows(train, selection[name])
        if old_wrapper:
            train = old_wrapper.TaggedTrainRows(name, train)
        return train, val

    registry.build_task = build_task
    try:
        train, _, _ = registry.build_sft_mixture(mixture)
    finally:
        registry.build_task = original
    permutation = list(range(len(train)))
    random.Random(seed).shuffle(permutation)
    if old_wrapper:
        train.order = np.asarray(permutation, dtype=np.int64)
    else:
        train.order[:] = permutation
    context = dict(args=args, tokenizer=get_tokenizer(), train_dataset=train, torch=torch, ddp_rank=0,
                   ddp_world_size=1, device_type="cpu", device=torch.device("cpu"), grad_accum_steps=16,
                   Counter=Counter, batch_targets=Counter(), last_step=False)
    batches = load_generator(source, context)
    fingerprints = []
    for _ in range(33):
        inputs, targets = next(batches)
        digest = sha256(inputs.numpy().tobytes() + targets.numpy().tobytes()).hexdigest()
        fingerprints.append([digest, context["approx_progress"]])
    return fingerprints


def main(root):
    os.environ["NANOCHAT_BASE_DIR"] = str(root / "inputs")
    shared = Path("/scratch/bche/cs433-stack512-confirm-w42-bfcd01")
    archived_source = Path("/scratch/bche/cs433-marin-integration-9796ab9/repo/scripts/chat_sft.py")
    spec = spec_from_file_location("w52_tagged_trainer", shared / "shared/trainer.py")
    historical = module_from_spec(spec)
    spec.loader.exec_module(historical)
    # Return the exact source after W52's normal replacements, before its final compile.
    historical.compile = lambda source, *args: source
    old = historical.adapted_source(archived_source)
    current = (root / "repo/scripts/chat_sft.py").read_text()
    membership = json.loads((shared / "selection/512.json").read_text())
    log = (root / "rerun-a/sft.log").read_text()
    for name, indices in membership.items():
        digest = sha256(json.dumps(indices).encode()).hexdigest()
        assert any(line.startswith(name + ": selected") and line.endswith(digest) for line in log.splitlines())

    result = {}
    for title, seeds, shape, horizon, mix in (
        ("parent", (52131, 52132), (512, 12), 1110, "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"),
        ("tail", (52133, 52134), (192, 32), 150, "gsm8k:16,mbpp:8,tinygsm:0.125"),
    ):
        args = SimpleNamespace(max_seq_len=shape[0], device_batch_size=shape[1],
                               num_iterations=horizon, fixed_steps=False)
        for seed in seeds:
            selection = membership if title == "parent" else None
            a = collect(old, mix, selection, args, seed, historical)
            b = collect(current, mix, selection, args, seed)
            assert a == b, (title, seed)
            result[f"{title}-{seed}"] = b
            print(f"{title} {seed}: all 33 packed input/target hashes and progress values matched")
    (root / "packing-probe.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
