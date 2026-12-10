"""Order-seeded tail trainer with optional preflight-verified Magicoder selection."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import runpy
import sys

import numpy as np
import torch

from nanochat import common
from tasks import registry
from tasks.common import Task


class SelectedRows(Task):
    """Subset view over an SFT task using preflight-verified indices."""

    def __init__(self, task, indices):
        super().__init__()
        self.task = task
        self.indices = indices

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.indices)

    def get_example(self, index):
        return self.task[self.indices[index]]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--magicoder-selection", type=Path, default=None)
    options, args = parser.parse_known_args()
    original_init = common.compute_init
    original_build = registry.build_sft_mixture
    original_task = registry.build_task

    selected_magicoder = None
    if options.magicoder_selection is not None:
        payload = json.loads(options.magicoder_selection.read_text(encoding="utf-8"))
        selected_magicoder = payload["magicoder"]
        assert selected_magicoder, "Empty magicoder selection"
        digest = hashlib.sha256(json.dumps(selected_magicoder).encode()).hexdigest()
        print(f"Magicoder selection: {len(selected_magicoder)} rows; indices sha256 {digest}")

    def compute_init(*init_args, **init_kwargs):
        result = original_init(*init_args, **init_kwargs)
        torch.manual_seed(42)
        if result[-1].type == "cuda":
            torch.cuda.manual_seed(42)
        return result

    def build_task(name, kind="sft"):
        train, val = original_task(name, kind)
        if selected_magicoder is not None and kind == "sft" and name == "magicoder":
            train = SelectedRows(train, selected_magicoder)
        return train, val

    def build_mixture(spec):
        train, val, description = original_build(spec)
        if options.seed != 42:
            order = list(range(len(train)))
            random.Random(options.seed).shuffle(order)
            train.order = np.asarray(order, dtype=np.int64)
        print(f"SFT seed: {options.seed}; Magicoder selected: {selected_magicoder is not None}")
        return train, val, description

    common.compute_init = compute_init
    registry.build_task = build_task
    registry.build_sft_mixture = build_mixture
    sys.argv[:] = ["scripts.chat_sft", *args]
    runpy.run_module("scripts.chat_sft", run_name="__main__")


if __name__ == "__main__":
    main()
