"""Use the pinned trainer with the existing seed control and a train-only row view."""

import argparse
import hashlib
import json
import random
import runpy
import sys

import numpy as np
import torch

from nanochat import common
from nanochat.tokenizer import get_tokenizer
from tasks import registry
from tasks.common import Task


class SelectedRows(Task):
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


def select_gsm8k(task):
    tokenizer = get_tokenizer()
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    indices = []
    for index in range(len(task)):
        ids, _ = tokenizer.render_conversation(task[index], max_tokens=193)
        if ids[-1] == assistant_end:
            indices.append(index)
    assert 0 < len(indices) < len(task)
    index_hash = hashlib.sha256(json.dumps(indices).encode()).hexdigest()
    print(f"GSM8K selection: {len(indices)}/{len(task)} train rows; indices sha256 {index_hash}")
    return SelectedRows(task, indices)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gsm8k-fit192", action="store_true")
    options, args = parser.parse_known_args()
    original_init = common.compute_init
    original_build = registry.build_sft_mixture
    original_task = registry.build_task

    def compute_init(*args, **kwargs):
        result = original_init(*args, **kwargs)
        torch.manual_seed(options.seed)
        if result[-1].type == "cuda":
            torch.cuda.manual_seed(options.seed)
        return result

    def build_task(name, kind="sft"):
        train, val = original_task(name, kind)
        if options.gsm8k_fit192 and kind == "sft" and name == "gsm8k":
            train = select_gsm8k(train)
        return train, val

    def build_mixture(spec):
        train, val, description = original_build(spec)
        if options.seed != 42:
            order = list(range(len(train)))
            random.Random(options.seed).shuffle(order)
            train.order = np.asarray(order, dtype=np.int64)
        print(f"SFT seed: {options.seed}; GSM8K fit192: {options.gsm8k_fit192}")
        return train, val, description

    common.compute_init = compute_init
    registry.build_task = build_task
    registry.build_sft_mixture = build_mixture
    sys.argv[:] = ["scripts.chat_sft", *args]
    runpy.run_module("scripts.chat_sft", run_name="__main__")


if __name__ == "__main__":
    main()
