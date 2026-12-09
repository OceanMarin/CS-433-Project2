"""W5 seed control plus W20 catalog-row selections for the SFT tail.

--mbpp-complete keeps only MBPP train rows whose whole rendered conversation fits
in max_seq_len + 1 IDs. --gsm8k-short-extra W appends W extra passes over GSM8K
train rows with one or two structured calculator calls that fit completely,
keeping the ordinary GSM8K rows. Both select by properties of the built catalog
rows only. A JSON receipt with the selected indices' digest goes to $W20_RECEIPT.
"""

import argparse
import hashlib
import json
import os
import random
import runpy
import sys

import numpy as np
import torch

from nanochat import common
from nanochat.tokenizer import get_tokenizer
from tasks import registry
from tasks.common import Task, TaskMixture


class SelectedRows(Task):
    def __init__(self, task, indices, source=None):
        super().__init__()
        self.task = task
        self.indices = indices
        self.source = source

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.indices)

    def get_example(self, index):
        row = self.task[self.indices[index]]
        return {**row, "_combo_source": self.source} if self.source else row


def calls(row):
    content = row["messages"][-1]["content"]
    return 0 if isinstance(content, str) else sum(part["type"] == "python" for part in content)


def complete_indices(task, max_tokens, keep=lambda row: True):
    tokenizer = get_tokenizer()
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    indices = []
    for index in range(len(task)):
        row = task[index]
        if not keep(row):
            continue
        ids, _ = tokenizer.render_conversation(row, max_tokens=max_tokens)
        if ids[-1] == assistant_end:
            indices.append(index)
    assert 0 < len(indices) < len(task)
    return indices


def digest(indices):
    return hashlib.sha256(json.dumps(indices).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mbpp-complete", action="store_true")
    parser.add_argument("--gsm8k-short-extra", type=float, default=0.0)
    options, args = parser.parse_known_args()
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--max-seq-len", type=int, required=True)
    max_tokens = peek.parse_known_args(args)[0].max_seq_len + 1
    receipt = {"seed": options.seed, "max_tokens": max_tokens, "mbpp_complete": options.mbpp_complete,
               "gsm8k_short_extra": options.gsm8k_short_extra}
    original_init = common.compute_init
    original_build = registry.build_sft_mixture
    original_task = registry.build_task

    def compute_init(*a, **kw):
        result = original_init(*a, **kw)
        torch.manual_seed(options.seed)
        if result[-1].type == "cuda":
            torch.cuda.manual_seed(options.seed)
        return result

    def build_task(name, kind="sft"):
        train, val = original_task(name, kind)
        if options.mbpp_complete and kind == "sft" and name == "mbpp":
            indices = complete_indices(train, max_tokens)
            receipt["mbpp"] = {"rows": len(indices), "of": len(train), "sha256": digest(indices)}
            train = SelectedRows(train, indices)
        return train, val

    def build_mixture(spec):
        train, val, description = original_build(spec)
        if options.gsm8k_short_extra > 0:
            gsm8k, _ = registry.build_task("gsm8k")
            indices = complete_indices(gsm8k, max_tokens, lambda row: 1 <= calls(row) <= 2)
            receipt["gsm8k_short"] = {"rows": len(indices), "of": len(gsm8k), "sha256": digest(indices)}
            short = SelectedRows(gsm8k, indices, "gsm8k_short")
            full, frac = int(options.gsm8k_short_extra), options.gsm8k_short_extra % 1
            extras = [short] * full
            if frac:
                extras.append(SelectedRows(gsm8k, indices[: max(1, int(frac * len(indices)))], "gsm8k_short"))
            train = TaskMixture(list(train.tasks) + extras)
            description += f", gsm8k_short x{options.gsm8k_short_extra:g} ({len(indices):,} rows)"
        if options.seed != 42:
            order = list(range(len(train)))
            random.Random(options.seed).shuffle(order)
            train.order = np.asarray(order, dtype=np.int64)
        receipt["mixture_rows"] = len(train)
        receipt["description"] = description
        print(f"SFT seed: {options.seed}; W20 selection: {json.dumps(receipt)}")
        path = os.environ.get("W20_RECEIPT")
        if path:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(receipt, handle, indent=2)
        return train, val, description

    common.compute_init = compute_init
    registry.build_task = build_task
    registry.build_sft_mixture = build_mixture
    sys.argv[:] = ["scripts.chat_sft", *args]
    runpy.run_module("scripts.chat_sft", run_name="__main__")


if __name__ == "__main__":
    main()
