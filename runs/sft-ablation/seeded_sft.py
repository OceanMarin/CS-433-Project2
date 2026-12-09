"""Change the training-mixture order and global training seed for the seed control."""

import argparse
import random
import runpy
import sys

import numpy as np
import torch

from nanochat import common
from tasks import registry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    options, args = parser.parse_known_args()
    seed = options.seed
    original_compute_init = common.compute_init
    original_build_mixture = registry.build_sft_mixture

    def compute_init(*args, **kwargs):
        result = original_compute_init(*args, **kwargs)
        torch.manual_seed(seed)
        return result

    def build_mixture(spec):
        train, val, description = original_build_mixture(spec)
        order = list(range(len(train)))
        random.Random(seed).shuffle(order)
        train.order = np.asarray(order, dtype=np.int64)
        print(f"Training mixture seed {seed}; first ten order positions: {order[:10]}")
        return train, val, description

    common.compute_init = compute_init
    registry.build_sft_mixture = build_mixture
    sys.argv[:] = ["scripts.chat_sft", *args]
    runpy.run_module("scripts.chat_sft", run_name="__main__")


if __name__ == "__main__":
    main()
