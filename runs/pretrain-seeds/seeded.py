"""Select the Torch initialization seed for an otherwise stock W2 build."""

import os
import runpy

import torch

from nanochat import common


seed = int(os.environ["W68_SEED"])
assert seed in (1, 2, 3)
original_compute_init = common.compute_init


def seeded_compute_init(*args, **kwargs):
    result = original_compute_init(*args, **kwargs)
    ddp, rank, _, world_size, device = result
    assert ddp and world_size == 4 and device.type == "cuda"
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    print(f"W68 rank {rank}/{world_size}, Torch CPU/CUDA seed {seed}", flush=True)
    return result


if __name__ == "__main__":
    common.compute_init = seeded_compute_init
    runpy.run_module("scripts.base_train", run_name="__main__")
