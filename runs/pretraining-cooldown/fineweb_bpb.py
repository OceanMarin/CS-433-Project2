"""Replay the shared FineWeb holdout and retain paired global batch totals."""

import hashlib
import math
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_cleanup, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.dataset import load_mixture
from nanochat.tokenizer import get_token_bytes
from verify import read, write


@torch.no_grad()
def score(model, loader, token_bytes, world_size, rank, device):
    digest = hashlib.sha256()
    nats = torch.zeros(80, dtype=torch.float32, device=device)
    num_bytes = torch.zeros(80, dtype=torch.int64, device=device)
    for batch in range(len(nats)):
        x, y = next(loader)
        lengths = token_bytes[y.flatten()]
        losses = model(x, y, loss_reduction="none").flatten()
        nats[batch] = (losses * (lengths > 0)).sum()
        num_bytes[batch] = lengths.sum()
        # Store the ordered input/target identity for matching all eight measurements.
        digest.update(x.cpu().numpy().tobytes())
        digest.update(y.cpu().numpy().tobytes())
    dist.reduce(nats, dst=0)
    dist.reduce(num_bytes, dst=0)
    keys = [None] * world_size if rank == 0 else None
    dist.gather_object(digest.hexdigest(), keys, dst=0)
    if rank == 0:
        return nats.cpu().tolist(), num_bytes.cpu().tolist(), keys


model_spec, output, preflight = sys.argv[1:]
_, rank, _, world_size, device = compute_init("cuda")
assert world_size == 4
model, tokenizer, meta = load_model_spec(model_spec, device, phase="eval")
assert meta["step"] in (2457, 147) and meta["model_config"]["sequence_len"] == 1024
mixture = load_mixture("configs/mixtures/baseline.json")
loader = tokenizing_distributed_data_loader_bos_bestfit(tokenizer, 32, 1024, split="val", mixture=mixture, device="cuda")
stats = score(torch.compile(model, dynamic=False), iter(loader), get_token_bytes(device=device), world_size, rank, device)
if rank == 0:
    nats, num_bytes, keys = stats
    result = {
        "fineweb_heldout_bpb": sum(nats) / (math.log(2) * sum(num_bytes)),
        "fineweb_fingerprint": read(Path(preflight))["fingerprints"]["pretrain"]["fineweb"],
        "model": model_spec,
        "step": meta["step"],
        "world_size": world_size,
        "device_batch_size": 32,
        "seq_len": 1024,
        "eval_token_positions": 80 * 4 * 32 * 1024,
        "nats_by_global_batch": nats,
        "bytes_by_global_batch": num_bytes,
        "ordered_token_digests_by_rank": keys,
    }
    write(Path(output), result)
    print(f"{model_spec} FineWeb BPB: {result['fineweb_heldout_bpb']:.8f}")
compute_cleanup()
