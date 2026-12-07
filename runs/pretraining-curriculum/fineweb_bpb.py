"""Measure the common FineWeb sample and retain aligned batch loss totals."""

import hashlib
import json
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


@torch.no_grad()
def score(model, loader, token_bytes, device, steps, rank, world_size):
    digest = hashlib.sha256()
    nats = torch.zeros(steps, device=device)
    sizes = torch.zeros(steps, device=device, dtype=torch.int64)
    for batch in range(steps):
        x, y = next(loader)
        lengths = token_bytes[y.flatten()]
        losses = model(x, y, loss_reduction="none").flatten()
        nats[batch] = (losses * (lengths > 0)).sum()
        sizes[batch] = lengths.sum()
        digest.update(x.cpu().numpy().tobytes())
        digest.update(y.cpu().numpy().tobytes())
    dist.reduce(nats, dst=0)
    dist.reduce(sizes, dst=0)
    digests = [None] * world_size if rank == 0 else None
    dist.gather_object(digest.hexdigest(), digests, dst=0)
    if rank == 0:
        return nats.cpu().tolist(), sizes.cpu().tolist(), digests


def main(model_spec, output, inputs):
    _, rank, _, world_size, device = compute_init("cuda")
    assert world_size == 4
    model, tokenizer, meta = load_model_spec(model_spec, device, phase="eval")
    config = meta["user_config"]
    assert (meta["step"], config["device_batch_size"], config["max_seq_len"], config["eval_tokens"], config["fp8"]) == (
        2457, 32, 1024, 10_485_760, False)
    mixture = load_mixture("configs/mixtures/baseline.json")
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, 32, 1024, split="val", mixture=mixture, device="cuda"
    )
    stats = score(torch.compile(model, dynamic=False), loader, get_token_bytes(device=device), device, 80, rank, world_size)
    if rank == 0:
        nats, sizes, digests = stats
        result = {"fineweb_heldout_bpb": sum(nats) / (math.log(2) * sum(sizes)),
                  "training_mixture_heldout_bpb": meta["val_bpb"],
                  "fingerprint": json.loads(Path(inputs).read_text())["pretrain"]["fineweb"],
                  "model": model_spec, "step": meta["step"], "world_size": world_size,
                  "device_batch_size": 32, "seq_len": 1024, "eval_steps": 80, "eval_token_positions": 10_485_760,
                  "nats_by_global_batch": nats, "bytes_by_global_batch": sizes, "ordered_token_digests_by_rank": digests}
        Path(output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{model_spec} FineWeb BPB: {result['fineweb_heldout_bpb']:.8f}")
    compute_cleanup()


if __name__ == "__main__":
    main(*sys.argv[1:])
