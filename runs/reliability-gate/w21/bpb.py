"""Score fixed positions from each of the three held-out pretraining sources."""

import hashlib
import json
import math
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_cleanup, compute_init
from nanochat.datapipe import fingerprints
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.dataset import load_mixture
from nanochat.tokenizer import get_token_bytes


@torch.no_grad()
def score(model, loader, token_bytes, device, rank, world_size):
    digest = hashlib.sha256()
    nats = torch.zeros(80, dtype=torch.float32, device=device)
    byte_counts = torch.zeros(80, dtype=torch.int64, device=device)
    for batch in range(len(nats)):
        x, y = next(loader)
        lengths = token_bytes[y.flatten()]
        losses = model(x, y, loss_reduction="none").flatten()
        nats[batch] = (losses * (lengths > 0)).sum()
        byte_counts[batch] = lengths.sum()
        digest.update(x.cpu().numpy().tobytes())
        digest.update(y.cpu().numpy().tobytes())
    dist.reduce(nats, dst=0)
    dist.reduce(byte_counts, dst=0)
    digests = [None] * world_size if rank == 0 else None
    dist.gather_object(digest.hexdigest(), digests, dst=0)
    if rank == 0:
        nats = nats.tolist()
        byte_counts = byte_counts.tolist()
        return {
            "bpb": sum(nats) / (math.log(2) * sum(byte_counts)),
            "nats_by_global_batch": nats,
            "bytes_by_global_batch": byte_counts,
            "ordered_token_digests_by_rank": digests,
        }


def main(model_spec, output):
    _, rank, _, world_size, device = compute_init("cuda")
    assert world_size == 4
    model, tokenizer, meta = load_model_spec(model_spec, device, phase="eval")
    assert (meta["step"], meta["model_config"]["n_layer"], meta["model_config"]["sequence_len"]) == (4737, 14, 1024)
    model = torch.compile(model, dynamic=False)
    token_bytes = get_token_bytes(device=device)
    sources = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
    source_fingerprints = fingerprints(sources, "pretrain")
    scores = {}
    for source in sources:
        loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, 32, 1024, split="val", mixture=load_mixture({source: 1.0}), device="cuda",
        )
        result = score(model, iter(loader), token_bytes, device, rank, world_size)
        if rank == 0:
            scores[source] = {**result, "fingerprint": source_fingerprints[source]}
            print(f"{model_spec} {source} BPB: {result['bpb']:.8f}")
    if rank == 0:
        destination = Path(output)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "model": model_spec, "step": meta["step"], "world_size": world_size,
            "device_batch_size": 32, "sequence_len": 1024, "positions_per_source": 80 * 4 * 32 * 1024,
            "sources": scores,
        }, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    compute_cleanup()


if __name__ == "__main__":
    main(*sys.argv[1:])
