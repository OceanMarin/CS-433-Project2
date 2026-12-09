"""Score identical ordered held-out token positions on each d12 base."""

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
from nanochat.datapipe import fingerprints
from nanochat.tokenizer import get_token_bytes
from schedule_train import INITIAL

BATCH, CONTEXT, STEPS = 32, 1024, 80


@torch.no_grad()
def score(model, tokenizer, token_bytes, device, source, rank, world):
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, BATCH, CONTEXT, "val", [(source, 1.0)], device="cuda"
    )
    digest = hashlib.sha256()
    nats = torch.zeros(STEPS, device=device, dtype=torch.float64)
    sizes = torch.zeros(STEPS, device=device, dtype=torch.int64)
    for i in range(STEPS):
        x, y = next(loader)
        lengths = token_bytes[y.flatten()]
        losses = model(x, y, loss_reduction="none").flatten()
        nats[i] = (losses * (lengths > 0)).sum(dtype=torch.float64)
        sizes[i] = lengths.sum()
        digest.update(x.cpu().numpy().tobytes())
        digest.update(y.cpu().numpy().tobytes())
    dist.reduce(nats, dst=0)
    dist.reduce(sizes, dst=0)
    digests = [None] * world if rank == 0 else None
    dist.gather_object(digest.hexdigest(), digests, dst=0)
    if rank == 0:
        return {
            "bpb": nats.sum().item() / (math.log(2) * sizes.sum().item()),
            "nats_by_global_batch": nats.cpu().tolist(),
            "bytes_by_global_batch": sizes.cpu().tolist(),
            "ordered_token_digests_by_rank": digests,
        }


def main(spec, output):
    _, rank, _, world, device = compute_init("cuda")
    assert world == 4
    model, tokenizer, meta = load_model_spec(spec, device, phase="eval")
    assert meta["step"] == 6977 and meta["model_config"]["sequence_len"] == CONTEXT
    token_bytes = get_token_bytes(device=device)
    result = {
        "model": spec,
        "eval_positions_per_source": BATCH * CONTEXT * STEPS * world,
        "batch_per_rank": BATCH,
        "context": CONTEXT,
        "steps": STEPS,
        "fingerprints": fingerprints(INITIAL, "pretrain"),
        "sources": {},
    }
    model = torch.compile(model, dynamic=False)
    for source in INITIAL:
        result["sources"][source] = score(model, tokenizer, token_bytes, device, source, rank, world)
    if rank == 0:
        Path(output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    compute_cleanup()


if __name__ == "__main__":
    main(*sys.argv[1:])
