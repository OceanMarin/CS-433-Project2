"""Score each held-out domain using the same packed positions for every base."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_cleanup, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes


def main(spec, output, budget):
    _, rank, _, world, device = compute_init("cuda")
    assert world == 4
    batch, length, steps = 8, 1024, 320
    model, tokenizer, meta = load_model_spec(spec, device, phase="eval")
    token_bytes = get_token_bytes(device=device)
    held_out = budget["held_out_sha256"]
    corpus = Path(os.environ["NANOCHAT_BASE_DIR"]) / "data"
    domains = {}
    for source, expected in held_out.items():
        files = sorted((corpus / source / "val").glob("*.parquet"))
        actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        assert actual == expected
        loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, batch, length, split="val", mixture=[(source, 1.0)], device="cuda"
        )
        digest = hashlib.sha256()

        def checked_batches():
            for x, y in loader:
                digest.update(x.cpu().numpy().tobytes())
                digest.update(y.cpu().numpy().tobytes())
                yield x, y

        bpb = evaluate_bpb(model, checked_batches(), steps, token_bytes)
        assert math.isfinite(bpb)
        hashes = [None] * world
        dist.all_gather_object(hashes, digest.hexdigest())
        domains[source] = {"bpb": bpb, "positions_sha256_by_rank": hashes, "val_sha256": actual}
    if rank == 0:
        result = {"model": spec, "step": meta["step"], "world_size": world,
                  "device_batch_size": batch, "seq_len": length,
                  "positions_per_domain": world * batch * length * steps, "domains": domains}
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(output)
    compute_cleanup()


if __name__ == "__main__":
    model, result, plan = sys.argv[1:]
    main(model, Path(result), json.loads(Path(plan).read_text()))
