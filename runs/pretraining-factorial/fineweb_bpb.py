"""Replay the historical final FineWeb held-out loss measurement."""

import json
from pathlib import Path
import sys

import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_cleanup, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.dataset import load_mixture
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes


model_spec, output, inputs = sys.argv[1:]
_, rank, _, world_size, device = compute_init("cuda")
assert world_size == 4
model, tokenizer, meta = load_model_spec(model_spec, device, phase="eval")
config = meta["user_config"]
assert config["device_batch_size"] == 32 and config["max_seq_len"] == 1024
assert config["eval_tokens"] == 10_485_760 and meta["step"] == 2457 and not config["fp8"]
mixture = load_mixture("configs/mixtures/baseline.json")
loader = tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, 32, 1024, split="val", mixture=mixture, device="cuda"
)
eval_steps = config["eval_tokens"] // (32 * 1024 * world_size)
model = torch.compile(model, dynamic=False)
bpb = evaluate_bpb(model, loader, eval_steps, get_token_bytes(device=device))
if rank == 0:
    result = {
        "fineweb_heldout_bpb": bpb,
        "training_mixture_heldout_bpb": meta["val_bpb"],
        "fingerprint": json.loads(Path(inputs).read_text())["pretrain"]["fineweb"],
        "model": model_spec, "step": meta["step"], "world_size": world_size,
        "device_batch_size": 32, "seq_len": 1024, "eval_steps": eval_steps,
        "eval_token_positions": config["eval_tokens"],
    }
    Path(output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
compute_cleanup()
