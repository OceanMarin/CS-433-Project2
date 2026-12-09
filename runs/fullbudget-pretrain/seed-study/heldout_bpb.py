"""Evaluate three bases on the same finite token windows from each held-out corpus."""

import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_cleanup, compute_init, get_base_dir
from nanochat.dataset import list_parquet_files
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes, get_tokenizer

SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
MODELS = ("fineweb-d12", "mixed-d12", "mixed-d14")
CONTEXT = 1024


def prepare(source, tokenizer, token_bytes):
    files = list_parquet_files(source, "val")
    assert files
    document_count = 0
    tokens = []
    for file in sorted(files):
        for batch in pq.ParquetFile(file).iter_batches(columns=["text"], batch_size=256):
            texts = batch.column(0).to_pylist()
            document_count += len(texts)
            for doc in tokenizer.encode(texts, prepend=tokenizer.get_bos_token_id()):
                tokens.extend(doc)
    manifest = json.loads((Path(get_base_dir()) / "data" / source / "manifest.json").read_text())
    assert document_count == manifest["counts"]["val"]
    windows = torch.tensor(tokens).unfold(0, CONTEXT + 1, CONTEXT).contiguous()
    lengths = token_bytes[windows[:, 1:]]
    evidence = {
        "fingerprint": manifest["fingerprint"],
        "document_count": document_count,
        "val_content_hashes": {entry["file"]: entry["content_sha256"] for entry in manifest["outputs"]
                               if entry["file"].startswith("val/")},
        "window_sha256": hashlib.sha256(windows.numpy().tobytes()).hexdigest(),
        "target_positions": lengths.numel(),
        "text_target_positions": (lengths > 0).sum().item(),
        "target_bytes": lengths.sum().item(),
        "discarded_tail_tokens": len(tokens) - CONTEXT * len(windows) - 1,
        "bpb": {},
    }
    return windows, evidence


def batches(windows, device):
    for rows in windows.split(8):
        rows = rows.to(device)
        yield rows[:, :-1].contiguous(), rows[:, 1:].contiguous()


def main(output, *specs):
    assert len(specs) == len(MODELS)
    _, _, _, world_size, device = compute_init("cuda")
    assert world_size == 1
    token_bytes = get_token_bytes(device="cpu")
    tokenizer = get_tokenizer()
    data = {source: prepare(source, tokenizer, token_bytes) for source in SOURCES}
    for name, spec in zip(MODELS, specs):
        model, _, meta = load_model_spec(spec, device, phase="eval")
        assert meta["model_config"]["sequence_len"] == CONTEXT
        for source, (windows, evidence) in data.items():
            value = evaluate_bpb(model, batches(windows, device), (len(windows) + 7) // 8, token_bytes.to(device))
            evidence["bpb"][name] = value
            print(f"{name} {source}: {value:.8f} BPB")
        del model
    result = {"checkpoints": dict(zip(MODELS, specs)), "sequence_length": CONTEXT,
              "sources": {source: evidence for source, (_, evidence) in data.items()}}
    Path(output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    compute_cleanup()


if __name__ == "__main__":
    main(*sys.argv[1:])
