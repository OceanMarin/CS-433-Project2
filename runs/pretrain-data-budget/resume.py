"""Persist rank-local prefetch and loader state around the pinned course trainer."""

from copy import deepcopy
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from nanochat import dataloader


def replace_once(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after, 1)


def loader_source(source):
    source = replace_once(source, '    epoch = resume_state.get("epoch", 1)',
                          '    resume_batch_idx = resume_state.get("batch_idx", -1) if resume_state else -1\n'
                          '    epoch = resume_state.get("epoch", 1)')
    source = replace_once(source, '                rg_idx = (base_idx + 1) * rg_step + rg_start # advance by one so we don\'t repeat data after resuming\n                resume_rg_idx = None # only do this once',
                          '                rg_idx = base_idx * rg_step + rg_start')
    source = replace_once(source,
                          '                for i in range(0, len(batch), tokenizer_batch_size):\n'
                          '                    yield batch[i:i+tokenizer_batch_size], {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}',
                          '                start = 0\n'
                          '                if first_pass and pq_idx == resume_pq_idx and rg_idx == resume_rg_idx:\n'
                          '                    start = (resume_batch_idx + 1) * tokenizer_batch_size\n'
                          '                    resume_rg_idx = None\n'
                          '                for i in range(start, len(batch), tokenizer_batch_size):\n'
                          '                    yield batch[i:i+tokenizer_batch_size], {\n'
                          '                        "pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch,\n'
                          '                        "batch_idx": i // tokenizer_batch_size,\n'
                          '                    }')
    source = replace_once(source, '    doc_buffer = []',
                          '    doc_buffer = resume_state_dict["buffer"] if resume_state_dict else []')
    return replace_once(source, '            "tokens": dict(source_tokens),',
                        '            "tokens": dict(source_tokens),\n            "buffer": doc_buffer,')


def compact(state):
    return {"tokens": state["tokens"],
            "sources": {name: {k: v for k, v in row.items() if k != "batch_idx"}
                        for name, row in state["sources"].items()}}


def save_rank(checkpoint_dir, step, rank, device, state, x, y):
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"stream_{step:06d}_rank{rank}.pt"
    temporary = target.with_suffix(".tmp")
    torch.save({"state": state, "x": x.cpu(), "y": y.cpu(), "cpu_rng": torch.random.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device)}, temporary)
    temporary.replace(target)


def load_rank(checkpoint_dir, step, rank):
    return torch.load(Path(checkpoint_dir) / f"stream_{step:06d}_rank{rank}.pt",
                      map_location="cpu", weights_only=True)


def mark_complete(checkpoint_dir, step, rank):
    dist.barrier()
    if rank == 0:
        (Path(checkpoint_dir) / f"complete_{step:06d}").touch()
    dist.barrier()


def trainer_source(source):
    source = replace_once(source,
                          'dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]',
                          'rank_stream = load_rank(checkpoint_dir, args.resume_from_step, ddp_rank) if resuming else None\n'
                          'dataloader_resume_state_dict = rank_stream["state"] if resuming else None')
    source = replace_once(source,
                          'x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data',
                          'if resuming:\n'
                          '    x, y = rank_stream["x"].to(device), rank_stream["y"].to(device)\n'
                          '    dataloader_state_dict = rank_stream["state"]\n'
                          '    torch.random.set_rng_state(rank_stream["cpu_rng"])\n'
                          '    torch.cuda.set_rng_state(rank_stream["cuda_rng"], device)\n'
                          '    del rank_stream\n'
                          'else:\n'
                          '    x, y, dataloader_state_dict = next(train_loader)')
    source = replace_once(source, '    if args.eval_every > 0 and',
                          '    if step != args.resume_from_step and args.eval_every > 0 and')
    source = replace_once(source, '    if args.sample_every > 0 and',
                          '    if step != args.resume_from_step and args.sample_every > 0 and')
    source = replace_once(source, '        save_checkpoint(\n',
                          '        save_rank(checkpoint_dir, step, ddp_rank, device, dataloader_state_dict, x, y)\n'
                          '        save_checkpoint(\n')
    source = replace_once(source, '                "dataloader_state_dict": dataloader_state_dict,',
                          '                "dataloader_state_dict": compact(dataloader_state_dict),')
    return replace_once(source, '            rank=ddp_rank,\n        )',
                        '            rank=ddp_rank,\n        )\n        mark_complete(checkpoint_dir, step, ddp_rank)')


def smoke(original, adapted):
    from nanochat.tokenizer import get_tokenizer

    mix = [("fineweb", 0.2), ("finemath_fullbudget", 0.4), ("codeparrot_fullbudget", 0.4)]
    options = {"tokenizer": get_tokenizer(), "B": 8, "T": 1024, "split": "train", "mixture": mix, "device": "cpu"}
    for rank in range(4):
        dist_info = lambda: (True, rank, rank, 4)
        original.__globals__["get_dist_info"] = dist_info
        adapted.__globals__["get_dist_info"] = dist_info
        expected, run = original(**options), adapted(**options)
        for _ in range(64):
            x, y, state = next(run)
            old_x, old_y, archived = next(expected)
            assert compact(state) == archived and torch.equal(x, old_x) and torch.equal(y, old_y)
        restored = adapted(**options, resume_state_dict=deepcopy(state))
        for _ in range(96):
            x, y, state = next(restored)
            old_x, old_y, archived = next(expected)
            assert compact(state) == archived and torch.equal(x, old_x) and torch.equal(y, old_y)
    print("Four-rank CPU smoke matched 64 fresh and 96 resumed microbatches per rank.")


if __name__ == "__main__":
    script = Path(sys.argv.pop(1))
    built = compile(trainer_source(script.read_text()), str(script), "exec")
    original = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    loader = Path(dataloader.__file__)
    namespace = {}
    exec(compile(loader_source(loader.read_text()), str(loader), "exec"), namespace)
    adapted = namespace["tokenizing_distributed_data_loader_with_state_bos_bestfit"]
    if sys.argv[1:] == ["--smoke"]:
        smoke(original, adapted)
    else:
        dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = adapted
        sys.argv[0] = str(script)
        exec(built, {"__name__": "__main__", "__file__": str(script), "save_rank": save_rank,
                    "load_rank": load_rank, "compact": compact, "mark_complete": mark_complete})
