"""Persist the exact single-rank packing boundary before the pending batch."""

import inspect
from pathlib import Path

import torch


def substitute(source, changes):
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Expected one trainer anchor {old!r}")
        source = source.replace(old, new)
    return source


def boundary_path(directory, step):
    return Path(directory) / f"packing_{step:06}.pt"


class PackingBoundary:
    def capture(self, sources, tokens, docs):
        self.pending = {"sources": {name: dict(state) for name, state in sources.items()
                                    if "batch_start" in state},
                        "tokens": dict(tokens), "docs": list(docs)}

    def save(self, directory, step):
        saved = boundary_path(directory, step)
        temporary = saved.with_suffix(".tmp")
        torch.save(self.pending, temporary)
        temporary.replace(saved)

    @staticmethod
    def load(directory, step):
        return torch.load(boundary_path(directory, step), map_location="cpu", weights_only=True)


def adapted_loader(boundary):
    from nanochat import dataloader

    source_batches = substitute(inspect.getsource(dataloader._source_batches), [
        ('    epoch = resume_state.get("epoch", 1) if resume_state is not None else 1',
         '    epoch = resume_state.get("epoch", 1) if resume_state is not None else 1\n'
         '    resume_batch_start = (resume_state["batch_start"] + tokenizer_batch_size\n'
         '                          if resume_state is not None else 0)'),
        ('                base_idx = resume_rg_idx // rg_step\n'
         '                rg_idx = (base_idx + 1) * rg_step + rg_start # advance by one so we don\'t repeat data after resuming',
         '                rg_idx = resume_rg_idx'),
        ('                for i in range(0, len(batch), tokenizer_batch_size):\n'
         '                    yield batch[i:i+tokenizer_batch_size], {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}',
         '                for i in range(resume_batch_start, len(batch), tokenizer_batch_size):\n'
         '                    yield batch[i:i+tokenizer_batch_size], {"pq_idx": pq_idx, "rg_idx": rg_idx,\n'
         '                                                             "epoch": epoch, "batch_start": i}\n'
         '                resume_batch_start = 0'),
    ])
    native = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    packer = substitute(inspect.getsource(native), [
        ('    doc_buffer = []', '    doc_buffer = list(resume_state_dict["docs"]) if resume_state_dict else []'),
        ('    while True:\n        for row_idx in range(B):',
         '    while True:\n        boundary.capture(source_states, source_tokens, doc_buffer)\n        for row_idx in range(B):'),
    ])
    scope = {**vars(dataloader), "boundary": boundary}
    exec(compile(source_batches + "\n" + packer, inspect.getsourcefile(native), "exec"), scope)

    def load(tokenizer, B, T, split, mixture, **kwargs):
        loader = scope[native.__name__] if split == "train" else native
        return loader(tokenizer, B, T, split, mixture, **kwargs)

    return load
