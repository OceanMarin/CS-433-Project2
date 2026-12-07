"""Run the course trainer with a source schedule over native packed batches."""

import hashlib
import json
import os
from pathlib import Path
import runpy


STEPS = 2457
MICROBATCHES_PER_UPDATE = 4
SOURCES = ("fineweb", "finemath")
HIGH_MATH = (1228, 737)
LOW_MATH = (1229, 246)


def phases_for(arm):
    if arm == "front":
        return (HIGH_MATH, LOW_MATH)
    if arm == "late":
        return (LOW_MATH, HIGH_MATH)
    raise ValueError(f"Unknown curriculum arm: {arm}")


def source_order(updates, math_updates):
    for index in range(updates):
        use_math = (index + 1) * math_updates // updates > index * math_updates // updates
        yield SOURCES[use_math]


def curriculum_loader(native_loader, tokenizer, B, T, mixture, device, **options):
    import torch
    from nanochat.common import get_dist_info

    arm = os.environ["CURRICULUM_ARM"]
    phases = phases_for(arm)
    _, rank, _, world = get_dist_info()
    assert (world, B, T) == (4, 32, 1024)
    assert torch.device(device).type == "cuda"
    assert dict(mixture) == {"fineweb": 0.6, "finemath": 0.4}
    assert options.pop("resume_state_dict", None) is None, "Curriculum runs start from step zero"

    loaders = {name: native_loader(tokenizer, B, T, "train", [(name, 1.0)], device="cpu", **options)
               for name in SOURCES}
    hashes = {name: hashlib.sha256() for name in SOURCES}
    counts = dict.fromkeys(SOURCES, 0)
    source_states = {name: {"pq_idx": 0, "rg_idx": 0, "epoch": 1} for name in SOURCES}
    cpu_pair = torch.empty((2, B, T), dtype=torch.long)
    gpu_pair = torch.empty_like(cpu_pair, device=device)
    x, y = gpu_pair.unbind()
    phase_records = []
    print(f"Rank {rank}: curriculum {arm}, phases (updates, FineMath updates) {phases}", flush=True)
    for updates, math_updates in phases:
        phase_counts = dict.fromkeys(SOURCES, 0)
        for name in source_order(updates, math_updates):
            for _ in range(MICROBATCHES_PER_UPDATE):
                src_x, src_y, native_state = next(loaders[name])
                cpu_pair[0].copy_(src_x)
                cpu_pair[1].copy_(src_y)
                hashes[name].update(memoryview(cpu_pair.numpy()).cast("B"))
                counts[name] += 1
                phase_counts[name] += 1
                source_states[name] = native_state["sources"][name]
                # The buffer hashed here is the one transferred to the trainer.
                gpu_pair.copy_(cpu_pair)
                state = {"sources": dict(source_states), "tokens": {k: v * B * T for k, v in counts.items()}}
                yield x, y, state
        phase_records.append({"updates": updates, "microbatches": phase_counts,
                              "target_positions": {k: v * B * T for k, v in phase_counts.items()}})

    assert sum(counts.values()) == STEPS * MICROBATCHES_PER_UPDATE
    assert counts["finemath"] == 983 * MICROBATCHES_PER_UPDATE
    audit = {"arm": arm, "rank": rank, "world_size": world, "steps": STEPS,
             "device_batch": B, "sequence_length": T, "microbatches_per_update": MICROBATCHES_PER_UPDATE,
             "microbatches": counts, "target_positions": state["tokens"], "phase_exposure": phase_records,
             "source_state": source_states, "packed_input_target_sha256": {k: h.hexdigest() for k, h in hashes.items()}}
    path = Path(os.environ["CURRICULUM_AUDIT_DIR"]) / f"exposure-rank{rank}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    # The course loop prefetches once after the last trained microbatch.
    # Repeat the final buffer for that unused prefetch without advancing either stream.
    yield x, y, state


def main():
    from nanochat import dataloader

    native = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit

    def scheduled(tokenizer, B, T, split, mixture, device="cuda", **options):
        if split == "train":
            return curriculum_loader(native, tokenizer, B, T, mixture, device, **options)
        return native(tokenizer, B, T, split, mixture, device=device, **options)

    dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = scheduled
    runpy.run_module("scripts.base_train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
