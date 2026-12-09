"""Collect late snapshots in memory while the native base trainer runs."""

from collections import OrderedDict
import json
import os
from pathlib import Path
import sys

import torch

from resume_loader import PackingBoundary, adapted_loader, substitute


STEPS = 4737
STRIDE = 25
OLDEST_LAG = 600
VARIANTS = ("mean200", "mean600", "exp100")


class LateAverages:
    def __init__(self):
        self.sums = {tag: OrderedDict() for tag in VARIANTS}
        self.samples = {tag: [] for tag in VARIANTS}

    @torch.no_grad()
    def observe(self, step, model):
        lag = STEPS - step
        if not 0 <= lag <= OLDEST_LAG or lag % STRIDE:
            return
        weights = {"mean600": 1.0, "exp100": 2 ** (-lag / 100)}
        if lag <= 200:
            weights["mean200"] = 1.0
        for tag, coefficient in weights.items():
            self.samples[tag].append((step, coefficient))
        for name, value in model.state_dict().items():
            if not value.is_floating_point():
                continue
            snapshot = value.detach().to(device="cpu", dtype=torch.float32, copy=True)
            for tag, coefficient in weights.items():
                sums = self.sums[tag]
                if name not in sums:
                    sums[name] = torch.zeros_like(snapshot)
                sums[name].add_(snapshot, alpha=coefficient)

    def save(self, save_checkpoint, directory, step, raw_state, metadata):
        assert step == STEPS
        for tag in VARIANTS:
            samples = self.samples[tag]
            span = 200 if tag == "mean200" else OLDEST_LAG
            assert [s for s, _ in samples] == list(range(step - span, step + 1, STRIDE))
            normalizer = sum(coefficient for _, coefficient in samples)
            state = OrderedDict(raw_state)
            for name, accumulator in self.sums[tag].items():
                state[name] = (accumulator / normalizer).to(dtype=raw_state[name].dtype)
            state._metadata = raw_state._metadata
            variant = {**metadata, "val_bpb": None, "weight_averaging": {
                "source_tag": Path(directory).name, "variant": tag, "samples": samples,
            }}
            save_checkpoint(Path(directory).with_name(tag), step, state, None, variant, rank=0)


def patched_source(path):
    source = path.read_text(encoding="utf-8")
    loop = "while True:\n    last_step = step == num_iterations"
    termination = "    # termination conditions"
    source = substitute(source, [
        ('dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]',
         'dataloader_resume_state_dict = exact_boundary.load(checkpoint_dir, args.resume_from_step) if resuming else None'),
        (loop, "while True:\n    late_averages.observe(step, orig_model)\n    last_step = step == num_iterations"),
        ("            rank=ddp_rank,\n        )", "            rank=ddp_rank,\n        )\n"
         "        if not last_step:\n            exact_boundary.save(checkpoint_dir, step)"),
        (termination, "    if last_step:\n"
         "        late_averages.save(save_checkpoint, checkpoint_dir, step, orig_model.state_dict(),\n"
         "                           late_raw_metadata(checkpoint_dir, step))\n\n" + termination),
    ])
    return compile(source, str(path), "exec")


def main():
    from nanochat import dataloader

    path = Path("scripts/base_train.py")
    assert not {"RANK", "LOCAL_RANK", "WORLD_SIZE"}.intersection(os.environ)
    boundary = PackingBoundary()
    dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = adapted_loader(boundary)

    def raw_metadata(directory, step):
        return json.loads((Path(directory) / f"meta_{step:06}.json").read_text())

    sys.argv[0] = str(path)
    exec(patched_source(path), {"__name__": "__main__", "__file__": str(path), "exact_boundary": boundary,
                               "late_averages": LateAverages(), "late_raw_metadata": raw_metadata})


if __name__ == "__main__":
    main()
