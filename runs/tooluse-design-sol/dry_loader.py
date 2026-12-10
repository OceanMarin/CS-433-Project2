"""Measure fully consumed rows and assistant positions with the frozen packer."""

import ast
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nanochat.tokenizer import get_tokenizer
from tasks import registry

from report import ARMS, SEEDS, TAIL_MIX


class Catalog:
    def __init__(self):
        self.tokenizer = get_tokenizer()
        self.tool_start = self.tokenizer.encode_special("<|python_start|>")
        self.tasks = {}
        self.train = None
        self.sources = None
        self.sequence = None

    @lru_cache(maxsize=600_000)
    def rendered(self, source, row_index, sequence):
        ids, mask = self.tokenizer.render_conversation(self.tasks[source][0][row_index], max_tokens=sequence + 1)
        return source, range(len(ids)), (1, sum(mask[1:]), ids.count(self.tool_start))

    def mix(self, spec, sequence):
        self.sequence = sequence
        for source in registry.mixture_sources(spec):
            if source not in self.tasks:
                self.tasks[source] = registry.build_task(source)
        with patch.object(registry, "build_task", side_effect=self.tasks.__getitem__):
            self.train, _, description = registry.build_sft_mixture(spec)
        self.sources = [
            source
            for part in spec.split(",")
            for source, epochs in [part.split(":")]
            for _ in range(int(float(epochs)) + bool(float(epochs) % 1))
        ]
        assert len(self.sources) == len(self.train.tasks)
        return description

    def seed(self, seed):
        order = list(range(len(self.train)))
        random.Random(seed).shuffle(order)
        self.train.order = np.asarray(order, dtype=np.int64)
        self.slots = np.searchsorted(self.train.starts, self.train.order, side="right") - 1

    def __len__(self):
        return len(self.train)

    def __getitem__(self, index):
        slot = self.slots[index]
        return self.rendered(self.sources[slot], int(self.train.order[index] - self.train.starts[slot]), self.sequence)


def packing_loop(dataset, positions, micro, batch, steps):
    path = Path("scripts/chat_sft.py")
    source = path.read_text(encoding="utf-8")
    loader = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.FunctionDef) and node.name == "sft_data_generator_bos_bestfit")
    source = ast.get_source_segment(source, loader)
    source = source[:source.index("        # Build tensors")]
    changes = {
        "ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_capacity)":
            "source_name, ids, mask = conversation",
        "conv_buffer.append((ids, mask))": "conv_buffer.append((ids, mask, source_name))",
        "for i, (conv, _) in enumerate(conv_buffer):": "for i, (conv, _, _) in enumerate(conv_buffer):",
        "conv, conv_mask = conv_buffer.pop(best_idx)":
            "conv, metrics, source_name = conv_buffer.pop(best_idx)\n"
            "                    counts[source_name].update(dict(zip(metric_names, metrics)))\n"
            "                    conv_mask = range(len(conv))",
    }
    for old, new in changes.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    source += "        yield consumed\n"
    counts = defaultdict(Counter)
    args = SimpleNamespace(max_seq_len=positions, device_batch_size=micro, fixed_steps=False, num_iterations=steps)
    scope = dict(train_dataset=dataset, tokenizer=dataset.tokenizer, ddp_rank=0, ddp_world_size=1,
                 args=args, grad_accum_steps=batch // micro, counts=counts,
                 metric_names=("rows", "assistant_targets", "calculator_starts"))
    exec(compile(source, str(path), "exec"), scope)
    return scope[loader.name]("train"), counts, scope


def audit(catalog, spec, positions, micro, batch, horizon, steps, seed):
    description = catalog.mix(spec, positions)
    catalog.seed(seed)
    loader, counts, scope = packing_loop(catalog, positions, micro, batch, horizon)
    for _ in range(steps * (batch // micro)):
        consumed = next(loader)
    assert consumed == sum(row["rows"] for row in counts.values())
    assert len(catalog) > consumed
    return {"description": description, "seed": seed, "horizon": horizon, "steps": steps,
            "sequence": positions, "available_rows": len(catalog), "consumed_rows": consumed,
            "packer_stop_at_endpoint": scope["last_step"] if "last_step" in scope else False,
            "by_source": dict(counts)}


def main(output):
    catalog = Catalog()
    receipts = {}
    for arm, mix in ARMS.items():
        receipts[arm] = [audit(catalog, mix, 256, 24, 384, 1416, 1416, 42)]
        print(arm, receipts[arm][-1], flush=True)
        for seed in SEEDS:
            if seed != 42:
                receipts[arm].append(audit(catalog, mix, 256, 24, 384, 1416, 25, seed))
    receipts["tail"] = [audit(catalog, TAIL_MIX, 192, 32, 512, 150, 100, 42)]
    control, treatment = (receipts[arm][0]["by_source"] for arm in ARMS)
    assert treatment["gsm8k"]["calculator_starts"] >= 2 * control["gsm8k"]["calculator_starts"]
    for source in ("tinygsm", "mbpp"):
        ratio = treatment[source]["assistant_targets"] / control[source]["assistant_targets"]
        assert 0.9 <= ratio <= 1.1, (source, ratio)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
