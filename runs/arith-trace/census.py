"""Run the frozen best-fit packing loop on CPU and count consumed catalog targets."""

import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np

from features import NUMBER, StreamParser, expression, final_marked, literals, number, operations
from nanochat.datapipe import read_manifest, sha256_file, source_root
from nanochat.tokenizer import get_tokenizer
from tasks import registry

RECIPES = {
    "parent": ("gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1", 256, 24, 384, 1416),
    "tail": ("gsm8k:16,mbpp:8,tinygsm:0.125", 192, 32, 512, 25),
}
SEEDS = (1, 2, 42, 3, 4, 5)
DIRECT_START = re.compile(r"^\s*(?:calculate|compute|evaluate|simplify|add|subtract|multiply|divide|what is|find)\b", re.I)
OPERATIONS = re.compile(r"\b(?:plus|minus|times|divided by|multiplied by|subtract|add|multiply|divide|sum|difference|product|quotient)\b", re.I)
INFIX = re.compile(r"\d\s*[)\]}]*\s*(?:[+*/×÷−]|-(?![A-Za-z]))\s*[(\[{]*\s*-?\d")


def matching_order(operands, mentions):
    remaining = iter(mentions)
    return all(any(operand == mention for mention in remaining) for operand in operands)


class Catalog:
    def __init__(self, spec, capacity):
        self.tokenizer = get_tokenizer()
        self.parser = StreamParser(self.tokenizer)
        self.capacity = capacity
        self.train, _, self.description = registry.build_sft_mixture(spec)
        self.tasks = {}
        self.sources = []
        self.fingerprints = {}
        for part in spec.split(","):
            source, epochs = part.split(":")
            task, _ = registry.build_task(source)
            self.tasks[source] = task
            self.sources.extend([source] * (int(float(epochs)) + bool(float(epochs) % 1)))
            manifest = read_manifest(source, "sft")
            path = Path(source_root(source, "sft")) / "train.jsonl"
            expected = next(output["content_sha256"] for output in manifest["outputs"] if output["file"] == path.name)
            assert sha256_file(path) == expected, path
            self.fingerprints[source] = {"train_sha256": expected, "fingerprint": manifest["fingerprint"]}
        assert len(self.sources) == len(self.train.tasks)
        self.metrics = lru_cache(maxsize=None)(self.row_metrics)

    def __len__(self):
        return len(self.train)

    def __getitem__(self, index):
        position = int(self.train.order[index])
        slot = int(np.searchsorted(self.train.starts, position, side="right")) - 1
        name = self.sources[slot]
        row_index = position - int(self.train.starts[slot])
        return name, self.metrics(name, row_index)

    def row_metrics(self, source, row_index):
        row = self.tasks[source][row_index]
        ids, mask = self.tokenizer.render_conversation(row, max_tokens=self.capacity)
        segments = self.parser.segments(ids)
        user = next((text for i, (kind, text, _) in enumerate(segments)
                     if kind == "text" and i > 0 and segments[i - 1][0] == "user_start"), "")
        length = len(self.tokenizer.encode(user))
        mentions = [number(value) for value in NUMBER.findall(user)]
        direct = bool(DIRECT_START.match(user) and (INFIX.search(user) or (len(mentions) >= 2 and OPERATIONS.search(user))))
        assistant = self.tokenizer.encode_special("<|assistant_start|>")
        calls, prose, _ = self.parser.response(ids[ids.index(assistant) + 1:] if assistant in ids else [])
        complete = self.parser.special.get(ids[-1]) == "assistant_end"
        metrics = {"rows": 1, "assistant_targets": sum(mask[1:]), "complete": int(complete)}
        for cutoff in (16, 32, 48):
            if length <= cutoff:
                metrics[f"short_{cutoff}"] = 1
                if direct:
                    metrics[f"direct_{cutoff}"] = 1
        if not calls:
            if source == "metamathqa" and prose:
                metrics["metamath_text"] = 1
            if source == "tinygsm" and re.search(r"\bdef\s+solution\s*\(", prose):
                metrics["tinygsm_code"] = 1
        if calls:
            metrics["tool_rows"] = 1
            metrics["attempts"] = len(calls)
        for call in calls:
            tree = expression(call["expression"]) if call["closed"] else None
            if tree is None:
                continue
            operands = literals(tree)
            result = number(call["returned"])
            if len(operands) >= 2:
                metrics["numeric_operand_calls"] = metrics.get("numeric_operand_calls", 0) + 1
                if matching_order(operands, mentions):
                    metrics["operand_order"] = metrics.get("operand_order", 0) + 1
                elif matching_order(list(reversed(operands)), mentions):
                    metrics["reverse_order"] = metrics.get("reverse_order", 0) + 1
            if "Sub" in operations(tree) and result is not None:
                metrics["subtraction_calls"] = metrics.get("subtraction_calls", 0) + 1
                if result < 0:
                    metrics["negative_subtraction"] = metrics.get("negative_subtraction", 0) + 1
        final = final_marked(prose)
        if calls and complete and final is not None and number(calls[-1]["returned"]) is not None:
            metrics["marked_final_with_return"] = 1
            if final == number(calls[-1]["returned"]):
                metrics["last_return_copied"] = 1
        for key in ("tool_rows", "metamath_text", "tinygsm_code", "negative_subtraction"):
            if metrics.get(key) and length <= 48:
                metrics[f"{key}_short48"] = 1
        # Packing inspects token length only. A range retains that length without copying IDs or masks.
        return range(len(ids)), metrics


def packing_loop(dataset, positions, micro, batch, steps):
    path = Path("scripts/chat_sft.py")
    source = path.read_text(encoding="utf-8")
    loader = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.FunctionDef) and node.name == "sft_data_generator_bos_bestfit")
    source = ast.get_source_segment(source, loader)
    source = source[:source.index("        # Build tensors")]
    changes = {
        "ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_capacity)":
            "source_name, (ids, mask) = conversation",
        "conv_buffer.append((ids, mask))": "conv_buffer.append((ids, mask, source_name))",
        "for i, (conv, _) in enumerate(conv_buffer):": "for i, (conv, _, _) in enumerate(conv_buffer):",
        "conv, conv_mask = conv_buffer.pop(best_idx)":
            "conv, metrics, source_name = conv_buffer.pop(best_idx)\n"
            "                    counts[source_name].update(metrics)\n"
            "                    conv_mask = [0] * len(conv)",
    }
    for old, new in changes.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    source += "        yield consumed\n"
    counts = defaultdict(Counter)
    args = SimpleNamespace(max_seq_len=positions, device_batch_size=micro, fixed_steps=True, num_iterations=steps)
    scope = dict(train_dataset=dataset, tokenizer=dataset.tokenizer, ddp_rank=0, ddp_world_size=1,
                 args=args, grad_accum_steps=batch // micro, counts=counts)
    exec(compile(source, str(path), "exec"), scope)
    return scope[loader.name]("train"), counts


def audit(phase):
    spec, positions, micro, batch, steps = RECIPES[phase]
    dataset = Catalog(spec, positions + 1)
    census = {}
    for seed in SEEDS:
        order = list(range(len(dataset)))
        random.Random(seed).shuffle(order)
        dataset.train.order = np.asarray(order, dtype=np.int64)
        loader, counts = packing_loop(dataset, positions, micro, batch, steps)
        for _ in range(steps * (batch // micro)):
            consumed = next(loader)
        assert consumed == sum(table["rows"] for table in counts.values())
        census[seed] = counts
        print(f"{phase} seed={seed}: {consumed} consumed rows; {dataset.metrics.cache_info()}", flush=True)
    return {"phase": phase, "description": dataset.description, "positions": positions, "steps": steps,
            "fingerprints": dataset.fingerprints, "seeds": census}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=RECIPES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = audit(args.phase)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2))
    temporary.replace(args.output)
