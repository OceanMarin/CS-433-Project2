"""CPU census of built tool traces and archived official evaluation lengths."""

import ast
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from calculator import result_text, tool_pairs
from nanochat.inference import MeteredLM, load_solver_class
from nanochat.tokenizer import get_tokenizer
from scripts.evaluate import OFFICIAL_CONFIG
from tasks.eval_suite import load_suite, public_view


def records(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def operation(expression):
    try:
        tree = ast.parse(expression.replace(",", "").strip(), mode="eval")
    except SyntaxError:
        return "syntax"
    operators = sorted({type(node.op).__name__ for node in ast.walk(tree) if isinstance(node, ast.BinOp)})
    if ".count(" in expression:
        return "count"
    return "+".join(operators) or "other"


def outcome(stored, engine):
    if engine is None:
        return "no output"
    if stored == engine:
        return "exact"
    try:
        return "numeric formatting" if Decimal(stored.replace(",", "")) == Decimal(engine) else "numeric difference"
    except InvalidOperation:
        return "other text"


class ScriptedPolicy:
    """Emit prescribed tool requests so the actual solver and engine handle them."""

    def __init__(self, scripts, tokenizer):
        self.scripts = scripts
        self.config = SimpleNamespace(sequence_len=1024, n_head=1, n_kv_head=1, n_embd=1, n_layer=1,
                                      vocab_size=tokenizer.get_vocab_size())
        self.end = tokenizer.encode_special("<|assistant_end|>")
        self.prefills = 0

    def get_device(self):
        return torch.device("cpu")

    def estimate_prefill_flops(self, length):
        return 0

    def estimate_decode_flops(self, length):
        return 0

    def forward(self, ids, kv_cache):
        if kv_cache.get_pos() == 0:
            first = self.scripts[self.prefills][0][0]
            self.prefills += 1
            selected = [first]
        else:
            selected = []
            for (script, prompt_length), position in zip(self.scripts, kv_cache.cache_seqlens.tolist()):
                offset = position + 1 - prompt_length
                selected.append(script[offset] if offset < len(script) else self.end)
        kv_cache.advance(ids.shape[1])
        logits = torch.zeros((ids.shape[0], 1, self.config.vocab_size))
        logits[torch.arange(ids.shape[0]), 0, selected] = 1
        return logits


def replay(tokenizer, examples):
    question = "Use the calculator."
    prompt = {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": ""}]}
    length = len(tokenizer.render_for_completion(prompt))
    start, end = (tokenizer.encode_special(f"<|python_{tag}|>") for tag in ("start", "end"))
    output_start, output_end = (tokenizer.encode_special(f"<|output_{tag}|>") for tag in ("start", "end"))
    scripts = [([start, *tokenizer.encode(expression), end], length) for expression, _ in examples]
    lm = MeteredLM(ScriptedPolicy(scripts, tokenizer), tokenizer)
    solver = load_solver_class("solvers/default.py")({"policy": lm}, OFFICIAL_CONFIG)
    captured = []
    generate = lm.generate_many

    def observe(*args, **kwargs):
        completions = generate(*args, **kwargs)
        captured.extend(one[0] for one in completions)
        return completions

    lm.generate_many = observe
    solver.solve_batch([{"id": f"audit/{i}", "family": "math", "question": question} for i in range(len(examples))])
    for (script, _), (_, result), actual in zip(scripts, examples, captured, strict=True):
        forced = [] if result is None else [output_start, *tokenizer.encode(result), output_end]
        assert actual == script + forced
    return len(captured)


def calculator(root):
    tokenizer = get_tokenizer()
    examples = defaultdict(list)
    summaries = {}
    output_start, output_end = (tokenizer.encode_special(f"<|output_{tag}|>") for tag in ("start", "end"))
    for base in (root / "nanochat/data/sft",):
        for path in sorted(base.glob("*/*.jsonl")):
            if path.stem not in ("train", "val"):
                continue
            counts, operations, classes = Counter(), defaultdict(Counter), defaultdict(Counter)
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    counts["rows"] += 1
                    if "python_output" not in line and '"python"' not in line:
                        continue
                    row = json.loads(line)
                    pairs = list(tool_pairs(row))
                    if not pairs:
                        continue
                    counts["tool_rows"] += 1
                    tokens, mask = tokenizer.render_conversation(row, max_tokens=100_000)
                    rendered = [(i, tokens.index(output_end, i + 1))
                                for i, t in enumerate(tokens) if t == output_start]
                    row_match = True
                    for (expression, stored), (begin, end) in zip(pairs, rendered, strict=True):
                        got = result_text(tokenizer, expression)
                        kind = outcome(stored, got)
                        operations[operation(expression)][kind] += 1
                        counts[kind] += 1
                        row_match &= got == stored
                        assert tokens[begin + 1:end] == tokenizer.encode(stored) and not any(mask[begin:end + 1])
                        if got is not None:
                            assert (tokens[begin + 1:end] == tokenizer.encode(got)) == (stored == got)
                        categories = []
                        if got is not None:
                            number = Decimal(got)
                            if number.is_signed():
                                categories.append("negative")
                            if abs(number) >= 1_000_000:
                                categories.append("abs >= 1e6")
                        if end < 193:
                            categories.append("entire output in 193 IDs")
                        for category in categories:
                            classes[category][kind] += 1
                        sample = examples[kind]
                        if len(sample) < 4:
                            sample.append((expression, got, stored))
                    counts["parity_tool_rows"] += row_match
            summaries[f"{path.parent.name}/{path.stem}"] = {"counts": counts, "operations": operations, "classes": classes}
    edge = [(s, result_text(tokenizer, s)) for s in ["1/0", "", "2**4", "1000000*1000000", "1,000-1", "-1/2", "2/1", "2/3"]]
    n = replay(tokenizer, edge + [(x, got) for group in examples.values() for x, got, _ in group])
    return {"files": summaries, "examples": examples, "solver_replays": n, "edge": edge}


def lengths(final):
    tokenizer = get_tokenizer()
    lm = MeteredLM(SimpleNamespace(config=SimpleNamespace(sequence_len=1024)), tokenizer)
    prompts = {item["id"]: len(lm.render_chat(public_view(item)["question"])) for item in load_suite("data/val")}
    counts = defaultdict(Counter)
    for seed in (1, 2, 42):
        rows = list(records(final / f"results/t-s{seed}-75.predictions.jsonl"))
        assert len(rows) == len(prompts) == len({row["id"] for row in rows}) == 638
        for row in rows:
            prompt = prompts[row["id"]]
            total = row["tokens"]
            assert 0 <= total - prompt <= OFFICIAL_CONFIG["max_new_tokens"]
            for bounds in (counts[row["subset"]], counts[f'{row["subset"]}/s{seed}']):
                bounds["count"] += 1
                bounds["prompt_max"] = max(bounds["prompt_max"], prompt)
                bounds["total_max"] = max(bounds["total_max"], total)
                bounds["prompt_gt192"] += prompt > 192
                bucket = next(label for ceiling, label in ((192, "le192"), (256, "193–256"), (384, "257–384"),
                                                            (1024, "gt384")) if total <= ceiling)
                bounds[bucket] += 1
                bounds[bucket + "_correct"] += row["correct"]
    return counts


if __name__ == "__main__":
    root, final = map(Path, sys.argv[1:])
    print(json.dumps({"calculator": calculator(root), "lengths": lengths(final)}, indent=2))
