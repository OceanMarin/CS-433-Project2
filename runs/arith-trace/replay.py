"""Capture the official batched decode before the solver reduces it to an answer."""

import argparse
import inspect
import json
from pathlib import Path
import textwrap

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_init
from nanochat.engine import Engine
from nanochat.inference import MeteredLM, load_solver_class
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER, run_suite
from tasks.eval_suite import load_suite


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path, rows):
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def instrument_engine(lm):
    """Insert two observations into the installed engine, leaving its outputs unchanged."""
    method = inspect.unwrap(Engine.generate_multi)
    source = textwrap.dedent(inspect.getsource(method))
    source = source[source.index("def generate_multi("):]
    needle = "next_token = state.forced_tokens.popleft() if state.forced_tokens else sampled[j]"
    assert source.count(needle) == 1
    source = source.replace(needle, f"is_forced = bool(state.forced_tokens)\n                {needle}")
    needle = "state.current_tokens.append(next_token)"
    assert source.count(needle) == 1
    source = source.replace(needle, f"{needle}\n                trace_rows[r].append((next_token, is_forced))")
    needle = "result = use_calculator(self.tokenizer.decode(state.python_expr_tokens))"
    assert source.count(needle) == 1
    source = source.replace(
        needle,
        f"{needle}\n                        call_rows[r].append((len(trace_rows[r]) - 1, result))",
    )
    needle = "steps = [0] * n"
    assert source.count(needle) == 1
    source = source.replace(needle, f"{needle}\n    trace_rows = [[] for _ in states]\n    call_rows = [[] for _ in states]")
    needle = "return results, steps"
    assert source.count(needle) == 1
    source = source.replace(needle, "self.trace_rows = trace_rows\n    self.call_rows = call_rows\n    return results, steps")
    scope = method.__globals__.copy()
    exec(compile(source, "<W40 official engine observations>", "exec"), scope)
    lm._engine.generate_multi = scope["torch"].inference_mode()(scope["generate_multi"]).__get__(lm._engine)


class TracedLM(MeteredLM):
    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        self.traces = {}
        instrument_engine(self)

    def generate_many(self, prompts, keys, **kwargs):
        assert kwargs["num_samples"] == 1
        outputs = super().generate_many(prompts, keys, **kwargs)
        assert len(keys) == len(self._engine.trace_rows)
        terminals = {self.tokenizer.encode_special("<|assistant_end|>"), self.tokenizer.get_bos_token_id()}
        for key, prompt, (completion,), trace, returns in zip(
            keys, prompts, outputs, self._engine.trace_rows, self._engine.call_rows, strict=True
        ):
            ids = [token for token, _ in trace]
            expected = ids[:-1] if ids and ids[-1] in terminals else ids
            assert completion == expected, key
            self.traces[key] = {
                "prompt_ids": prompt,
                "token_ids": ids,
                "forced_positions": [i for i, (_, forced) in enumerate(trace) if forced],
                "calculator_returns": returns,
                "completion": self.decode(completion),
                "terminal": self.decode(ids[-1:]) if len(ids) > len(completion) else None,
            }
        return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    _, _, _, _, device = compute_init("cuda")
    model, tokenizer, _ = load_model_spec(args.model, device, phase="eval")
    items = load_suite("data/val")
    if args.smoke:
        items = items[:16]
    solver_class = load_solver_class(SOLVER)
    if args.reference is None:
        official = MeteredLM(model, tokenizer)
        reference = run_suite({"policy": official}, solver_class({"policy": official}, OFFICIAL_CONFIG), items)
        write_jsonl(args.output.with_suffix(".official.jsonl"), reference)
    else:
        reference = read_jsonl(args.reference)
    by_id = {row["id"]: row for row in reference}
    assert len(reference) == len(by_id) and set(by_id) >= {item["id"] for item in items}
    traced = TracedLM(model, tokenizer)
    print(f"Capturing {len(items)} official completions for {args.model}", flush=True)
    records = run_suite({"policy": traced}, solver_class({"policy": traced}, OFFICIAL_CONFIG), items)
    for item, row in zip(items, records, strict=True):
        original = by_id[row["id"]]
        row.update(traced.traces[row["id"]])
        row.update(question=item["question"], answer=item.get("answer"),
                   official_correct=original["correct"], official_output=original["output"],
                   official_extracted=original["extracted"], official_tokens=original["tokens"])
        if row["correct"] != original["correct"]:
            print(f"Correctness mismatch {row['id']}: replay {row['correct']}, official {original['correct']}")
    write_jsonl(args.output, records)
    print(f"{sum(row['correct'] != row['official_correct'] for row in records)} correctness mismatches / {len(records)}")


if __name__ == "__main__":
    main()
