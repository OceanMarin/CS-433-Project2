"""W16 MBPP diagnosis applied to archived official outputs across seeds and tails."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from nanochat.execution import execute_code
from nanochat.tokenizer import get_tokenizer
from tasks.eval_suite import build_program, extract_program, load_suite


def classify(item, row, generated_tokens):
    # Keep the W16 val.py classification order and appendix compile-error relabel.
    code = extract_program(row["output"])
    if not code.strip():
        assert not row["correct"]
        return "Format"
    try:
        parsed = ast.parse(code)
    except SyntaxError as error:
        line = (error.text or "").strip()
        prose = re.search(r"^\s*(?:Here(?: is|\x27s)|The (?:code|function)|To (?:find|solve)|This (?:function|code)|Explanation\b|####\s)", line, re.I)
        assert not row["correct"]
        if generated_tokens == 512 and (error.lineno or 0) >= len(code.splitlines()) - 2:
            return "Cap"
        return "Format" if prose or line.startswith("```") else "Syntax"

    entry = item["entry_point"]
    definitions = {node.name for node in parsed.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    full = execute_code(build_program(item, code, item["test"]), timeout=6, maximum_memory_bytes=2*1024**3)
    assert bool(full.success) == bool(row["correct"]), (row["id"], full.success)
    if full.success:
        return "Pass"
    visible_tests = "\n".join(item["visible_tests"])
    visible = execute_code(build_program(item, code, visible_tests), timeout=3, maximum_memory_bytes=2*1024**3)
    error = visible.error or full.error or ""
    if error.startswith("SyntaxError:"):
        return "Syntax"
    if entry not in definitions and ("NameError" in error or not definitions):
        return "Name"
    if re.search(r"\btakes\b.*\barguments?\b|missing .*required .*argument|unexpected keyword argument|got multiple values for argument", error) and (
        entry + "()" in error or error.startswith("TypeError: " + entry)
    ):
        return "Signature"
    if error.startswith("AssertionError"):
        return "Logic"
    if full.timeout or visible.timeout:
        return "Timeout"
    return "Runtime"


def main(args):
    items = {item["id"]: item for item in load_suite("data/val", ("code",)) if item["subset"] == "mbpp_easy"}
    assert len(items) == 91
    tokenizer = get_tokenizer()
    # Four tokens are the fixed chat wrapper used by the official solver.
    prompt_lengths = {key: len(tokenizer.encode(item["question"])) + 4 for key, item in items.items()}
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path in sorted(args.inputs.glob("*/*.predictions.jsonl")):
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            rows = {row["id"]: row for row in rows if row["id"] in items}
            assert rows.keys() == items.keys(), path
            labels = pool.map(classify, (items[key] for key in rows), rows.values(),
                              (row["tokens"] - prompt_lengths[key] for key, row in rows.items()))
            results[str(path.relative_to(args.inputs))] = dict(Counter(labels))
    assert results
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
