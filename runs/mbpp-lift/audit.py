"""Replay archived MBPP Easy predictions and census catalog training lengths."""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

from nanochat.execution import execute_code
from nanochat.tokenizer import get_tokenizer
from tasks.eval_suite import (
    CODE_MEMORY_BYTES, CODE_TIMEOUT_SECONDS, build_program, extract_program,
    load_suite, render_mbpp_question, render_python_math_question,
)

FINAL = Path("/scratch/bche/cs433-sft-final-d14-9796ab9")
SCRATCH = FINAL.parent
ARCHIVES = {
    "final": (FINAL, "t"),
    "w28": (SCRATCH / "cs433-sft-parent-d14-w28", "control"),
    "w28b": (SCRATCH / "cs433-sft-parent-d14b-w28b", "control"),
}
CODE = re.compile(r"```(?:python|py)?[^\n]*\n(.*?)```", re.S | re.I)
PROSE = re.compile(r"^(?:Here(?: is|'s)|The (?:code|function)|To (?:find|solve)|"
                   r"This (?:function|code)|Explanation\b|####\s)", re.I)
SIGNATURE = re.compile(r"\btakes\b.*\barguments?\b|missing .*required .*argument|"
                       r"unexpected keyword argument|got multiple values for argument")


def replay(item, row, generated, cap):
    code = extract_program(row["output"])
    assert code == row["extracted"], row["id"]
    at_cap = generated >= cap
    if row["correct"]:
        return "pass", at_cap
    if not code.strip():
        return "format", at_cap

    try:
        parsed = ast.parse(code)
        compile(build_program(item, code, item["test"]), "<official-validation>", "exec")
    except SyntaxError as error:
        line = (error.text or "").strip()
        if PROSE.search(line) or line.startswith("```"):
            return "format", at_cap
        if at_cap and (error.lineno or 0) >= len(code.splitlines()) - 2:
            return "probable_truncation", at_cap
        return "syntax", at_cap

    full = execute_code(build_program(item, code, item["test"]),
                        timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
    assert not full.success, row["id"]
    error = full.error or ""
    entry = item["entry_point"]
    names = {node.name for node in parsed.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if entry not in names and error.startswith("NameError:") and repr(entry) in error:
        return "function_name", at_cap
    if error.startswith("TypeError: " + entry + "()") and SIGNATURE.search(error):
        return "signature", at_cap
    if error.startswith("AssertionError"):
        return "wrong_answer", at_cap
    return "runtime", at_cap


def rows(path):
    with path.open(encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def archived(tokenizer, items, steps, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cohort, (root, prefix) in ARCHIVES.items():
            for seed in (1, 2, 42):
                for tail in steps:
                    path = root / "results" / f"{prefix}-s{seed}-{tail}.predictions.jsonl"
                    records = [row for row in rows(path) if row["id"] in items]
                    assert len(records) == len(items) and {row["id"] for row in records} == items.keys()
                    def classify(row):
                        item = items[row["id"]]
                        prompt = len(tokenizer.encode(item["question"])) + 4
                        generated = row["tokens"] - prompt
                        cap = min(512, 1024 - prompt)
                        assert 0 <= generated <= cap
                        label, at_cap = replay(item, row, generated, cap)
                        return dict(cohort=cohort, seed=seed, tail=tail, id=row["id"],
                                    category=label, generated=generated, at_cap=at_cap)
                    yield from pool.map(classify, records)


def census(tokenizer, path, name):
    lengths = Counter()
    counts = {limit: Counter() for limit in (192, 256, 384)}
    formats = Counter()
    tokens = (tokenizer.encode_special("<|assistant_start|>"),
              tokenizer.encode_special("<|assistant_end|>"))
    for row in rows(path):
        ids, mask = tokenizer.render_conversation(row, max_tokens=sys.maxsize)
        lengths[len(ids)] += 1
        user = next(message["content"] for message in row["messages"] if message["role"] == "user")
        assistant = next(message["content"] for message in row["messages"] if message["role"] == "assistant")
        match = CODE.search(assistant) if isinstance(assistant, str) else None
        if name == "mbpp":
            description, test = user.split("\nYour code should pass this test:\n", 1)
            formats["official_mbpp"] += user == render_mbpp_question(description, [test])
        if name == "tinygsm":
            formats["official_python_math"] += user == render_python_math_question(user.split("\n", 1)[1])
        body_end = None
        if match:
            formats["fenced"] += 1
            prefix = assistant[:match.end(1)]
            # Count actual encoded assistant tokens at the code-body boundary.
            # A BPE merge across the boundary counts as part of the body.
            start = ids.index(tokens[0]) + 1
            before = tokenizer.encode(prefix)
            body_end = start + len(before)
            if ids[start:body_end] != before:
                body_end = next((i for i in range(max(start + 1, body_end - 8), min(body_end + 9, len(ids)))
                                 if len(tokenizer.decode(ids[start:i])) >= len(prefix)), len(ids))
        for limit, count in counts.items():
            retained = limit + 1
            count["row_cut"] += len(ids) > retained
            count["no_targets"] += not any(mask[1:retained])
            count["lost_turn_end"] += ids[retained:].count(tokens[1]) > 0
            count["code_body_cut"] += body_end is not None and body_end > retained
            count["targets_total"] += sum(mask[1:])
            count["targets_kept"] += sum(mask[1:retained])
    total = lengths.total()
    summary = {"rows": total, "max_ids": max(lengths), "formats": dict(formats)}
    summary["limits"] = counts
    summary["fingerprint"] = json.loads(path.with_name("manifest.json").read_text())["fingerprint"]
    return summary


def main():
    action = sys.argv[1]
    tokenizer = get_tokenizer()
    if action == "replay":
        items = {row["id"]: row for row in load_suite("data/val", ("code",)) if row["subset"] == "mbpp_easy"}
        assert len(items) == 91
        assert all(item["question"] == render_mbpp_question(item["prompt"], item["visible_tests"])
                   for item in items.values())
        steps = tuple(map(int, sys.argv[2].split(","))) if len(sys.argv) > 2 else (75,)
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
        for verdict in archived(tokenizer, items, steps, workers):
            print(json.dumps(verdict))
    elif action == "census":
        directory = FINAL / "nanochat/data/sft"
        sources = {name: directory / name for name in ("mbpp", "tinygsm")}
        sources.update({
            "magicoder_code": SCRATCH / "cs433-sft-code-9796ab9/nanochat/data/sft/magicoder_code",
            "magicoder_broad": SCRATCH / "cs433-sft-code-followup-9796ab9/nanochat/data/sft/magicoder_broad",
            "smoltalk": SCRATCH / "cs433-sft-arith-format-ctx_ddc37f35396a/nanochat/data/sft/smoltalk",
        })
        for name, source in sources.items():
            print(json.dumps({"source": name, **census(tokenizer, source / "train.jsonl", name)}))
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
