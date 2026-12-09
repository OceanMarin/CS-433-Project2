"""Describe failures in the captured official completions."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from nanochat.execution import execute_code
from tasks.eval_suite import (
    build_program, CODE_MEMORY_BYTES, CODE_TIMEOUT_SECONDS, load_suite, math_answers_match,
)


START, END = "<|python_start|>", "<|python_end|>"
OUT_START, OUT_END = "<|output_start|>", "<|output_end|>"
CALL = re.compile(re.escape(START) + r"((?:(?!<\|).)*)" + re.escape(END), re.S)
OUTPUT = re.compile(re.escape(OUT_START) + r"((?:(?!<\|).)*)" + re.escape(OUT_END), re.S)
EXCEPTIONS = re.compile(r"^(\w+(?:Error|Exception))(?::.*)?$", re.M)


def syntax_tree(expr):
    try:
        return ast.dump(ast.parse(expr.replace(",", "").strip(), mode="eval"))
    except SyntaxError:
        return None


def calls_in(raw):
    calls = []
    for call in CALL.finditer(raw):
        output = OUTPUT.match(raw, call.end())
        calls.append({"expression": call[1], "observed_return": output[1] if output else None})
    return calls


def math_diagnosis(item, row):
    raw = row["raw"]
    calls = calls_in(raw)
    has_marker = START in raw or END in raw
    malformed = raw.count(START) != len(calls) or raw.count(END) != len(calls)
    returned = [call for call in calls if call["observed_return"] is not None]
    correct_value = any(math_answers_match(call["observed_return"], item["answer"]) for call in returned)
    last_return = returned[-1]["observed_return"] if returned else None
    canonical_call = False
    arithmetic = item["subset"] == "arithmetic"
    if arithmetic:
        canonical = item["question"].removeprefix("What is ").removesuffix("?")
        for name, symbol in {"plus": "+", "minus": "-", "times": "*"}.items():
            canonical = canonical.replace(name, symbol)
        expected_tree = syntax_tree(canonical)
        assert expected_tree is not None, item["id"]
        canonical_call = any(syntax_tree(call["expression"]) == expected_tree for call in returned)
    if row["correct"]:
        category = "correct"
    elif not has_marker:
        category = "no call"
    elif arithmetic and not math_answers_match(last_return, item["answer"]) and math_answers_match(row["extracted"], last_return):
        category = "wrong later expression" if correct_value else "wrong expression"
    elif correct_value or not returned:
        category = "format/execution/final answer"
    else:
        category = "wrong expression" if arithmetic else "no final-valued tool return"
    return {
        "category": category, "calls": calls, "malformed_call_markers": malformed,
        "any_call_marker": has_marker, "any_tool_return": bool(returned),
        "any_correct_value": correct_value, "canonical_arithmetic_call": canonical_call,
    }


def mbpp_diagnosis(item, row):
    code = row["extracted"]
    raw = row["raw"]
    program = build_program(item, code, item["test"])
    syntax_valid = True
    try:
        tree = ast.parse(program)
        compile(tree, "<diagnostic>", "exec")
    except SyntaxError:
        syntax_valid = False
    names = set()
    if syntax_valid:
        names = {node.name for node in ast.walk(ast.parse(code)) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    entry = item["entry_point"]
    missing_entry_definition = syntax_valid and entry not in names
    exception = None
    if row["correct"]:
        category = "correct"
    elif row["truncated"] and (not syntax_valid or raw.count("```") % 2):
        category = "cap with incomplete code"
    elif not syntax_valid or not code.strip():
        category = "syntax/empty"
    else:
        result = execute_code(program, timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
        matches = EXCEPTIONS.findall((result.stderr or "") + "\n" + (result.error or ""))
        exception = matches[0] if matches else None
        if exception == "NameError" and f"name '{entry}' is not defined" in (result.stderr or ""):
            category = "wrong/missing entry point"
        elif exception == "AssertionError":
            category = "logic/assertion"
        elif result.timeout or result.memory_exceeded:
            category = "runtime resource limit"
        elif result.success:
            category = "non-reproduced test failure"
        else:
            category = "other runtime error"
    return {
        "category": category, "syntax_valid": syntax_valid, "any_call_marker": START in raw or END in raw,
        "missing_entry_definition": missing_entry_definition, "runtime_exception": exception,
        "definitions": sorted(names),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines()]
    items = {item["id"]: item for item in load_suite("data/val")}
    assert {r["id"] for r in records} == {i for i, item in items.items() if item["subset"] != "python_math"}
    assert len(records) == 438

    def diagnose(row):
        item = items[row["id"]]
        detail = math_diagnosis(item, row) if item["family"] == "math" else mbpp_diagnosis(item, row)
        return {**row, **detail, "prompt": item["question"], "answer": item.get("answer")}

    with ThreadPoolExecutor(max_workers=8) as pool:
        reviewed = list(pool.map(diagnose, records))
    summary = {}
    for subset in ("arithmetic", "gsm8k_easy", "mbpp_easy"):
        rows = [r for r in reviewed if r["subset"] == subset]
        summary[subset] = {
            "count": len(rows), "correct": sum(r["correct"] for r in rows),
            "classes": dict(Counter(r["category"] for r in rows)), "cap": sum(r["truncated"] for r in rows),
        }
        for field in ("any_call_marker", "any_tool_return", "malformed_call_markers", "any_correct_value",
                      "canonical_arithmetic_call", "syntax_valid", "missing_entry_definition"):
            if field in rows[0]:
                summary[subset][field] = sum(r[field] for r in rows)
        if "calls" in rows[0]:
            calls = [call for r in rows for call in r["calls"]]
            summary[subset]["complete_call_count"] = len(calls)
            summary[subset]["call_return_count"] = sum(c["observed_return"] is not None for c in calls)
    args.output.write_text(json.dumps({"summary": summary, "rows": reviewed}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
