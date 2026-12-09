"""Audit only built training rows. Select unchanged catalog conversations."""

import ast
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys

from nanochat.datapipe import read_manifest, source_root, sha256_file
from nanochat.tokenizer import get_tokenizer
from tasks.customjson import CustomJSON
from tasks.gsm8k import extract_answer


SOURCES = ("gsm8k", "metamathqa", "tinygsm", "smoltalk", "mbpp", "magicoder")
TOKEN_CUTOFFS = (16, 24, 32, 48, 64)
NUMBER = re.compile(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")
INFIX = re.compile(r"\d\s*[)\]}]*\s*(?:[+*/×÷−]|-(?![A-Za-z]))\s*[(\[{]*\s*-?\d")
ARITH_WORD = re.compile(r"\b(?:plus|minus|times|divided by|multiplied by|subtract|add|multiply|divide|sum|difference|product|quotient)\b", re.I)
DIRECT_START = re.compile(r"^\s*(?:calculate|compute|evaluate|simplify|add|subtract|multiply|divide|what is|find)\b", re.I)
ANSWER_MARKER = re.compile(r"(?:####\s*|answer is:\s*)(-?(?:\d[\d,]*(?:\.\d+)?|\.\d+))", re.I)
NUMERIC_AST = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub)


def number(text):
    stripped = text.strip()
    return Decimal(stripped.replace(",", "")) if NUMBER.fullmatch(stripped) else None


def arithmetic_ops(expression):
    try:
        nodes = list(ast.walk(ast.parse(expression.strip(), mode="eval")))
    except SyntaxError:
        return []
    if any(not isinstance(node, NUMERIC_AST) for node in nodes):
        return []
    if any(isinstance(node, ast.Constant) and type(node.value) not in (int, float) for node in nodes):
        return []
    return [type(node.op) for node in nodes if isinstance(node, ast.BinOp)]


def calculator_features(parts):
    calls = [
        (part["text"], number(result["text"]))
        for part, result in zip(parts, parts[1:])
        if part["type"] == "python" and result["type"] == "python_output"
    ]
    final_text = "\n".join(part["text"] for part in parts if part["type"] == "text")
    final = extract_answer(final_text)
    answer = number(final) if final is not None else None
    match = bool(calls and answer is not None and answer == calls[-1][1])
    negative = compound = subtract = False
    for expression, value in calls:
        operations = arithmetic_ops(expression)
        if operations:
            subtract |= ast.Sub in operations
            negative |= ast.Sub in operations and value is not None and value < 0
            compound |= len(operations) >= 2 or "(" in expression
    return match, negative, compound, subtract


def direct_computation(prompt):
    return bool(
        DIRECT_START.match(prompt)
        and (INFIX.search(prompt) or (len(NUMBER.findall(prompt)) >= 2 and ARITH_WORD.search(prompt)))
    )


def digest(indices):
    return hashlib.sha256(json.dumps(indices).encode()).hexdigest()


def audit_source(source, tokenizer):
    manifest = read_manifest(source, "sft")
    path = Path(source_root(source, "sft")) / "train.jsonl"
    expected = next(output["content_sha256"] for output in manifest["outputs"] if output["file"] == path.name)
    assert sha256_file(path) == expected, path
    train = CustomJSON(path)
    end = tokenizer.encode_special("<|assistant_end|>")
    counts = Counter()
    candidates = {}
    seen = set()
    for index in range(len(train)):
        row = train[index]
        messages = row["messages"]
        user = next(message["content"] for message in messages if message["role"] == "user")
        length = len(tokenizer.encode(user))
        counts.update(f"prompt_le_{limit}" for limit in TOKEN_CUTOFFS if length <= limit)
        direct = len(messages) == 2 and direct_computation(user)
        if direct:
            counts.update(f"direct_le_{limit}" for limit in TOKEN_CUTOFFS if length <= limit)
        content = messages[-1]["content"]
        calls = sum(part["type"] == "python" for part in content) if isinstance(content, list) else 0
        counts["rows_with_calls"] += bool(calls)
        counts["calls"] += calls
        if calls:
            match, negative, compound, subtract = calculator_features(content)
            counts["last_return_equals_final"] += match
            counts["negative_subtraction_return"] += negative
            counts["compound_or_parenthesized_call"] += compound
            counts["subtraction_call"] += subtract
            if source == "gsm8k" and match and 1 <= calls <= 2 and length <= 64:
                if negative or compound or subtract:
                    group = "negative_subtraction" if negative else "compound" if compound else "subtraction"
                    if tokenizer.render_conversation(row, max_tokens=193)[0][-1] == end:
                        candidates[index] = [length, group]
        if source == "metamathqa" and direct and length <= 48 and isinstance(content, str):
            key = " ".join(user.lower().split())
            if key not in seen and ANSWER_MARKER.search(content):
                if tokenizer.render_conversation(row, max_tokens=193)[0][-1] == end:
                    candidates[index] = [length, "direct"]
                    seen.add(key)
    return {
        "train_rows": len(train),
        "counts": dict(counts),
        "candidates": candidates,
        "manifest_fingerprint": manifest["fingerprint"],
        "train_sha256": expected,
        "catalog_spec": manifest["spec"],
    }


if __name__ == "__main__":
    tokenizer = get_tokenizer()
    audits = {}
    for source in sys.argv[1:] or SOURCES:
        audit = audit_source(source, tokenizer)
        audits[source] = audit
        print(source, audit["train_rows"], audit["counts"], len(audit["candidates"]), file=sys.stderr)
    print(json.dumps(audits, indent=2))
