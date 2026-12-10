"""Collect item-level replay verification and mechanism counts."""

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from statistics import mean, stdev

from features import StreamParser, canonical, expression, final_marked, literals, number, operations
from nanochat.execution import execute_code
from nanochat.tokenizer import get_tokenizer
from tasks.eval_suite import CODE_MEMORY_BYTES, CODE_TIMEOUT_SECONDS, build_program, load_suite

ARITHMETIC = ("no call", "correct expression and answer", "swapped operands", "operand transcription",
              "wrong operator", "copy failure", "multiple calls or decomposition", "calculator rejected")
GSM = ("correct", "no call", "rejected calls only", "copy failure candidate",
       "copied wrong result", "reasoning or answer selection")
PYTHON = ("correct", "syntax", "runtime", "wrong value", "no solution()", "passed CPU recheck")
QUESTION_OPS = {" plus ": "+", " minus ": "-", " times ": "*"}
QUESTION = re.compile(r"^What is (.+)\?$")


def arithmetic(row, calls):
    if not calls:
        return "no call"
    if len(calls) > 1:
        return "multiple calls or decomposition"
    call = calls[0]
    if call["returned"] is None:
        return "calculator rejected"
    quoted = QUESTION.fullmatch(row["question"]).group(1)
    for word, operator in QUESTION_OPS.items():
        quoted = quoted.replace(word, operator)
    expected, actual = expression(quoted), expression(call["expression"])
    assert expected is not None, row["id"]
    if actual is None:
        return "wrong operator"
    if canonical(actual) == canonical(expected):
        return "correct expression and answer" if number(row["extracted"]) == number(call["returned"]) else "copy failure"
    if canonical(actual, swap_subtraction=True) == canonical(expected, swap_subtraction=True):
        return "swapped operands"
    if operations(actual) == operations(expected) and len(literals(actual)) == len(literals(expected)):
        return "operand transcription"
    if len(operations(actual)) != len(operations(expected)):
        if number(call["returned"]) == number(row["answer"]) or actual == number(row["answer"]):
            return "multiple calls or decomposition"
        if not isinstance(actual, tuple):
            return "multiple calls or decomposition"
    if operations(actual) != operations(expected):
        return "wrong operator"
    return "operand transcription"


def gsm(row, calls, trailing):
    if row["correct"]:
        return "correct"
    if not calls:
        return "no call"
    valid = [number(call["returned"]) for call in calls if number(call["returned"]) is not None]
    if not valid:
        return "rejected calls only"
    last = valid[-1]
    if last == number(row["answer"]) and final_marked(trailing) is not None:
        return "copy failure candidate"
    if last == number(row["extracted"]):
        return "copied wrong result"
    return "reasoning or answer selection"


def python_status(item, row):
    if row["official_correct"]:
        return "correct"
    code = row["official_extracted"] or ""
    if not code.strip():
        return "no solution()"
    try:
        tree = ast.parse(code)
        compile(tree, "<saved solution>", "exec")
    except (ValueError, SyntaxError):
        return "syntax"
    result = execute_code(build_program(item, code, item["test"]),
                          timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
    if result.success:
        return "passed CPU recheck"
    if result.error and result.error.startswith("NameError: name 'solution' is not defined"):
        return "no solution()"
    matched = re.search(r'File "<llm>", line (\d+), in <module>\nAssertionError', result.stderr)
    test_start = len(build_program(item, code, "").splitlines())
    if matched and int(matched[1]) > test_start:
        return "wrong value"
    return "runtime"


def collect(root):
    parser = StreamParser(get_tokenizer())
    items = {item["id"]: item for item in load_suite("data/val")}
    tables = {}
    for path in sorted((root / "traces").glob("*.jsonl")):
        if path.name.endswith(".official.jsonl"):
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == len(items) and {row["id"] for row in rows} == set(items), path
        arith = defaultdict(Counter)
        counts = Counter()
        gsm_counts = Counter()
        gsm_calls = Counter()
        mismatches = []
        differences = []
        details = []
        arithmetic_details = Counter()
        for row in rows:
            if row["correct"] != row["official_correct"]:
                mismatches.append((row["id"], row["official_output"], row["output"]))
            if row["output"] != row["official_output"]:
                differences.append(row["id"])
            if row["subset"] not in ("arithmetic", "gsm8k_easy"):
                continue
            calls, prose, trailing = parser.response(row["token_ids"], row["calculator_returns"], row["forced_positions"])
            if row["subset"] == "arithmetic":
                status = arithmetic(row, calls)
                arithmetic_details["calculator_called"] += bool(calls)
                arithmetic_details["called_and_correct"] += bool(calls) and row["correct"]
                arithmetic_details["correct_fallback_without_marker"] += row["correct"] and final_marked(trailing) is None
                prefix = row["id"].split("/")[1].split("-")[0]
                answer = number(row["answer"])
                sign = "negative" if answer < 0 else "positive" if answer > 0 else "zero"
                for key in ("all", f"{prefix}/{sign}"):
                    arith[key].update([status])
                    arith[key]["correct"] += row["correct"]
                    arith[key]["n"] += 1
            else:
                status = gsm(row, calls, trailing)
                gsm_counts.update([status])
                gsm_calls[len(calls)] += 1
            details.append({"id": row["id"], "status": status, "calls": calls, "prose": prose,
                            "text_after_last_call": trailing, "marked_final": str(final_marked(trailing)),
                            "extracted": row["extracted"], "correct": row["correct"],
                            "official_correct": row["official_correct"]})
        code_rows = [row for row in rows if row["subset"] == "python_math"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for row, status in zip(code_rows, pool.map(lambda r: python_status(items[r["id"]], r), code_rows), strict=True):
                counts.update([status])
                details.append({"id": row["id"], "status": status, "correct": row["official_correct"]})
        detail_path = root / "taxonomy" / path.name
        detail_path.parent.mkdir(exist_ok=True)
        detail_path.write_text("".join(json.dumps(detail) + "\n" for detail in details))
        tables[path.stem] = {"arithmetic": arith, "gsm": gsm_counts, "gsm_calls": gsm_calls,
                             "python": counts, "mismatches": mismatches, "output_differences": differences,
                             "arithmetic_details": arithmetic_details}
    return tables


def line(fields):
    print("| " + " | ".join(str(x) for x in fields) + " |")


def header(fields):
    line(fields)
    line(["---"] * len(fields))


def render(tables):
    print("## Arithmetic taxonomy\n")
    header(["Checkpoint", "Operation / sign", "Items", "Correct", *ARITHMETIC])
    for name, table in tables.items():
        for group, cells in sorted(table["arithmetic"].items(), key=lambda pair: (pair[0] != "all", pair[0])):
            assert sum(cells.get(key, 0) for key in ARITHMETIC) == cells["n"]
            line([name, group, cells["n"], cells["correct"], *(cells.get(key, 0) for key in ARITHMETIC)])
    print("\n## GSM8K Easy taxonomy\n")
    header(["Checkpoint", "Calls/item", "Call histogram", *GSM])
    for name, table in tables.items():
        calls = table["gsm_calls"]
        average = sum(int(k) * v for k, v in calls.items()) / sum(calls.values())
        histogram = ", ".join(f"{k}={v}" for k, v in sorted(calls.items(), key=lambda pair: int(pair[0])))
        line([name, f"{average:.2f}", histogram, *(table["gsm"].get(k, 0) for k in GSM)])
    print("\n## Python Math taxonomy from official saved code\n")
    header(["Checkpoint", *PYTHON])
    for name, table in tables.items():
        line([name, *(table["python"].get(k, 0) for k in PYTHON)])
    print("\n## Item-wise verification\n")
    header(["Checkpoint", "Correctness mismatches", "Changed solver outputs", "Changed IDs and solver outputs"])
    for name, table in tables.items():
        line([name, len(table["mismatches"]), len(table["output_differences"]),
              html_escape(json.dumps(table["mismatches"]))])
    print("\n## Arithmetic call coverage\n")
    header(["Checkpoint", "Called", "Called and correct", "Correct without a trailing numerical marker"])
    for name, table in tables.items():
        counts = table["arithmetic_details"]
        line([name, *(counts.get(key, 0) for key in (
            "calculator_called", "called_and_correct", "correct_fallback_without_marker"))])
    print("\n## Parent and tail comparison\n")
    for arm in ("stacked", "control"):
        pairs = []
        for seed in (1, 2, 42, 3, 4, 5):
            prefix = f"w34-{arm}-s{seed}"
            if prefix + "-parent" in tables and prefix + "-t25" in tables:
                pairs.append((seed, *(tables[prefix + suffix]["arithmetic"]["all"]["correct"] / 2
                                      for suffix in ("-parent", "-t25"))))
        if len(pairs) < 2:
            continue
        print(f"{arm}: seed / parent / tail percentages {pairs}.")
        parents, tails = zip(*[(p, t) for _, p, t in pairs])
        print(f"Mean {mean(parents):.2f}% → {mean(tails):.2f}%. Seed SD {stdev(parents):.2f} → {stdev(tails):.2f} pp.\n")
        lowest = min(pairs, key=lambda pair: pair[2])
        highest = max(pairs, key=lambda pair: pair[2])
        print(f"Lowest tail seed {lowest[0]} and highest tail seed {highest[0]}. Counts below use the same 200 item IDs.\n")
        header(["Arithmetic class", "Low parent", "Low tail", "High parent", "High tail"])
        rows = [tables[f"w34-{arm}-s{seed}-{stage}"]["arithmetic"]["all"]
                for seed in (lowest[0], highest[0]) for stage in ("parent", "t25")]
        for category in ARITHMETIC:
            line([category, *(counts.get(category, 0) for counts in rows)])
        print()


def html_escape(text):
    return text.replace("|", "&#124;").replace("<", "&lt;").replace(">", "&gt;")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("mode", choices=("collect", "markdown"))
    args.add_argument("root", type=Path)
    options = args.parse_args()
    summary = options.root / "taxonomy.json"
    if options.mode == "collect":
        summary.write_text(json.dumps(collect(options.root), indent=2))
    else:
        render(json.loads(summary.read_text()))
