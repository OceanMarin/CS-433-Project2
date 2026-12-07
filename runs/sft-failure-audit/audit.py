"""Analyze saved validation predictions without running generated Python."""

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks.eval_suite import (  # noqa: E402
    aggregate_scores, build_program, extract_math_answer, extract_program,
    load_suite, math_answers_match, parse_number,
)


SUBSETS = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}
OFFICIAL_CONFIG = {"num_samples": 1, "temperature": 0.0, "top_k": 50, "max_new_tokens": 512,
                   "math_aggregation": "first", "code_selection": "first"}


def read_team_archives(directory):
    for name in ("sl192", "sl192_s123"):
        predictions = (directory / f"{name}_outputs.jsonl").read_bytes()
        yield {"run": name, "path": f"team-main:{name}_outputs.jsonl", "data": predictions.decode(),
               "sha256": hashlib.sha256(predictions).hexdigest(),
               "evaluation": json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))}


def parse_program(item, code):
    program = build_program(item, code, item["test"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # Audit grammar, independent of the local warning policy.
        ast.parse(program, mode="exec", feature_version=(3, 10))
        # Compilation checks contextual errors such as a top-level return. The code object is discarded.
        compile(program, "<archived-program>", "exec", dont_inherit=True)
        return ast.parse(code, mode="exec", feature_version=(3, 10))


def classify(rows, items, prompt_lengths):
    by_subset = {subset: Counter() for subset in SUBSETS}
    for row in rows:
        item = items[row["id"]]
        assert (row["family"], row["subset"]) == (item["family"], item["subset"])
        counts = by_subset[row["subset"]]
        counts["items"] += 1
        correct = row["correct"]
        assert type(correct) is bool
        counts["correct"] += correct
        counts["failures"] += not correct
        counts["over_allowance"] += row["over_allowance"]
        output = row["output"]
        counts["blank_output"] += not output.strip()

        at_limit = False
        if prompt_lengths is not None:
            prompt_len = prompt_lengths[row["id"]]
            limit = min(512, 1024 - prompt_len, 16384 - prompt_len)
            assert limit > 0 and 0 < row["tokens"] - prompt_len <= limit
            at_limit = row["tokens"] - prompt_len == limit
            counts["at_limit"] += at_limit
            counts["at_limit_and_failed"] += at_limit and not correct
        row["audit_at_limit"] = at_limit if prompt_lengths is not None else None

        if row["family"] == "math":
            extracted = extract_math_answer(output)
            assert extracted == row["extracted"]
            assert correct == (math_answers_match(extracted, item["answer"]) and not row["over_allowance"])
            numeric = parse_number(extracted) is not None
            counts["numeric"] += numeric
            counts["wrong_numeric"] += numeric and not math_answers_match(extracted, item["answer"])
            counts["nonempty_nonnumeric"] += not numeric and bool(output.strip())
            row["audit_mode"] = "correct" if correct else "wrong_numeric" if numeric else "no_numeric"
            continue

        code = extract_program(output)
        assert code == row["extracted"]
        if not code.strip():
            assert not correct
            counts["empty_code"] += 1
            row["audit_mode"] = "empty_code"
            continue
        try:
            tree = parse_program(item, code)
        except (SyntaxError, ValueError) as exc:
            assert not correct
            counts["invalid_python"] += 1
            row["audit_mode"] = "invalid_python"
            row["static_error"] = getattr(exc, "msg", str(exc))
            counts["cap_incomplete_python"] += at_limit and any(
                cue in row["static_error"] for cue in ("unterminated", "was never closed", "unexpected EOF",
                                                       "expected an indented block", "incomplete input")
            )
            continue
        counts["parseable_python"] += 1
        named = any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == item["entry_point"]
                    for node in tree.body)
        counts["failed_no_top_level_entrypoint"] += not correct and not named
        counts["parseable_failed"] += not correct
        row["audit_mode"] = "correct" if correct else "parseable_failed"
        row["has_top_level_entrypoint"] = named
    return by_subset


def analyze(archive, items, prompt_lengths):
    data = archive["data"]
    assert hashlib.sha256(data.encode()).hexdigest() == archive["sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) == len(items) and {row["id"] for row in rows} == items.keys()
    assert Counter(row["subset"] for row in rows) == SUBSETS
    evaluation = archive["evaluation"]
    assert evaluation["config"] == OFFICIAL_CONFIG and evaluation["suite"] == "data/val"
    summary = aggregate_scores(rows)
    assert summary["subsets"] == evaluation["summary"]["subsets"]
    assert math.isclose(summary["final_score"], evaluation["summary"]["final_score"], abs_tol=1e-12)
    counts = classify(rows, items, prompt_lengths)
    for subset, c in counts.items():
        if subset in {"arithmetic", "gsm8k_easy"}:
            assert c["correct"] + c["wrong_numeric"] + c["blank_output"] + c["nonempty_nonnumeric"] == c["items"]
            c["indeterminate"] = c["wrong_numeric"]
        else:
            assert c["correct"] + c["parseable_failed"] == c["parseable_python"]
            assert c["parseable_python"] + c["empty_code"] + c["invalid_python"] == c["items"]
            c["indeterminate"] = c["parseable_failed"]
    return {"source": archive["path"], "sha256": archive["sha256"], "score": summary["final_score"],
            "token_cap_available": prompt_lengths is not None, "subsets": counts}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kuma", type=Path, help="Read-only archive stream, with prompt lengths as the first record")
    parser.add_argument("team", type=Path, help="Directory containing the archived teammate JSON and predictions")
    parser.add_argument("output", type=Path, help="Write aggregate metrics and their source hashes")
    parser.add_argument("--inspection", type=Path, help="Optional detailed rows for private diagnostic review")
    args = parser.parse_args()
    items = {item["id"]: item for item in load_suite(str(Path(__file__).resolve().parents[2] / "data/val"))}
    archives = [json.loads(line) for line in args.kuma.read_text(encoding="utf-8").splitlines()]
    metadata = archives.pop(0)
    lengths = metadata["prompt_lengths"]
    assert lengths.keys() == items.keys()
    summary = {"kuma_tokenizer_sha256": metadata["tokenizer_sha256"], "runs": {}}
    inspection = {}
    for archive in [*archives, *read_team_archives(args.team)]:
        name = archive["run"]
        result, rows = analyze(archive, items, None if name.startswith("sl192") else lengths)
        summary["runs"][name] = result
        if args.inspection:
            inspection[name] = rows
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.inspection:
        args.inspection.write_text(json.dumps(inspection) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
