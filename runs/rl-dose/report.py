"""Collect W54 RL dose & target sweep results, paired bootstrap, Arithmetic traces, and MBPP failure categories."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re

import numpy as np

from nanochat.execution import execute_code
from nanochat.tokenizer import get_tokenizer
from tasks.eval_suite import CODE_MEMORY_BYTES, CODE_TIMEOUT_SECONDS, build_program, extract_program, load_suite
from verify import CAP, SEEDS, SUBSETS, check_evaluation, read_json

ARMS_W2 = ("tail25", "math-1m", "math-3m", "math-5m", "code-1m", "code-3m", "code-5m", "mix-best")
ARMS_S123 = ("tail25", "s123-best")

ARITH_CLASSES = (
    "no call",
    "correct expression and answer",
    "swapped operands",
    "operand transcription",
    "wrong operator",
    "copy failure",
    "multiple calls or decomposition",
    "calculator rejected",
)
MBPP_CLASSES = (
    "pass",
    "wrong_answer",
    "runtime",
    "syntax",
    "probable_truncation",
    "signature",
    "function_name",
    "format",
)

QUESTION_OPS = {" plus ": "+", " minus ": "-", " times ": "*"}
QUESTION_RE = re.compile(r"^What is (.+)\?$")
PROSE_RE = re.compile(
    r"^(?:Here(?: is|'s)|The (?:code|function)|To (?:find|solve)|"
    r"This (?:function|code)|Explanation\b|####\s)",
    re.I,
)
SIGNATURE_RE = re.compile(
    r"\btakes\b.*\barguments?\b|missing .*required .*argument|"
    r"unexpected keyword argument|got multiple values for argument"
)
MARKERS = ("python_start", "python_end", "output_start", "output_end")


def parse_number(value):
    if value is None:
        return None
    try:
        result = Decimal(str(value).strip().replace(",", ""))
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def parse_expression(text):
    try:
        node = ast.parse(text.replace(",", "").strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None

    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return parse_number(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            child = visit(n.operand)
            if isinstance(child, Decimal):
                return -child if isinstance(n.op, ast.USub) else child
            if child is not None:
                return type(n.op).__name__, child
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)):
            left, right = visit(n.left), visit(n.right)
            if left is not None and right is not None:
                return type(n.op).__name__, left, right
        return None

    return visit(node)


def literals(tree):
    if isinstance(tree, Decimal):
        return [tree]
    if tree is None:
        return []
    return [v for c in tree[1:] for v in literals(c)]


def operations(tree):
    if not isinstance(tree, tuple):
        return []
    return [tree[0]] + [op for c in tree[1:] for op in operations(c)]


def canonical(tree, swap_subtraction=False):
    if not isinstance(tree, tuple):
        return tree
    op, *children = tree
    values = tuple(canonical(c, swap_subtraction) for c in children)
    if op in ("Add", "Mult") or (swap_subtraction and op == "Sub"):
        values = tuple(sorted(values, key=repr))
    return (op, *values)


class StreamParser:
    def __init__(self, tokenizer):
        self.decode = tokenizer.decode
        specials = (*MARKERS, "assistant_start", "assistant_end", "user_start", "user_end")
        self.special = {tokenizer.encode_special(f"<|{name}|>"): name for name in specials}
        self.special[tokenizer.get_bos_token_id()] = "bos"

    def segments(self, ids):
        parts, start = [], 0
        for i, tok in enumerate(ids):
            if tok not in self.special:
                continue
            if i > start:
                parts.append(("text", self.decode(ids[start:i]), i - 1))
            parts.append((self.special[tok], "", i))
            start = i + 1
        if start < len(ids):
            parts.append(("text", self.decode(ids[start:]), len(ids) - 1))
        return parts

    def calls(self, ids, calculator_returns, forced_positions):
        calls, block, text = [], None, []
        observed = dict(calculator_returns)
        forced = set(forced_positions)
        for kind, fragment, pos in self.segments(ids):
            if kind == "python_start":
                calls.append({"expression": "", "closed": False, "returned": None})
                block, text = "python", []
            elif kind == "output_start":
                block = "output" if calls and pos in forced else "other"
                text = []
            elif kind == "python_end" and block == "python":
                calls[-1].update(expression="".join(text), closed=True, returned=observed.get(pos))
                block = None
            elif kind == "output_end" and block in ("output", "other"):
                block = None
            elif kind == "text":
                if block == "python":
                    text.append(fragment)
                    calls[-1]["expression"] = "".join(text)
        return calls


def classify_arithmetic(row, calls):
    if not calls:
        return "no call"
    if len(calls) > 1:
        return "multiple calls or decomposition"
    call = calls[0]
    if call["returned"] is None:
        return "calculator rejected"
    quoted = QUESTION_RE.fullmatch(row["question"]).group(1)
    for word, op in QUESTION_OPS.items():
        quoted = quoted.replace(word, op)
    expected, actual = parse_expression(quoted), parse_expression(call["expression"])
    assert expected is not None, row["id"]
    if actual is None:
        return "wrong operator"
    if canonical(actual) == canonical(expected):
        return "correct expression and answer" if parse_number(row["extracted"]) == parse_number(call["returned"]) else "copy failure"
    if canonical(actual, swap_subtraction=True) == canonical(expected, swap_subtraction=True):
        return "swapped operands"
    if operations(actual) == operations(expected) and len(literals(actual)) == len(literals(expected)):
        return "operand transcription"
    if len(operations(actual)) != len(operations(expected)):
        if parse_number(call["returned"]) == parse_number(row["answer"]) or actual == parse_number(row["answer"]):
            return "multiple calls or decomposition"
        if not isinstance(actual, tuple):
            return "multiple calls or decomposition"
    if operations(actual) != operations(expected):
        return "wrong operator"
    return "operand transcription"


def classify_mbpp_item(item, row, tokenizer):
    if row["correct"]:
        return "pass"
    code = extract_program(row["output"])
    if not code.strip():
        return "format"
    prompt = len(tokenizer.encode(item["question"])) + 4
    generated = row["tokens"] - prompt
    cap = min(512, 1024 - prompt)
    at_cap = generated >= cap
    try:
        parsed = ast.parse(code)
        compile(build_program(item, code, item["test"]), "<official-validation>", "exec")
    except SyntaxError as err:
        line = (err.text or "").strip()
        if PROSE_RE.search(line) or line.startswith("```"):
            return "format"
        if at_cap and (err.lineno or 0) >= len(code.splitlines()) - 2:
            return "probable_truncation"
        return "syntax"
    full = execute_code(
        build_program(item, code, item["test"]),
        timeout=CODE_TIMEOUT_SECONDS,
        maximum_memory_bytes=CODE_MEMORY_BYTES,
    )
    error = full.error or ""
    entry = item["entry_point"]
    names = {n.name for n in parsed.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if entry not in names and error.startswith("NameError:") and repr(entry) in error:
        return "function_name"
    if error.startswith(f"TypeError: {entry}()") and SIGNATURE_RE.search(error):
        return "signature"
    if error.startswith("AssertionError"):
        return "wrong_answer"
    return "runtime"


def load_run_record(root, arm, base, seed):
    if arm == "tail25":
        run_dir = root / "runs" / f"tail25-{base}-s{seed}"
        if not (run_dir / "done").is_file():
            return None
        meta = read_json(run_dir / "nanochat" / "chatsft_checkpoints" / "tail25" / "meta_000025.json")
        step = 25
        rl_stage = None
    else:
        run_dir = root / "runs" / f"{arm}-{base}-s{seed}"
        if not (run_dir / "done").is_file():
            return None
        step = int((run_dir / "rl_step").read_text().strip())
        meta = read_json(run_dir / "nanochat" / "chatrl_checkpoints" / f"rl-{arm}-{base}-s{seed}" / f"meta_{step:06d}.json")
        rl_stage = meta["compute_ledger"]["stages"][-1]
    flops = int(meta["compute_ledger"]["train_flops"])
    assert flops <= CAP, f"{arm} {base} s{seed} exceeds CAP: {flops}"
    report = check_evaluation(run_dir / "eval.json", run_dir / "eval.predictions.jsonl", flops)
    preds = [json.loads(line) for line in (run_dir / "eval.predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    by_subset = {k: {} for k in SUBSETS}
    for row in preds:
        by_subset[f"{row['family']}/{row['subset']}"][row["id"]] = int(bool(row["correct"]))
    traces = [json.loads(line) for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return {
        "arm": arm,
        "base": base,
        "seed": seed,
        "step": step,
        "flops": flops,
        "rl_stage": rl_stage,
        "report": report,
        "by_subset": by_subset,
        "preds": preds,
        "traces": traces,
    }


def paired_ci(cand_runs, ctrl_runs):
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    seed_deltas = np.zeros(len(cand_runs))
    for subset, count in SUBSETS.items():
        ids = sorted(cand_runs[0]["by_subset"][subset])
        diffs = np.asarray([[c["by_subset"][subset][i] - r["by_subset"][subset][i] for i in ids]
                            for c, r in zip(cand_runs, ctrl_runs)])
        seed_deltas += 25.0 * diffs.mean(axis=1)
        item_mean = diffs.mean(axis=0)
        support, freq = np.unique(item_mean, return_counts=True)
        draws += 25.0 * (rng.multinomial(count, freq / count, len(draws)) @ support) / count
    mean = float(seed_deltas.mean())
    crit = 4.3026527297
    radius = crit * float(seed_deltas.std(ddof=1)) / np.sqrt(len(seed_deltas))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return mean, [float(x) for x in seed_deltas], (float(lo), float(hi)), (mean - radius, mean + radius)


def trace_stats(runs, parser, items_by_id, tokenizer):
    arith_counts = Counter()
    arith_called_correct = 0
    arith_called = 0
    mbpp_counts = Counter()
    per_seed_nocall = []
    per_seed_multicall = []
    mbpp_rows_all = []
    for run in runs:
        seed_nc = 0
        seed_mc = 0
        for row in run["traces"]:
            if row["subset"] == "arithmetic":
                calls = parser.calls(row["token_ids"], row["calculator_returns"], row["forced_positions"])
                cat = classify_arithmetic(row, calls)
                arith_counts[cat] += 1
                if calls:
                    arith_called += 1
                    arith_called_correct += int(bool(row["official_correct"]))
                if cat == "no call":
                    seed_nc += 1
                if cat == "multiple calls or decomposition":
                    seed_mc += 1
        per_seed_nocall.append(seed_nc)
        per_seed_multicall.append(seed_mc)
        for row in run["preds"]:
            if row["subset"] == "mbpp_easy":
                mbpp_rows_all.append((items_by_id[row["id"]], row))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for cat in pool.map(lambda pair: classify_mbpp_item(pair[0], pair[1], tokenizer), mbpp_rows_all):
            mbpp_counts[cat] += 1
    return {
        "arith_counts": dict(arith_counts),
        "arith_called": arith_called,
        "arith_called_correct": arith_called_correct,
        "per_seed_nocall": per_seed_nocall,
        "per_seed_multicall": per_seed_multicall,
        "mbpp_counts": dict(mbpp_counts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    options = parser.parse_args()
    root = options.root

    tokenizer = get_tokenizer()
    stream_parser = StreamParser(tokenizer)
    items_by_id = {item["id"]: item for item in load_suite("data/val")}

    data = {}
    for base, arms in (("w2", ARMS_W2), ("s123", ARMS_S123)):
        for arm in arms:
            runs = [load_run_record(root, arm, base, s) for s in SEEDS]
            if all(r is not None for r in runs):
                data[base, arm] = runs

    lines = ["# W54 RL dose and target sweep results", ""]
    if (root / "gate_stage2.json").is_file():
        g2 = read_json(root / "gate_stage2.json")
        lines.append(f"- **Stage 2 gate (mix dose):** selected total dose from `{g2['selected_stage1_arm']}` "
                     f"({g2['selected_stage1_mean_pct']:.2f}%) -> `{g2['mix_math_tokens']:,}` math + `{g2['mix_code_tokens']:,}` code tokens.")
    if (root / "gate_stage3.json").is_file():
        g3 = read_json(root / "gate_stage3.json")
        lines.append(f"- **Stage 3 gate (s123 port):** selected `{g3['selected_w2_arm']}` "
                     f"({g3['selected_w2_mean_pct']:.2f}% on W2) -> `{g3['math_tokens']:,}` math + `{g3['code_tokens']:,}` code tokens.")
    lines.append("")

    for base, title, arms in (
        ("w2", "W2 stack512 (parent 1,416 + tail 25, seeds 1, 2, 42)", ARMS_W2),
        ("s123", "s123 stack512-short (parent 1,416 + tail 25, seeds 1, 2, 42)", ARMS_S123),
    ):
        lines.append(f"## {title}\n")
        lines.append("| Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Seed SD | Seeds (1 / 2 / 42) | Δ vs no-RL (pp) | Item 95% CI | Seed 95% CI |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|")
        ctrl = data.get((base, "tail25"))
        for arm in arms:
            runs = data.get((base, arm))
            if runs is None:
                lines.append(f"| {arm} | Pending | — | — | — | — | — | — | — | — | — |")
                continue
            ov = [100.0 * r["report"]["summary"]["final_score"] for r in runs]
            subs = [np.mean([100.0 * r["report"]["summary"]["subsets"][k]["accuracy"] for r in runs]) for k in SUBSETS]
            sd = float(np.std(ov, ddof=1))
            ov_str = " / ".join(f"{x:.2f}%" for x in ov)
            sub_str = " | ".join(f"{x:.2f}%" for x in subs)
            if arm == "tail25" or ctrl is None:
                lines.append(f"| {arm} | {np.mean(ov):.2f}% | {sub_str} | {sd:.2f} | {ov_str} | — | — | — |")
            else:
                mean_d, _, ici, sci = paired_ci(runs, ctrl)
                lines.append(
                    f"| {arm} | {np.mean(ov):.2f}% | {sub_str} | {sd:.2f} | {ov_str} | "
                    f"{mean_d:+.2f} | [{ici[0]:+.2f}, {ici[1]:+.2f}] | [{sci[0]:+.2f}, {sci[1]:+.2f}] |"
                )
        lines.append("")

    # Arithmetic and MBPP taxonomy
    lines.append("## Arithmetic trace taxonomy (pooled 600 items across seeds 1, 2, 42)\n")
    lines.append("| Base | Arm | No call (mean / 200; seeds) | Multi-call or decomp | Rejected | Correct expr & ans | Swapped | Wrong op | Transcr. | Copy fail | Called acc |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    diag_cache = {}
    for base, arms in (("w2", ARMS_W2), ("s123", ARMS_S123)):
        for arm in arms:
            runs = data.get((base, arm))
            if runs is None:
                continue
            st = trace_stats(runs, stream_parser, items_by_id, tokenizer)
            diag_cache[base, arm] = st
            ac = st["arith_counts"]
            nc_mean = sum(st["per_seed_nocall"]) / 3.0
            nc_seeds = "/".join(str(x) for x in st["per_seed_nocall"])
            cond = (100.0 * st["arith_called_correct"] / st["arith_called"]) if st["arith_called"] else 0.0
            lines.append(
                f"| {base} | {arm} | {nc_mean:.1f} ({nc_seeds}) | {ac.get('multiple calls or decomposition', 0)} | "
                f"{ac.get('calculator rejected', 0)} | {ac.get('correct expression and answer', 0)} | "
                f"{ac.get('swapped operands', 0)} | {ac.get('wrong operator', 0)} | "
                f"{ac.get('operand transcription', 0)} | {ac.get('copy failure', 0)} | {cond:.2f}% |"
            )
    lines.append("")

    lines.append("## MBPP Easy failure categories (pooled 273 trials across seeds 1, 2, 42)\n")
    lines.append("| Base | Arm | Pass | Wrong answer | Runtime | Syntax | Probable trunc | Signature | Func name | Format |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for base, arms in (("w2", ARMS_W2), ("s123", ARMS_S123)):
        for arm in arms:
            if (base, arm) not in diag_cache:
                continue
            mc = diag_cache[base, arm]["mbpp_counts"]
            lines.append(f"| {base} | {arm} | " + " | ".join(str(mc.get(k, 0)) for k in MBPP_CLASSES) + " |")
    lines.append("")

    # Compute ledgers
    lines.append("## Realized FLOP ledgers and archived weights\n")
    lines.append("| Base | Arm | Seed | RL step | Math tokens | Code tokens | C_RL (FLOPs) | FLOPs / RL tok | Total FLOPs | % of 3e18 | Status |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for base, arms in (("w2", ARMS_W2), ("s123", ARMS_S123)):
        for arm in arms:
            runs = data.get((base, arm))
            if runs is None:
                continue
            for r in runs:
                if r["rl_stage"] is None:
                    lines.append(
                        f"| {base} | {arm} | {r['seed']} | — | 0 | 0 | 0 | — | "
                        f"{r['flops']:,} | {100.0 * r['flops'] / CAP:.3f}% | OK (<=3e18) |"
                    )
                else:
                    s = r["rl_stage"]
                    toks = s["math_tokens"] + s["code_tokens"]
                    fpt = s["flops"] / toks if toks > 0 else 0.0
                    lines.append(
                        f"| {base} | {arm} | {r['seed']} | {r['step']} | {int(s['math_tokens']):,} | {int(s['code_tokens']):,} | "
                        f"{int(s['flops']):,} | {fpt:,.0f} | {r['flops']:,} | {100.0 * r['flops'] / CAP:.3f}% | "
                        f"{'OK (<=3e18)' if r['flops'] <= CAP else 'SCOUTING ONLY'} |"
                    )
    lines.append("")

    if (root / "jobs.psv").is_file():
        lines.append("## Kuma job receipts\n\n```text")
        lines.append((root / "jobs.psv").read_text(encoding="utf-8").strip())
        lines.append("```")

    out = "\n".join(lines) + "\n"
    (root / "results.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
