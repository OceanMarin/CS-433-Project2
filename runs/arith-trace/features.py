"""Shared, evaluation-only parsing for rendered token streams and arithmetic expressions."""

import ast
from decimal import Decimal, InvalidOperation
import re

MARKERS = ("python_start", "python_end", "output_start", "output_end")
FINAL = re.compile(r"####\s*([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))")
NUMBER = re.compile(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")


def number(value):
    if value is None:
        return None
    try:
        result = Decimal(str(value).strip().replace(",", ""))
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def final_marked(text):
    matches = FINAL.findall(text)
    return number(matches[-1]) if matches else None


def expression(text):
    """Represent only arithmetic syntax. No expression is executed here."""
    try:
        node = ast.parse(text.replace(",", "").strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return number(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            child = visit(node.operand)
            if isinstance(child, Decimal):
                return -child if isinstance(node.op, ast.USub) else child
            if child is not None:
                return type(node.op).__name__, child
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)):
            left, right = visit(node.left), visit(node.right)
            if left is not None and right is not None:
                return type(node.op).__name__, left, right
        return None

    return visit(node)


def literals(tree):
    if isinstance(tree, Decimal):
        return [tree]
    if tree is None:
        return []
    return [value for child in tree[1:] for value in literals(child)]


def operations(tree):
    if not isinstance(tree, tuple):
        return []
    return [tree[0]] + [op for child in tree[1:] for op in operations(child)]


def canonical(tree, swap_subtraction=False):
    if not isinstance(tree, tuple):
        return tree
    op, *children = tree
    values = tuple(canonical(child, swap_subtraction) for child in children)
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
        parts = []
        start = 0
        for i, token in enumerate(ids):
            if token not in self.special:
                continue
            if i > start:
                parts.append(("text", self.decode(ids[start:i]), i - 1))
            parts.append((self.special[token], "", i))
            start = i + 1
        if start < len(ids):
            parts.append(("text", self.decode(ids[start:]), len(ids) - 1))
        return parts

    def response(self, ids, calculator_returns=None, forced_positions=None):
        """Extract ordered assistant text and tool spans, including incomplete attempts."""
        calls = []
        prose = []
        block = None
        text = []
        prior_text_end = 0
        observed = {} if calculator_returns is None else dict(calculator_returns)
        forced = None if forced_positions is None else set(forced_positions)
        for kind, fragment, pos in self.segments(ids):
            if kind == "python_start":
                calls.append({"expression": "", "closed": False, "returned": None, "forced_output": None,
                              "text_before_call": "".join(prose[prior_text_end:])})
                prior_text_end = len(prose)
                block, text = "python", []
            elif kind == "output_start":
                block = "output" if calls and (forced is None or pos in forced) else "other"
                text = []
                if block == "output":
                    calls[-1]["forced_output"] = ""
            elif kind == "python_end" and block == "python":
                calls[-1].update(expression="".join(text), closed=True)
                if calculator_returns is not None:
                    calls[-1]["returned"] = observed.get(pos)
                block = None
            elif kind == "output_end" and block in ("output", "other"):
                if block == "output":
                    calls[-1]["forced_output"] = "".join(text)
                    if calculator_returns is None:
                        calls[-1]["returned"] = "".join(text)
                block = None
            elif kind == "text":
                if block is None:
                    prose.append(fragment)
                else:
                    text.append(fragment)
                    if block == "python":
                        calls[-1]["expression"] = "".join(text)
                    if block == "output":
                        calls[-1]["forced_output"] = "".join(text)
        return calls, "".join(prose), "".join(prose[prior_text_end:])
