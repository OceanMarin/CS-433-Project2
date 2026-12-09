"""Filter Magicoder by function and rendered length without altering any catalog text."""

import ast
import re

from sft_code_filter import tokenizer


PYTHON_BLOCK = re.compile(r"^```(?:python|py)?[ \t]*\n(.*?)^```[ \t]*$", re.I | re.M | re.S)


def function_block(text):
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in body)


def python_function(document, record):
    response = document["messages"][-1]["content"]
    blocks = PYTHON_BLOCK.findall(response)
    if not any(function_block(block.strip()) for block in blocks or [response]):
        return False
    ids, mask = tokenizer().render_conversation(document, max_tokens=386)
    return len(ids) <= 385 and (len(ids) <= 193 or sum(mask[1:193]) >= 16)
