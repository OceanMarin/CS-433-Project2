"""Select Magicoder rows whose Python answer is visible at the sl192 cutoff."""

import ast
from functools import lru_cache
import re

from nanochat.tokenizer import get_tokenizer


@lru_cache(maxsize=1)
def tokenizer():
    return get_tokenizer()


PYTHON_BLOCK = re.compile(r"\A```(?:python|py)?[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S | re.I)


def visible_python(document, record):
    response = document["messages"][-1]["content"]
    fenced = PYTHON_BLOCK.match(response)
    code = fenced[1].strip() if fenced else response
    try:
        body = ast.parse(code).body
    except (SyntaxError, ValueError):
        return False
    if not any(isinstance(node, ast.FunctionDef) for node in body):
        return False

    tok = tokenizer()
    ids, mask = tok.render_conversation(document, max_tokens=193)
    end = tok.encode_special("<|assistant_end|>")
    visible = tok.decode([i for i, supervised in zip(ids, mask) if supervised and i != end])
    if fenced:
        if visible.startswith(fenced[0]):
            return True
        visible = visible[fenced.start(1):]
    elif visible == response:
        return True
    return len(tok.encode(visible)) >= 32
