"""Deterministic rule-based catalog SFT filters for W60b (`runs/mbpp-tails/`).

Used only via `scripts.prepare_data --config runs/mbpp-tails/data-config.json`
with `data_flops = 0` and zero access to `data/val`.
"""

import ast
from functools import lru_cache
import re
import sys

from nanochat.tokenizer import get_tokenizer

_CODE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
_STDLIB = sys.stdlib_module_names


@lru_cache(maxsize=1)
def _tok():
    tok = get_tokenizer()
    return tok, tok.encode_special("<|assistant_end|>")


def fit_384(doc, record=None):
    """Keep complete conversations that fit in a 384-token SFT window (`<= 385` IDs incl. BOS)."""
    tok, end = _tok()
    ids, _ = tok.render_conversation(doc, max_tokens=386)
    return len(ids) <= 385 and ids[-1] == end


def magicoder_short(doc, record=None):
    """Keep concise single-function stdlib Python solutions with >= 1 arg and explicit non-None return."""
    msgs = doc.get("messages") or []
    if len(msgs) < 2:
        return False
    asst_txt = msgs[-1].get("content", "")
    blocks = _CODE_RE.findall(asst_txt)
    if len(blocks) != 1:
        return False
    code = blocks[0].strip()
    if not code or len(_CODE_RE.sub("", asst_txt).strip()) > 400:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1:
        return False
    if not all(isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in tree.body):
        return False
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] not in _STDLIB for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if not node.module or node.module.split(".")[0] not in _STDLIB:
                return False
    fn = funcs[0]
    n_args = len(fn.args.posonlyargs) + len(fn.args.args) + len(fn.args.kwonlyargs)
    if n_args < 1:
        return False
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)):
        return False
    tok, end = _tok()
    ids, _ = tok.render_conversation(doc, max_tokens=258)
    return len(ids) <= 257 and ids[-1] == end
