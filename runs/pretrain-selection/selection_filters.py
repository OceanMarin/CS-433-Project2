"""Select whole catalog documents using the membership sets produced by select.py."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path


def document_key(document):
    return sha256(document.encode("utf-8")).digest()


@lru_cache(maxsize=2)
def membership(arm):
    path = Path(os.environ["W10_SELECTION_DIR"]) / f"{arm}.keys"
    data = path.read_bytes()
    if not data or len(data) % 32:
        raise ValueError(f"Invalid selection membership file: {path}")
    return {data[i:i + 32] for i in range(0, len(data), 32)}


def keep_rule(document, record):
    return document_key(document) in membership("rule")


def keep_model(document, record):
    return document_key(document) in membership("model")
