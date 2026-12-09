"""Course pipeline filters for the three ablation memberships."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path


ARMS = ("markers", "quality", "random")


def document_key(document):
    return sha256(document.encode("utf-8")).digest()


@lru_cache(maxsize=1)
def membership(arm):
    data = (Path(os.environ["W12_SELECTION_DIR"]) / f"{arm}.keys").read_bytes()
    if not data or len(data) % 32:
        raise ValueError(f"Invalid W12 selection membership for {arm}")
    return {data[offset:offset + 32] for offset in range(0, len(data), 32)}


def keep_markers(document, record):
    return document_key(document) in membership("markers")


def keep_quality(document, record):
    return document_key(document) in membership("quality")


def keep_random(document, record):
    return document_key(document) in membership("random")
