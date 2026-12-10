"""Rebuild W38's complete-conversation view from the prepared catalog rows."""

import hashlib
import json
import runpy
import sys

from boundaries import install
from nanochat.tokenizer import get_tokenizer
from parent_rows import CompleteRows
from tasks import registry


def main():
    tokenizer = get_tokenizer()
    bos = tokenizer.get_bos_token_id()
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    source_task = registry.build_task

    def build_task(name, kind="sft"):
        train, val = source_task(name, kind)
        if kind != "sft":
            return train, val
        indices = []
        for index in range(len(train)):
            ids, mask = tokenizer.render_conversation(train[index], max_tokens=1026)
            assert ids[0] == bos and bos not in ids[1:]
            if len(ids) <= 513 and ids[-1] == assistant_end:
                assert any(mask)
                indices.append(index)
        digest = hashlib.sha256(json.dumps(indices).encode()).hexdigest()
        print(f"{name}: selected {len(indices)}/{len(train)} complete rows; indices SHA-256 {digest}")
        return CompleteRows(train, indices), val

    registry.build_task = build_task
    install(bos)
    sys.argv[0] = "scripts/chat_sft.py"
    runpy.run_module("scripts.chat_sft", run_name="__main__")


if __name__ == "__main__":
    main()
