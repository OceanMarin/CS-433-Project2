"""W20 seeded trainer with a selection over the frozen built train split."""

import json
from pathlib import Path
import runpy
import os

from calculator import parity_row
from nanochat.tokenizer import get_tokenizer
from tasks import registry


def selection(task):
    tokenizer = get_tokenizer()
    return [i for i in range(len(task)) if parity_row(task[i], tokenizer)]


if __name__ == "__main__":
    path = Path(__file__).with_name("w20-trainer.py")
    adapter = runpy.run_path(str(path))
    original = registry.build_task
    receipt = {}

    def build_task(name, kind="sft"):
        train, val = original(name, kind)
        if kind != "sft" or name != "gsm8k":
            return train, val
        indices = selection(train)
        assert 0 < len(indices) < len(train)
        receipt.update(rows=len(indices), original=len(train), sha256=adapter["digest"](indices))
        Path(os.environ["W36_SELECTION"]).write_text(json.dumps(receipt) + "\n", encoding="utf-8")
        return adapter["SelectedRows"](train, indices), val

    registry.build_task = build_task
    adapter["main"]()
