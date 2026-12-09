"""Install W36 boundary isolation and preflight-verified complete rows."""

import json
import os
from pathlib import Path
import runpy
import sys

from boundaries import install
from nanochat.tokenizer import get_tokenizer
from tasks import registry
from tasks.common import Task


class CompleteRows(Task):
    def __init__(self, task, indices):
        super().__init__()
        self.task = task
        self.indices = indices

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.indices)

    def get_example(self, index):
        return self.task[self.indices[index]]


if __name__ == "__main__":
    root = Path(os.environ["W38_ROOT"])
    seq = int(os.environ["W38_PARENT_SEQUENCE"])
    indices = json.loads((root / "selection" / f"{seq}.json").read_text())
    build = registry.build_task

    def build_task(name, kind="sft"):
        train, val = build(name, kind)
        if kind == "sft":
            train = CompleteRows(train, indices[name])
        return train, val

    registry.build_task = build_task
    install(get_tokenizer().get_bos_token_id())
    wrapper = root / "shared" / "w5-trainer.py"
    sys.argv[0] = str(wrapper)
    runpy.run_path(str(wrapper), run_name="__main__")
