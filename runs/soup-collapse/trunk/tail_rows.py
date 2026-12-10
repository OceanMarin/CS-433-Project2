"""Exclude the frozen TinyGSM canary identities from tail training."""

import json
import os
from pathlib import Path
import runpy

from parent_rows import CompleteRows
from tasks import registry

root = Path(os.environ["W38_ROOT"])
holdout = set(json.loads((root / "panel.json").read_text())["excluded"])
build = registry.build_task


def build_task(name, kind="sft"):
    train, val = build(name, kind)
    if name == "tinygsm" and kind == "sft":
        train = CompleteRows(train, [i for i in range(len(train)) if i not in holdout])
    return train, val


registry.build_task = build_task
runpy.run_path(str(root / "shared/w5-trainer.py"), run_name="__main__")
