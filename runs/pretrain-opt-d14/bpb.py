"""Reuse the four-rank W10b held-out probe with the W19 checkpoint shape."""

import json
from pathlib import Path
import sys


if __name__ == "__main__":
    model_spec, output, plan_path = sys.argv[1:]
    arm = model_spec.split(":")[1]
    plan = json.loads(Path(plan_path).read_text())["arms"][arm.split("-")[0]]
    original = Path(plan_path).parent / "shared/bpb.py"
    source = original.read_text().split('if __name__ == "__main__":')[0]
    assertion = '== (4737, 14, 1024)'
    assert source.count(assertion) == 1
    expected = (plan["steps"], plan["model_config"]["n_layer"], 1024)
    scope = {}
    exec(compile(source.replace(assertion, f"== {expected!r}"), str(original), "exec"), scope)
    scope["main"](model_spec, output)
