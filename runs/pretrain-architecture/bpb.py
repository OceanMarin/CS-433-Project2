"""Run the frozen W10b holdout probe against the planned W35 checkpoint."""

from pathlib import Path
import sys

from verify import read

model_spec, output, root_arg, phase = sys.argv[1:]
root = Path(root_arg)
arm = model_spec.split(":")[1]
step = read(root / "preflight.json")["arms"][arm][f"{phase}_steps"]
original = root / "shared/bpb.py"
source = original.read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
anchor = "== (4737, 14, 1024)"
assert source.count(anchor) == 1
scope = {}
exec(compile(source.replace(anchor, f"== ({step}, 14, 1024)"), str(original), "exec"), scope)
scope["main"](model_spec, output)
