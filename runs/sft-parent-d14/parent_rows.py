"""Select complete catalog code rows before the existing W5 seed wrapper runs."""

import json
import os
from pathlib import Path
import runpy

from tasks import registry
from w20_trainer import SelectedRows, complete_indices, digest


def select_rows(build_task, receipts):
    def build(name, kind="sft"):
        train, val = build_task(name, kind)
        if kind == "sft" and name in ("mbpp", "tinygsm"):
            indices = complete_indices(train, 193)
            receipts[name] = {"rows": len(indices), "of": len(train), "sha256": digest(indices)}
            train = SelectedRows(train, indices)
        return train, val

    return build


if __name__ == "__main__":
    receipts = {}
    original_mixture = registry.build_sft_mixture

    def build_mixture(spec):
        train, val, description = original_mixture(spec)
        path = Path(os.environ["W28_SELECTION"])
        expected = json.loads((path.parent.parent / "preflight.json").read_text())["selection"]
        assert receipts == expected
        path.write_text(json.dumps(receipts, indent=2), encoding="utf-8")
        print(f"W28 complete-row selection: {json.dumps(receipts)}")
        return train, val, description

    registry.build_task = select_rows(registry.build_task, receipts)
    registry.build_sft_mixture = build_mixture
    runpy.run_path(str(Path(os.environ["NANOCHAT_BASE_DIR"]).parent / "shared/w5-trainer.py"), run_name="__main__")
