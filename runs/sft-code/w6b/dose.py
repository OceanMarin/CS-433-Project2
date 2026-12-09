"""Match pre-packing sl192 assistant-target counts using only built training rows."""

import json
from pathlib import Path
import sys

from sft_code_filter import tokenizer


def count(path):
    tok = tokenizer()
    with path.open(encoding="utf-8") as source:
        targets = [sum(tok.render_conversation(json.loads(line), max_tokens=193)[1][1:]) for line in source]
    return {"rows": len(targets), "targets": sum(targets)}


prior, new = map(Path, sys.argv[1:])
strict = count(prior / "data/sft/magicoder_code/train.jsonl")
broad = count(new / "data/sft/magicoder_broad/train.jsonl")
assert broad["rows"] > strict["rows"]
target = 64 * strict["targets"]
full, remainder = divmod(target, broad["targets"])
epochs = float(full)
planned_targets = full * broad["targets"]
planned_rows = full * broad["rows"]
if remainder:
    tok = tokenizer()
    with (new / "data/sft/magicoder_broad/train.jsonl").open(encoding="utf-8") as source:
        for rows, line in enumerate(source, 1):
            planned_targets += sum(tok.render_conversation(json.loads(line), max_tokens=193)[1][1:])
            if planned_targets >= target:
                break
    # The registry floors fraction times document count. The midpoint selects exactly this many rows.
    epochs += min(1.0, (rows + 0.5) / broad["rows"])
    planned_rows += rows
print(json.dumps({
    "strict": strict, "broad": broad, "strict_64_targets": target,
    "broad_epochs": epochs, "broad_selected_rows": planned_rows, "broad_selected_targets": planned_targets,
}, indent=2))
