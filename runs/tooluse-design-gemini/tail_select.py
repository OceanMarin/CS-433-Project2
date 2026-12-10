"""Select unchanged 1-2-call answer-consistent GSM8K rows and inject into tail mixture."""

from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys

from nanochat.tokenizer import get_tokenizer
from tasks import registry
from tasks.common import Task, TaskMixture
from tasks.gsm8k import extract_answer


NUMBER = re.compile(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")


def parse_decimal(text):
    if text is None:
        return None
    stripped = text.strip().replace(",", "")
    if not NUMBER.fullmatch(stripped):
        return None
    try:
        val = Decimal(stripped)
    except InvalidOperation:
        return None
    return val if val.is_finite() else None


def select_gsm8k_short12(task, tokenizer, max_tokens=257):
    """Select unchanged GSM8K train rows with 1-2 calls, valid final return match, fitting in max_tokens."""
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    indices = []
    for index in range(len(task)):
        row = task[index]
        content = row["messages"][-1]["content"]
        if not isinstance(content, list):
            continue
        calls = [
            (part["text"], parse_decimal(result["text"]))
            for part, result in zip(content, content[1:])
            if part["type"] == "python" and result["type"] == "python_output"
        ]
        n_calls = sum(part["type"] == "python" for part in content)
        if not (1 <= n_calls <= 2) or len(calls) != n_calls:
            continue
        final_text = "\n".join(part["text"] for part in content if part["type"] == "text")
        final = parse_decimal(extract_answer(final_text))
        if final is None or calls[-1][1] is None or final != calls[-1][1]:
            continue
        ids, _ = tokenizer.render_conversation(row, max_tokens=max_tokens)
        if ids[-1] == assistant_end:
            indices.append(index)
    return indices


def indices_digest(indices):
    return hashlib.sha256(json.dumps(indices).encode()).hexdigest()


class SelectedTaggedRows(Task):
    def __init__(self, task, indices, tag):
        super().__init__()
        self.task = task
        self.indices = indices
        self.tag = tag

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.indices)

    def get_example(self, index):
        return {**self.task[self.indices[index]], "_combo_source": self.tag}


def build_tail_mixture_with_selection(spec, selection, original_build):
    train, val, description = original_build(spec)
    if not selection:
        return train, val, description
    source = selection["source"]
    task, _ = registry.build_task(source)
    indices = selection["indices"]
    assert selection["sha256"] == indices_digest(indices) and max(indices) < len(task)
    selected = SelectedTaggedRows(task, indices, selection["tag"])
    extras = [selected] * selection["repeats"]
    description += f", {selection['tag']} x{selection['repeats']} ({len(indices):,} rows, {selection['sha256'][:12]})"
    return TaskMixture(list(train.tasks) + extras), val, description


if __name__ == "__main__":
    root = Path(os.environ["W46_ROOT"])
    arm = os.environ["W46_ARM"]
    plan = json.loads((root / "preflight.json").read_text(encoding="utf-8"))
    selection = plan["arms"][arm].get("tail_selection")
    original_build = registry.build_sft_mixture

    def build_mixture(spec):
        assert spec == plan["arms"][arm]["tail_mix"]
        return build_tail_mixture_with_selection(spec, selection, original_build)

    registry.build_sft_mixture = build_mixture
    wrapper = root / "shared" / "w5-trainer.py"
    sys.argv[0] = str(wrapper)
    runpy.run_path(str(wrapper), run_name="__main__")
