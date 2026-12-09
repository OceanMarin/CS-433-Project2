"""Keep W5's 150-update LR schedule, stop at 100, and count consumed targets."""

from collections import Counter
from pathlib import Path
import runpy
import sys

from tasks import registry
from tasks.common import Task


class TaggedTrainRows(Task):
    def __init__(self, source, task):
        super().__init__()
        self.source = source
        self.task = task

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.task)

    def get_example(self, index):
        return {**self.task[index], "_combo_source": self.source}


def adapted_source(path):
    source = path.read_text(encoding="utf-8")
    changes = {
        'args = parser.parse_args()': (
            'parser.add_argument("--stop-after", type=int, required=True)\n'
            'args = parser.parse_args()\n'
            'assert 0 < args.stop_after <= args.num_iterations'
        ),
        'last_step = False #': 'tail_targets = Counter()\nbatch_targets = Counter()\nlast_step = False #',
        '    global last_step, approx_progress, current_epoch': (
            '    global last_step, approx_progress, current_epoch, batch_targets'
        ),
        'conv_buffer.append((ids, mask))': 'conv_buffer.append((ids, mask, conversation.get("_combo_source")))',
        '    while True:\n        rows = []': '    while True:\n        packed_targets = Counter()\n        rows = []',
        'for i, (conv, _) in enumerate(conv_buffer):': 'for i, (conv, _, _) in enumerate(conv_buffer):',
        'conv, conv_mask = conv_buffer.pop(best_idx)': (
            'conv, conv_mask, source_name = conv_buffer.pop(best_idx)\n'
            '                    if split == "train":\n'
            '                        packed_targets[source_name] += sum(conv_mask[1:])'
        ),
        '        yield inputs, targets': (
            '        if split == "train":\n'
            '            batch_targets = packed_targets\n'
            '        yield inputs, targets'
        ),
        'while True:\n    flops_so_far': (
            'while True:\n    if step == args.stop_after:\n'
            '        last_step = True\n    flops_so_far'
        ),
        '                "user_config": user_config,': (
            '                "user_config": user_config,\n'
            '                "consumed_assistant_targets": dict(tail_targets),'
        ),
        '        loss = model(x, y)': '        tail_targets.update(batch_targets)\n        loss = model(x, y)',
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise ValueError(f"Expected one trainer anchor {old!r}")
        source = source.replace(old, new)
    return compile(source, str(path), "exec")


def main():
    source = Path("scripts/chat_sft.py")
    compiled = adapted_source(source)
    w5_path = Path(sys.argv.pop(1))
    original_build = registry.build_task
    original_run = runpy.run_module

    def build_task(name, kind="sft"):
        train, val = original_build(name, kind)
        return TaggedTrainRows(name, train), val

    def run_module(name, *args, **kwargs):
        if name == "scripts.chat_sft":
            globals_for_trainer = {"__name__": "__main__", "__file__": str(source), "Counter": Counter}
            exec(compiled, globals_for_trainer)
            return globals_for_trainer
        return original_run(name, *args, **kwargs)

    registry.build_task = build_task
    runpy.run_module = run_module
    runpy.run_path(str(w5_path), run_name="__main__")


if __name__ == "__main__":
    main()
