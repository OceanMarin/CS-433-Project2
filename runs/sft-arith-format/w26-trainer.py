"""Append the frozen W26 index selection before W20 applies seed ordering."""

import json
import os
from pathlib import Path
import sys

from tasks import registry
from tasks.common import TaskMixture
from w20_trainer import SelectedRows, digest, main


def selected_mixture(spec, selection, build):
    train, val, description = build(spec)
    if selection is None:
        return train, val, description
    source = selection["source"]
    task, _ = registry.build_task(source)
    indices = selection["indices"]
    assert selection["sha256"] == digest(indices) and max(indices) < len(task)
    full, remainder = divmod(selection["added_rows"], len(indices))
    selected = SelectedRows(task, indices, selection["tag"])
    extras = [selected] * full
    if remainder:
        extras.append(SelectedRows(task, indices[:remainder], selection["tag"]))
    description += f", {selection['tag']} ({len(indices)} unique, {selection['added_rows']} added, {selection['sha256']})"
    return TaskMixture(list(train.tasks) + extras), val, description


if __name__ == "__main__":
    arm = sys.argv.pop(1)
    preflight = json.loads(Path(os.environ["W26_PLAN"]).read_text())
    original_build = registry.build_sft_mixture
    selection = preflight["arms"][arm]["selection"]

    def build_mixture(spec):
        assert spec == preflight["arms"][arm]["mixture"]
        return selected_mixture(spec, selection, original_build)

    registry.build_sft_mixture = build_mixture
    main()
