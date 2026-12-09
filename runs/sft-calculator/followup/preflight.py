"""Audit target share before any training and prove parent checkpoint ancestry."""

import json
from pathlib import Path
import sys

from nanochat.datapipe import fingerprints
from nanochat.tokenizer import get_tokenizer
from tasks.registry import build_task


def main():
    root = Path(sys.argv[1])
    original = Path(sys.argv[2])
    preflight = json.loads((original / "preflight.json").read_text())
    cost = preflight["cost_per_update"] * 1071
    assert cost <= 1.69e17 and preflight["base"]["train_flops"] + cost <= 3e18
    for seed, ledger in preflight["controls"].items():
        path = root / f"nanochat/chatsft_checkpoints/seed-{seed}/meta_000871.json"
        assert json.loads(path.read_text())["compute_ledger"] == ledger
    sources = ("gsm8k", "mbpp", "tinygsm")
    observed = fingerprints(sources, "sft")
    assert all(preflight["source_fingerprints"][source] == observed[source] for source in sources)

    tokenizer = get_tokenizer()
    targets = {}
    for source, stop in (("gsm8k", None), ("mbpp", None), ("tinygsm", (24000, 51000))):
        task, _ = build_task(source)
        marks = stop or (len(task),)
        running = 0
        targets[source] = {}
        for i in range(max(marks)):
            _, mask = tokenizer.render_conversation(task[i], max_tokens=193)
            running += sum(mask[1:])
            if i + 1 in marks:
                targets[source][i + 1] = running
    assert len(task) == 300000
    baseline = sum(targets["gsm8k"].values()) * 16 + sum(targets["mbpp"].values()) * 8
    shares = {rows: count / (baseline + count) for rows, count in targets["tinygsm"].items()}
    assert all(0.20 <= share <= 0.40 for share in shares.values()), shares
    print(json.dumps({"targets": targets, "tinygsm_share": shares, "max_sft_flops": cost}, indent=2))


if __name__ == "__main__":
    main()
