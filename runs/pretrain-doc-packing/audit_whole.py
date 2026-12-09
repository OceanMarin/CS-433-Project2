"""Run the actual W29b training loader on the frozen rank-sharded corpus on CPU."""

import hashlib
import json
import os
from pathlib import Path
import sys

from nanochat.datapipe import fingerprints
from nanochat.tokenizer import get_tokenizer
from whole_pack import WIDTH, packed_batches, reference_quotas, row_plan


def main(rank, rows, output):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="4")
    full = reference_quotas(rank)
    reference = json.loads(Path(os.environ["W29_W24_REFERENCE"]).read_text())["capacity"]
    source_ids = fingerprints(full, "pretrain")
    assert source_ids == {name: reference[name]["fingerprint"] for name in full}
    full_total = sum(full.values())
    full_counts = dict.fromkeys(full, 0)
    for row in row_plan(full):
        assert sum(count for _, count in row) == WIDTH
        for index, (name, count) in enumerate(row):
            assert count + (index == 0) >= 2
            full_counts[name] += count
    assert full_counts == full
    total = WIDTH * rows
    quotas = {}
    cut = previous = 0
    for name, count in full.items():
        cut += count
        cumulative = round(total * cut / full_total)
        quotas[name] = cumulative - previous
        previous = cumulative
    tokenizer = get_tokenizer()
    bos = tokenizer.get_bos_token_id()
    mix = [(name, count / total) for name, count in quotas.items()]
    digest = hashlib.sha256()
    body = padding = 0
    batches = rows // 32
    for index, (x, y, state) in enumerate(packed_batches(tokenizer, 32, WIDTH, mix, quotas, "cpu"), 1):
        if index > batches:
            break
        assert (x[:, 0] == bos).all() and (x[:, 1:] == y[:, :-1]).all()
        body += (y != bos).sum().item()
        padding += (y < 0).sum().item()
        digest.update(y.numpy().tobytes())
    assert padding == 0
    assert body == sum(source["body_targets"] for source in state["packing"].values())
    state.update(rank=rank, rows=rows, padded_targets=padding, source_fingerprints=source_ids,
                 ordered_target_sha256=digest.hexdigest())
    Path(output).write_text(json.dumps(state, indent=2) + "\n")


def merge(directory):
    directory = Path(directory)
    ranks = [json.loads((directory / f"whole-rank-{rank}.json").read_text()) for rank in range(4)]
    assert [entry["rank"] for entry in ranks] == list(range(4))
    (directory / "packing-audit.json").write_text(json.dumps({"ranks": ranks}, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2])
    else:
        rank, rows, output = sys.argv[1:]
        main(int(rank), int(rows), output)
