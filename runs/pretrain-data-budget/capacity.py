"""Count exact official-tokenizer capacity and reconstruct W2's packed source exposure."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pyarrow.parquet as pq

from nanochat.tokenizer import get_tokenizer

SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
STEPS = 4737
RANKS = 4


@lru_cache(maxsize=1)
def tokenizer():
    return get_tokenizer()


def length_groups(task):
    path, start, stop, unique = task
    reader = pq.ParquetFile(path)
    tok = tokenizer()
    bos = tok.get_bos_token_id()
    results = []
    for group in range(start, stop):
        lengths = []
        texts = reader.read_row_group(group, columns=["text"]).column("text").to_pylist()
        for i in range(0, len(texts), 128):
            lengths.extend(map(len, tok.encode(texts[i:i + 128], prepend=bos, num_threads=1)))
        keys = [sha256(text.encode("utf-8")).digest() for text in texts] if unique else None
        results.append((lengths, keys))
    return results


def count(data, names, workers, replay_dir=None):
    plan = []
    for source, name in enumerate(names):
        for file, path in enumerate(sorted((data / name / "train").glob("*.parquet"))):
            reader = pq.ParquetFile(path)
            groups = reader.num_row_groups
            for start in range(0, groups, 12):
                plan.append((source, file, groups, path, start, min(start + 12, groups)))
    ranks = [open(replay_dir / f"rank-{r}.lengths", "w") for r in range(RANKS)] if replay_dir else []
    totals = {name: {"documents": 0, "bpe_with_bos": 0, "capped_with_bos": 0,
                     "rank_capacity": [0] * RANKS, "rank_capped_capacity": [0] * RANKS} for name in names}
    seen = {name: set() for name in names} if ranks else {}
    try:
        with ProcessPoolExecutor(workers) as pool:
            tasks = [(path, start, stop, bool(ranks)) for _, _, _, path, start, stop in plan]
            for (source, file, groups, _, start, _), results in zip(plan, pool.map(length_groups, tasks)):
                result = totals[names[source]]
                for group, (lengths, keys) in enumerate(results, start):
                    result["documents"] += len(lengths)
                    result["bpe_with_bos"] += sum(lengths)
                    result["capped_with_bos"] += sum(min(n, 1025) for n in lengths)
                    if keys is not None:
                        distinct = seen[names[source]]
                        unique_tokens = result.setdefault("distinct_document_bpe_with_bos", 0)
                        for key, length in zip(keys, lengths):
                            if key not in distinct:
                                distinct.add(key)
                                unique_tokens += length
                        result["distinct_documents"] = len(distinct)
                        result["distinct_document_bpe_with_bos"] = unique_tokens
                    for rank in range(RANKS):
                        local = lengths[rank::RANKS] if groups < RANKS else (
                            lengths if rank == group % RANKS else [])
                        result["rank_capacity"][rank] += sum(local)
                        result["rank_capped_capacity"][rank] += sum(min(n, 1025) for n in local)
                        if ranks:
                            for i in range(0, len(local), 128):
                                batch = local[i:i + 128]
                                line = " ".join(map(str, (source, file, group, len(batch), *batch)))
                                ranks[rank].write(line + "\n")
    finally:
        for handle in ranks:
            handle.close()
    for name, result in totals.items():
        manifest = json.loads((data / name / "manifest.json").read_text())
        assert result["documents"] == manifest["counts"]["train"]
        assert result["bpe_with_bos"] == sum(result["rank_capacity"])
        result["fingerprint"] = manifest["fingerprint"]
    return totals


def replay_lengths(inputs, executable, names):
    states_by_rank = []
    for path in inputs:
        with path.open("rb") as inp:
            lines = subprocess.check_output([executable], stdin=inp, text=True).splitlines()
        states = {}
        for offset, line in enumerate(lines):
            rows, fetched, targets, repeated, epoch, file, group = map(int, line.split())
            states.setdefault(rows, {})[names[offset % len(names)]] = {
                "fetched_with_bos": fetched, "packed_targets": targets,
                "targets_from_repeat_epochs": repeated, "epoch": epoch, "pq_idx": file, "rg_idx": group,
            }
        for rows, state in states.items():
            assert sum(entry["packed_targets"] for entry in state.values()) == rows * 1024
        states_by_rank.append(states)
    return states_by_rank


def replay(root, data, workers):
    audit = root / "audit"
    audit.mkdir(exist_ok=True)
    totals = count(data, SOURCES, workers, audit)
    paths = [audit / f"rank-{r}.lengths" for r in range(RANKS)]
    states_by_rank = replay_lengths(paths, audit / "replay", SOURCES)
    for step in (1000, 2000, 3000, 4000, STEPS):
        meta = json.loads((audit / f"meta_{step:06d}.json").read_text())
        stage, = meta["compute_ledger"]["stages"]
        assert stage["tokens"] == step * 512 * 1024
        assert stage["data"]["pretrain"] == {name: entry["fingerprint"] for name, entry in totals.items()}
        saved = meta["dataloader_state_dict"]
        replayed = states_by_rank[0][step * 128 + 32]
        for name, entry in replayed.items():
            assert entry["fetched_with_bos"] == saved["tokens"][name], (step, name, entry, saved)
            assert {k: entry[k] for k in ("epoch", "pq_idx", "rg_idx")} == saved["sources"][name]
    return {"capacity": totals, "rank_replay": states_by_rank, "final_trained_rows_per_rank": STEPS * 128,
            "checkpoint_validation_steps": [1000, 2000, 3000, 4000, STEPS]}


def project(root, data, workers):
    variants = ("finemath_w24_fresh", "codeparrot_w24_fresh", "finemath_w24_quality")
    audit = root / "audit"
    lengths = audit / "variants"
    lengths.mkdir(exist_ok=True)
    capacity = count(data, variants, workers, lengths)
    plan = {"fresh": (SOURCES[0], *variants[:2]), "quality": (SOURCES[0], variants[2], SOURCES[2])}
    results = {}
    for arm, sources in plan.items():
        inputs = []
        for rank in range(RANKS):
            output = audit / f"{arm}-rank-{rank}.lengths"
            inputs.append(output)
            with output.open("w") as destination:
                for position, source in enumerate(sources):
                    if source in SOURCES:
                        directory, index = audit, SOURCES.index(source)
                    else:
                        directory, index = lengths, variants.index(source)
                    with (directory / f"rank-{rank}.lengths").open() as rows:
                        for row in rows:
                            first, rest = row.split(" ", 1)
                            if int(first) == index:
                                destination.write(f"{position} {rest}")
        states = replay_lengths(inputs, audit / "replay", sources)
        results[arm] = [rank[STEPS * 128] for rank in states]
    return {"capacity": capacity, "projections": results,
            "positions": STEPS * 512 * 1024}


if __name__ == "__main__":
    root, data, workers, *action = sys.argv[1:]
    run = project if action == ["project"] else replay
    print(json.dumps(run(Path(root), Path(data), int(workers)), indent=2))
