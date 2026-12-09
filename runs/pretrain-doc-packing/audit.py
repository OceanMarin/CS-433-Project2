"""Aggregate W29's replay and cross-check its cursors and counts against W24."""

from collections import Counter
import json
from pathlib import Path
import sys


SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
FIELDS = (
    "fetched_with_bos", "packed_targets", "targets_from_repeat_epochs", "epoch",
    "pq_idx", "rg_idx", "documents", "cropped_documents", "oversize_cropped_documents",
    "popped_tokens", "tokens_in_cropped_documents", "discarded_tokens",
    "targets_in_cropped_documents", "targets_in_oversize_documents", "causal_pairs", "cross_pairs",
)
ATTENTION = ("cross_pairs", "multi_doc_rows", "boundary_targets")


def audit(directory, reference):
    code_lengths = Counter()
    totals = {name: Counter() for name in SOURCES}
    attention = Counter()
    per_rank = []
    final_rows = reference["final_trained_rows_per_rank"]
    for rank, checks in enumerate(reference["rank_replay"]):
        states = {row: {} for row in checks}
        rank_attention = {}
        rank_code = Counter()
        for line in (directory / f"rank-{rank}.txt").read_text().splitlines():
            kind, *values = line.split()
            length_or_rows, *numbers = map(int, values)
            if kind == "length":
                count, = numbers
                code_lengths[length_or_rows] += count
                rank_code[length_or_rows] += count
            elif kind == "attention":
                rank_attention[length_or_rows] = dict(zip(ATTENTION, numbers, strict=True))
            else:
                assert kind == "source"
                state = states[str(length_or_rows)]
                state[SOURCES[len(state)]] = dict(zip(FIELDS, numbers, strict=True))
        rank_capacity = reference["capacity"][SOURCES[2]]["rank_capacity"][rank]
        assert sum(length * count for length, count in rank_code.items()) == rank_capacity
        for rows, sources in checks.items():
            for name, fields in sources.items():
                assert {key: states[rows][name][key] for key in fields} == fields
        final = states[str(final_rows)]
        for name, fields in final.items():
            totals[name].update({key: value for key, value in fields.items()
                                 if key not in {"epoch", "pq_idx", "rg_idx"}})
        attention.update(rank_attention[final_rows])
        per_rank.append({"rank": rank, "sources": final, **rank_attention[final_rows]})

    files = sum(code_lengths.values())
    code_pool = reference["capacity"][SOURCES[2]]
    assert files == code_pool["documents"]
    assert sum(count * min(length, 1025) for length, count in code_lengths.items()) == code_pool["capped_with_bos"]
    rows = final_rows * len(per_rank)
    assert sum(source["packed_targets"] for source in totals.values()) == 1024 * rows
    pairs = rows * 1024 * 1025 // 2
    assert sum(source["causal_pairs"] for source in totals.values()) == pairs
    assert sum(source["cross_pairs"] for source in totals.values()) == attention["cross_pairs"]
    percentiles = {}
    cumulative = 0
    for length, count in sorted(code_lengths.items()):
        cumulative += count
        for p in (10, 25, 50, 75, 90, 95, 99):
            if 100 * cumulative >= p * files:
                percentiles.setdefault(p, length - 1)
    return {
        "rows": rows,
        "causal_pairs_including_self": pairs,
        "attention": attention,
        "sources": totals,
        "codeparrot": {
            "documents": files,
            "tokens_with_bos": code_pool["bpe_with_bos"],
            "percentiles_file_tokens_excluding_bos": percentiles,
            "max_file_tokens_excluding_bos": max(code_lengths) - 1,
            "bins_file_tokens_excluding_bos": {
                f"{lo}-{hi}": sum(count for length, count in code_lengths.items() if lo <= length - 1 <= hi)
                for lo, hi in ((0, 256), (257, 512), (513, 1023), (1024, 1024),
                               (1025, 2048), (2049, 4096), (4097, 8192),
                               (8193, max(code_lengths) - 1))
            },
            "tokens_with_bos_in_files_over_1024": sum(count * length for length, count in code_lengths.items()
                                                      if length > 1025),
        },
        "matched_w24_replay_states": sum(map(len, reference["rank_replay"])),
        "per_rank": per_rank,
    }


if __name__ == "__main__":
    directory, reference = map(Path, sys.argv[1:])
    print(json.dumps(audit(directory, json.loads(reference.read_text())), indent=2))
