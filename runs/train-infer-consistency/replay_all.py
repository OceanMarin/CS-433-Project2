"""Replay every distinct catalog call through the unchanged solver and engine."""

from collections import Counter
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from audit import operation, records, replay
from calculator import result_text, tool_pairs
from nanochat import engine
from nanochat.tokenizer import get_tokenizer


def main(root):
    tokenizer = get_tokenizer()
    expressions = {}
    occurrences = Counter()
    exposures = Counter()
    retained = Counter()
    sources = sorted((root / "nanochat/data/sft").glob("gsm8k/*.jsonl"))
    for path in sources:
        for row in records(path):
            pairs = list(tool_pairs(row))
            for expression, stored in pairs:
                if expression not in expressions:
                    expressions[expression] = result_text(tokenizer, expression)
                occurrences[path.stem] += 1
            if path.stem == "train":
                kinds = Counter(operation(expression) for expression, _ in pairs)
                exposures.update(kinds)
                if all(expressions[expr] == stored for expr, stored in pairs):
                    retained.update(kinds)
    calls = list(expressions.items())
    replayed = sum(replay(tokenizer, calls[i:i + 64]) for i in range(0, len(calls), 64))
    started = time.monotonic()
    with patch.object(engine, "eval", side_effect=lambda *args: time.sleep(4), create=True):
        assert replay(tokenizer, [("1+1", None)]) == 1
    elapsed = time.monotonic() - started
    assert 2.9 <= elapsed < 4
    print(json.dumps({"replayed_unique_calls": replayed, "catalog_occurrences": occurrences,
                      "retained_calls_by_operation": retained, "original_calls_by_operation": exposures,
                      "injected_timeout_elapsed_s": elapsed}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
