"""Count selected documents that share any normalized 13-word validation span."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq


WORDS = re.compile(r"[a-z0-9]+")
WIDTH = 13


def setup(index):
    global INDEX
    INDEX = index


def scan(path):
    records = matches = 0
    items = Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
        records += batch.num_rows
        for document in batch.column(0).to_pylist():
            words = WORDS.findall(document.lower())
            hits = set()
            for i in range(len(words) - WIDTH + 1):
                continuations = INDEX.get(words[i])
                if continuations:
                    hits.update(continuations.get(tuple(words[i + 1:i + WIDTH]), ()))
            matches += bool(hits)
            items.update(hits)
    return path.parent.name, records, matches, items


def main(source, suite_dir, output, workers):
    from tasks.eval_suite import load_suite

    items = load_suite(suite_dir)
    assert len(items) == len({item["id"] for item in items}) == 638
    index = defaultdict(lambda: defaultdict(set))
    eligible = Counter()
    for item in items:
        words = WORDS.findall((item.get("prompt") or item["question"]).lower())
        if len(words) >= WIDTH:
            eligible[item["subset"]] += 1
        for i in range(len(words) - WIDTH + 1):
            index[words[i]][tuple(words[i + 1:i + WIDTH])].add(item["id"])
    index = {word: dict(continuations) for word, continuations in index.items()}
    split_stats = {split: {"documents_scanned": 0, "matching_documents": 0, "hits_by_item": Counter()}
                   for split in ("train", "val")}
    paths = sorted(source.glob("*/*.parquet"))
    with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=(index,)) as pool:
        for split, records, matches, item_hits in pool.map(scan, paths):
            stats = split_stats[split]
            stats["documents_scanned"] += records
            stats["matching_documents"] += matches
            stats["hits_by_item"].update(item_hits)
    manifest = json.loads((source / "manifest.json").read_text())
    assert all(row["documents_scanned"] == manifest["counts"][split] for split, row in split_stats.items())
    result = {"validation_items": len(items), "items_with_13_words_by_subset": eligible,
              "unique_validation_13grams": sum(len(v) for v in index.values()),
              "suite_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(suite_dir.glob("*.jsonl"))},
              "fingerprint": manifest["fingerprint"], "course_removed": manifest["counts"]["contaminated"],
              "splits": split_stats}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    source, suite, output, workers = sys.argv[1:]
    main(Path(source), Path(suite), Path(output), int(workers))
