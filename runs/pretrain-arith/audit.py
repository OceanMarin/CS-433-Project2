"""Measure selected token capacity and independently check the released validation overlap."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
from pathlib import Path
import sys

from arith_selection import CANDIDATES, arithmetic, blocked, disclosed_generation, key, membership
from scripts.decontaminate import WORD_RE, build_index
from tasks.eval_suite import load_suite


def setup(index):
    from nanochat.tokenizer import get_tokenizer

    global INDEX, TOKENIZER
    INDEX = index
    TOKENIZER = get_tokenizer()


def scan(path):
    import pyarrow.parquet as pq

    counts = Counter()
    items = Counter()
    samples = []
    selected = membership(path.parent.parent.name)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"]):
        documents = batch.column(0).to_pylist()
        encoded = TOKENIZER.encode(documents, num_threads=1)
        for document, tokens in zip(documents, encoded):
            counts["documents"] += 1
            counts["bpe_tokens"] += len(tokens)
            counts["bpe_tokens_with_bos"] += len(tokens) + 1
            score, evidence = arithmetic(document)
            counts["positive_documents"] += bool(score)
            counts["positive_bpe_tokens"] += len(tokens) if score else 0
            counts["forbidden_marker_documents"] += blocked(document, None)
            counts["generator_marker_documents"] += disclosed_generation(document, None)
            counts.update({f"events_{category}": value for category, value in evidence.items()})
            for category in ("worked", "price", "sum_table", "verbalized_operation", "signed_result",
                             "negative_subtraction", "parenthesized_multistep"):
                if evidence[category]:
                    counts[f"documents_{category}"] += 1
                    counts[f"bpe_tokens_{category}"] += len(tokens)
            words = WORD_RE.findall(document.lower())
            hits = set()
            for i in range(len(words) - 12):
                suffixes = INDEX.get(words[i])
                if suffixes:
                    hit = suffixes.get(tuple(words[i + 1:i + 13]))
                    if hit:
                        hits.add(hit)
            counts["overlap_documents"] += bool(hits)
            items.update(hits)
            digest = key(document)
            counts["nonmember_documents"] += digest not in selected
            priority = -int.from_bytes(digest, "big")
            if score and path.parent.name == "train" and (len(samples) < 10 or priority > samples[0][0]):
                sample = (priority, digest.hex(), len(tokens), dict(evidence), document[:600])
                heapq.heappush(samples, sample)
                if len(samples) > 10:
                    heapq.heappop(samples)
    return path.parent.name, counts, items, samples


def audit(corpus, suite, out, workers):
    items = load_suite(suite)
    assert len(items) == 638
    grams = build_index(items, 13, 13)
    index = {}
    for gram, item in grams.items():
        parts = gram.split()
        if len(parts) == 13:
            index.setdefault(parts[0], {})[tuple(parts[1:])] = item
    receipt = {"validation_items": len(items), "validation_13grams": sum(map(len, index.values())), "sources": {}}
    with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=(index,)) as pool:
        for name in CANDIDATES:
            source = corpus / "data" / name
            manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            splits = {"train": Counter(), "val": Counter()}
            matched_items = Counter()
            samples = []
            for split, counts, hits, shard_samples in pool.map(scan, sorted(source.glob("*/*.parquet"))):
                splits[split].update(counts)
                matched_items.update(hits)
                samples.extend(shard_samples)
            assert all(splits[split]["documents"] == manifest["counts"][split] for split in splits)
            receipt["sources"][name] = {
                "fingerprint": manifest["fingerprint"], "manifest_removed": manifest["counts"]["contaminated"],
                "splits": splits, "matched_items": dict(matched_items),
                "sample": [
                    {"sha256": digest, "bpe_tokens": tokens, "evidence": evidence, "prefix": prefix}
                    for _, digest, tokens, evidence, prefix in sorted(samples, reverse=True)[:10]
                ],
            }
            print(name, dict(splits["train"]), flush=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if any(counts["overlap_documents"] or counts["forbidden_marker_documents"] or counts["generator_marker_documents"]
           or counts["nonmember_documents"]
           for source in receipt["sources"].values() for counts in source["splits"].values()):
        raise ValueError("Selection failed the post-build overlap or forbidden-marker audit")


if __name__ == "__main__":
    corpus, suite, output, workers = sys.argv[1:]
    audit(Path(corpus), Path(suite), Path(output), int(workers))
