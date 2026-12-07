"""Estimate the preregistered FineMath selection rate on the frozen train split."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from heapq import nsmallest
from itertools import islice
import json
from math import sqrt
from multiprocessing import get_context
import os
from pathlib import Path
import re
import sys
import unicodedata
from zlib import crc32

import pyarrow.parquet as pq


DOMAIN = b"finemath-filter-audit-v1\0"
FINGERPRINT = "2cd302154afc1b83ad264cef2eab58b323314c8a9f0c9dc3f139d2a213fbd0f1"
QUERY_COUNT = 8192
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
QUERY_SHINGLES = {}
POSTINGS = {}


def shingles(text):
    words = TOKEN_PATTERN.findall(unicodedata.normalize("NFKC", text).casefold())
    return {" ".join(words[i:i + 5]) for i in range(len(words) - 4)}


def signature(grams):
    if len(grams) < 20:
        return ()
    return nsmallest(12, {crc32(gram.encode("utf-8")) for gram in grams})


def source_batches(files):
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["text"]):
            yield batch.column(0).to_pylist()


def sample_rows(files, expected):
    seen = 0

    def candidates():
        nonlocal seen
        for path in files:
            content = sha256()
            for batch in source_batches([path]):
                for text in batch:
                    raw = text.encode("utf-8")
                    content.update(raw)
                    content.update(b"\0")
                    seen += 1
                    yield sha256(DOMAIN + raw).digest(), text
            assert content.hexdigest() == expected[path.name], path

    result = nsmallest(QUERY_COUNT, candidates())
    return result, seen


def find_witnesses(texts):
    hits = {}
    comparisons = 0
    for text in texts:
        grams = shingles(text)
        overlaps = Counter(query for key in signature(grams) for query in POSTINGS.get(key, ()))
        if not overlaps:
            continue
        identity = sha256(text.encode("utf-8")).digest()
        for query, shared_keys in overlaps.items():
            if shared_keys < 2 or identity >= query or identity >= hits.get(query, query):
                continue
            target = QUERY_SHINGLES[query]
            if min(len(target), len(grams)) * 100 < max(len(target), len(grams)) * 85:
                continue
            comparisons += 1
            intersection = len(target & grams)
            union = len(target) + len(grams) - intersection
            if 100 * intersection >= 85 * union:
                hits[query] = identity
    return hits, comparisons


def main(source, destination):
    manifest = json.loads((source / "manifest.json").read_text())
    assert manifest["fingerprint"] == FINGERPRINT
    archive = json.loads((source.parents[2] / "runner/fingerprints.json").read_text())
    assert archive["pretrain"]["finemath"] == FINGERPRINT
    tokenizer_path = source.parents[1] / "tokenizer"
    tokenizer_hashes = {path.name: sha256(path.read_bytes()).hexdigest()
                        for path in tokenizer_path.iterdir() if path.is_file()}
    assert tokenizer_hashes == archive["tokenizer"]
    expected = {Path(row["file"]).name: row["content_sha256"] for row in manifest["outputs"]
                if row["file"].startswith("train/")}
    files = sorted((source / "train").glob("*.parquet"))
    assert {path.name for path in files} == expected.keys()
    sample, seen = sample_rows(files, expected)
    assert seen == manifest["counts"]["train"] and len(sample) == QUERY_COUNT
    print(f"Verified {seen:,} train rows and selected {len(sample):,} queries", flush=True)

    # Fork workers before loading the tokenizer and starting its native threads.
    queries = []
    for _, text in sample:
        identity = sha256(text.encode("utf-8")).digest()
        queries.append(identity)
        QUERY_SHINGLES[identity] = shingles(text)
    assert len(QUERY_SHINGLES) == QUERY_COUNT
    postings = defaultdict(list)
    for identity, grams in QUERY_SHINGLES.items():
        for key in signature(grams):
            postings[key].append(identity)
    POSTINGS.update(postings)

    counts = 0
    witnesses = {}
    # executor.map eagerly consumes the input on the course Python version.
    # Submit only one bounded block of Parquet batches at a time.
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    batches = iter(source_batches(files))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        while block := list(islice(batches, workers * 4)):
            for hits, comparisons in pool.map(find_witnesses, block):
                counts += comparisons
                for query, witness in hits.items():
                    witnesses[query] = min(witness, witnesses.get(query, query))

    from nanochat.tokenizer import get_tokenizer

    tokenizer = get_tokenizer()
    tokens = []
    for start in range(0, len(sample), 128):
        encoded = tokenizer.encode([text for _, text in sample[start:start + 128]],
                                   prepend=tokenizer.get_bos_token_id(), num_threads=workers)
        tokens.extend(map(len, encoded))
    removed = [n if query in witnesses else 0 for query, n in zip(queries, tokens)]
    ratio = sum(removed) / sum(tokens)
    residual_sum_sq = sum((hit - ratio * n) ** 2 for hit, n in zip(removed, tokens))
    se = sqrt((1 - QUERY_COUNT / seen) * QUERY_COUNT / (QUERY_COUNT - 1) * residual_sum_sq) / sum(tokens)
    interval = [max(0, ratio - 1.96 * se), min(1, ratio + 1.96 * se)]
    rows = [{"document_sha256": query.hex(), "tokens_with_bos": n,
             "witness_sha256": witnesses[query].hex() if query in witnesses else None}
            for query, n in zip(queries, tokens)]
    report = {
        "source_fingerprint": manifest["fingerprint"],
        "tokenizer_sha256": tokenizer_hashes,
        "verified_training_content_sha256": expected,
        "population_documents": seen,
        "sample_documents": len(rows),
        "sample_tokens_with_bos": sum(tokens),
        "sample_removed_documents": len(witnesses),
        "sample_removed_tokens": sum(removed),
        "document_fraction": len(witnesses) / len(rows),
        "token_fraction": ratio,
        "token_fraction_approx_95_interval": interval,
        "estimated_population_tokens_with_bos": seen * sum(tokens) / len(rows),
        "estimated_removed_population_tokens_with_bos": seen * sum(removed) / len(rows),
        "exact_comparisons": counts,
        "passes_gate": interval[0] >= 0.02,
    }
    (destination / "sample.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    temp = destination / "audit.json.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(destination / "audit.json")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
