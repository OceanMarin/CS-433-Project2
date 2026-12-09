"""Rebuild the W10 rule membership from ordered catalog data and frozen holdout digests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys

import pyarrow.parquet as pq

@lru_cache(maxsize=1)
def load_rule(path):
    sys.path.append(str(path.parent))
    functions = runpy.run_path(str(path))
    return functions["rule_score"], functions["document_key"]


def score_shard(args):
    path, protected, url, expected_digest, selector = args
    rule_score, document_key = load_rule(selector)
    file_hash = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            file_hash.update(block)
    digest = file_hash.hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"Catalog shard digest changed: {url}")
    rows = []
    raw = excluded = 0
    columns = ["text", "language_score", "token_count"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=columns):
        raw += batch.num_rows
        for row in batch.to_pylist():
            document = row["text"]
            if not document or not document.strip():
                continue
            key = document_key(document)
            if key in protected:
                excluded += 1
                continue
            score = rule_score(document, float(row["language_score"] or 0), int(row["token_count"] or 0))
            rows.append((key, score))
    print(f"Ranked {len(rows):,} eligible rows from {path.name}", flush=True)
    return rows, {"url": url, "sha256": digest, "rows": raw, "protected_rows": excluded}


def main(args):
    from scripts.prepare_data import SOURCES, pretrain_parts

    expected = json.loads(args.w10_receipt.read_text())
    groups = json.loads(args.protected.read_text())
    assert {name: len(keys) for name, keys in groups.items()} == expected["protected_keys_by_source"]
    protected = frozenset(bytes.fromhex(key) for keys in groups.values() for key in keys)
    spec = json.loads(args.config.read_text())["pretrain"]["fineweb_selection_rule"]
    parts, _ = pretrain_parts("fineweb", spec, args.workers)
    urls = [info["url"] for info, _ in parts]
    assert urls == [shard["url"] for shard in expected["inputs"]]
    lock = json.loads(args.catalog_lock.read_text()) if args.catalog_lock else {}
    registry = SOURCES["fineweb"]
    raw_dir = Path(os.environ["NANOCHAT_BASE_DIR"]) / "raw" / registry["repo"].replace("/", "--") / registry["config"] / registry["split"]
    if args.catalog_lock and set(lock) != set(urls):
        raise ValueError("Catalog lock does not cover the ordered candidate set")
    inputs = [(raw_dir / f"{index:05d}.parquet", protected, url, lock.get(url), args.selector)
              for index, url in enumerate(urls)]

    by_key = {}
    shards = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(inputs))) as pool:
        for rows, shard in pool.map(score_shard, inputs):
            shards.append(shard)
            for key, score in rows:
                by_key.setdefault(key, score)
    assert len(by_key) == expected["unique_eligible"]
    keep = len(by_key) // 4
    selected = sorted(by_key.items(), key=lambda row: (-row[1], row[0]))[:keep]
    payload = b"".join(sorted(key for key, _ in selected))
    result = {"unique_eligible": len(by_key), "selected": keep,
              "membership_sha256": sha256(payload).hexdigest(), "shards": shards}
    assert keep == expected["unique_kept_per_arm"]
    assert result["membership_sha256"] == expected["arms"]["rule"]["membership_sha256"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "rule.keys").write_bytes(payload)
    (args.output / "rule-replay.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "catalog-lock.json").write_text(json.dumps({row["url"]: row["sha256"] for row in shards}, indent=2) + "\n")
    print(f"Reproduced {keep:,} rule-selected document keys: {result['membership_sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protected", type=Path, required=True)
    parser.add_argument("--w10-receipt", type=Path, required=True)
    parser.add_argument("--catalog-lock", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    main(parser.parse_args())
