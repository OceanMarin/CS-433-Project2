"""Fit a sparse domain scorer and rank the same raw FineWeb pool for both arms."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from zlib import crc32

import numpy as np
import pyarrow.parquet as pq

from selection_filters import document_key


FEATURE_MASK = (1 << 18) - 1
TERMS = re.compile(rb"[a-z]{2,}|[0-9]+|[^\w\s]")
MATH = re.compile(r"\b(equations?|theorems?|fractions?|integrals?|probability|algebra|calculus|derivative|variables?)\b", re.I)
CODE = re.compile(r"\b(python|parameters?|syntax|functions?|algorithms?|compile|modules?|arrays?)\b|\bdef \w+\(|\bimport \w+|```", re.I)
FORMULA = re.compile(r"\d\s*[+*/=<>−]\s*\d|\b[a-z]\s*=\s*\d|[∫√∑π≤≥]")
SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
WEIGHTS = None
PROTECTED = None


def features(document):
    terms = TERMS.finditer(document[:8192].lower().encode("utf-8"))
    indices = set()
    previous = None
    for index, match in enumerate(terms):
        if index == 256:
            break
        term = match.group()
        indices.add(crc32(term) & FEATURE_MASK)
        if previous is not None:
            indices.add(crc32(term, crc32(b" ", previous)) & FEATURE_MASK)
        previous = crc32(term)
    return np.fromiter(sorted(indices), dtype=np.int32, count=len(indices))


def rule_score(document, language, token_count):
    prefix = document[:8192]
    markers = (min(6, len(MATH.findall(prefix))) + min(6, len(CODE.findall(prefix)))
               + 2 * min(4, len(FORMULA.findall(prefix))))
    score = min(1.0, markers / 8) + 1.0 * min(1, max(0, (language - 0.8) / 0.2))
    score += 0.5 * min(1, token_count / 256) - 0.25 * min(1, max(0, token_count - 4096) / 4096)
    symbol_fraction = sum(c in "<>|{}\\#^_%=+-*/" or "0" <= c <= "9" for c in prefix) / len(prefix)
    return score - min(1, max(0, (symbol_fraction - 0.15) / 0.20))


def documents(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
        yield from batch.column(0).to_pylist()


def anchors(corpus, staging):
    """Export only holdout identities and a catalog pretraining train Parquet."""
    staging.mkdir(parents=True, exist_ok=True)
    protected = {}
    for source in SOURCES:
        files = sorted((corpus / "data" / source / "val").glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"Missing proxy split for {source}")
        protected[source] = sorted({document_key(doc).hex() for file in files for doc in documents(file)})
    (staging / "protected.json").write_text(json.dumps(protected) + "\n")


def training_examples(path, limit, rng):
    parquet = pq.ParquetFile(path)
    rows = set(rng.choice(parquet.metadata.num_rows, min(2 * limit, parquet.metadata.num_rows), replace=False).tolist())
    examples = []
    for index, doc in enumerate(documents(path)):
        if index in rows and document_key(doc) not in PROTECTED:
            examples.append(features(doc))
            if len(examples) == limit:
                return examples
    raise ValueError(f"Insufficient training samples in {path}")


def fit(paths):
    rng = np.random.default_rng(43310)
    limits = (16_000, 8_000, 8_000)
    examples = [example for path, limit in zip(paths, limits) for example in training_examples(path, limit, rng)]
    weights = np.zeros(FEATURE_MASK + 1, dtype=np.float64)
    touched = 0
    for epoch in range(3):
        rate = 0.08 / (epoch + 1)
        for index in rng.permutation(len(examples)):
            active = examples[index]
            norm = math.sqrt(max(1, len(active)))
            logit = float(weights[active].sum()) / norm
            prediction = 1 / (1 + math.exp(-logit))
            weights[active] += (rate * (int(index >= limits[0]) - prediction) / norm)
            touched += len(active)
    # Two FLOPs per active weight for a conservative scoring bound, one SGD addition, and scalar overhead.
    fit_flops = 3 * touched + 12 * len(examples) * 3
    return weights, {"examples_by_source": dict(zip(SOURCES, limits)), "epochs": 3,
                     "active_features_touched": touched, "fit_flops_estimate": fit_flops}


def score_part(part):
    info, reader = part
    from scripts.prepare_data import SOURCES as catalog

    format_document = catalog["fineweb"]["fmt"]
    rows = []
    stats = dict(raw=0, eligible=0, protected=0, catalog_tokens=0, active_features=0)
    for record in reader():
        stats["raw"] += 1
        document = format_document(record)
        if not document or not document.strip():
            continue
        key = document_key(document)
        if key in PROTECTED:
            stats["protected"] += 1
            continue
        token_count = int(record["token_count"] or 0)
        language = float(record["language_score"] or 0)
        active = features(document)
        model = float(WEIGHTS[active].sum()) / math.sqrt(max(1, len(active)))
        rule = rule_score(document, language, token_count)
        rows.append((key, rule, model, token_count))
        stats["eligible"] += 1
        stats["catalog_tokens"] += token_count
        stats["active_features"] += len(active)
    print(f"Scored {info['url']}: {stats}", flush=True)
    return info, rows, stats


def rank(config_path, staging, corpus, output, workers):
    from scripts.prepare_data import pretrain_parts

    global WEIGHTS, PROTECTED
    output.mkdir(parents=True, exist_ok=True)
    protected = json.loads((staging / "protected.json").read_text())
    PROTECTED = {bytes.fromhex(key) for keys in protected.values() for key in keys}
    paths = [staging / "fineweb-train.parquet"]
    paths.extend(sorted((corpus / "data" / source / "train").glob("*.parquet"))[0] for source in SOURCES[1:])
    WEIGHTS, fit_stats = fit(paths)
    np.save(output / "logistic-weights.npy", WEIGHTS, allow_pickle=False)
    config = json.loads(config_path.read_text())
    spec = config["pretrain"]["fineweb_selection_model"]
    parts, _ = pretrain_parts("fineweb", spec, workers)
    if len(parts) != spec["num_shards"]:
        raise ValueError("The FineWeb catalog returned fewer shards than the declared candidate pool")

    # Only the parent constructs the course reader closures. Forked workers inherit them by index.
    global FINEWEB_PARTS
    FINEWEB_PARTS = parts
    by_key = {}
    part_stats = []
    with ProcessPoolExecutor(max_workers=min(workers, len(parts))) as pool:
        for info, rows, stats in pool.map(score_by_index, range(len(parts))):
            part_stats.append({**info, **stats})
            for row in rows:
                by_key.setdefault(row[0], row)
    n_keep = len(by_key) // 4
    if not n_keep:
        raise ValueError("No eligible FineWeb selection")
    stats = {"inputs": part_stats, "unique_eligible": len(by_key), "fit": fit_stats,
             "protected_keys_by_source": {k: len(v) for k, v in protected.items()},
             "unique_kept_per_arm": n_keep, "arms": {}}
    score_flops = sum(2 * part["active_features"] + 2 * part["eligible"] for part in part_stats)
    stats["scoring_flops_estimate"] = score_flops
    spec["data_flops"] = score_flops + fit_stats["fit_flops_estimate"]
    memberships = {}
    for arm, column in (("rule", 1), ("model", 2)):
        ranked = sorted(by_key.values(), key=lambda row: (-row[column], row[0]))[:n_keep]
        memberships[arm] = {row[0] for row in ranked}
        payload = b"".join(sorted(memberships[arm]))
        (output / f"{arm}.keys").write_bytes(payload)
        stats["arms"][arm] = {"unique_docs": len(ranked), "threshold": ranked[-1][column],
                              "catalog_tokens": sum(row[3] for row in ranked),
                              "membership_sha256": sha256(payload).hexdigest(),
                              "data_flops": config["pretrain"][f"fineweb_selection_{arm}"]["data_flops"]}
    stats["selected_overlap_docs"] = len(memberships["rule"] & memberships["model"])
    (output / "data-config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "selection.json").write_text(json.dumps(stats, indent=2) + "\n")


def score_by_index(index):
    return score_part(FINEWEB_PARTS[index])


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "anchors":
        anchors(*map(Path, args))
    elif mode == "rank":
        rank(*map(Path, args[:4]), int(args[4]))
    else:
        raise ValueError(f"Unknown mode {mode}")
