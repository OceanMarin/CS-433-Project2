"""Select three matched quarters of the ordered W10 FineWeb candidate pool."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

from membership import ARMS, document_key
from w10_selector import CODE, FORMULA, MATH


RANDOM_SEED = 43312
ARITHMETIC = re.compile(r"\b[0-9]+[ \t]*[+\-*/x][ \t]*[0-9]+[ \t]*=")
DIGITS = re.compile(r"[0-9]")
SYMBOLS = re.compile(r"[<>|{}\\#^_%=+*/0-9-]")
ROW = np.dtype([
    ("key", "V32"), ("markers", "f8"), ("quality", "f8"), ("full", "f8"),
    ("tokens", "i4"), ("arithmetic", "?"), ("digit_fraction", "f8"),
])


def score(document, language, token_count):
    prefix = document[:8192]
    count = (min(6, len(MATH.findall(prefix))) + min(6, len(CODE.findall(prefix)))
             + 2 * min(4, len(FORMULA.findall(prefix))))
    markers = min(1.0, count / 8)
    english = min(1, max(0, (language - 0.8) / 0.2))
    length = 0.5 * min(1, token_count / 256) - 0.25 * min(1, max(0, token_count - 4096) / 4096)
    density = len(SYMBOLS.findall(prefix)) / len(prefix)
    penalty = min(1, max(0, (density - 0.15) / 0.20))
    # Preserve W10's addition order for the control membership replay.
    return markers, english + length - penalty, ((markers + english) + length) - penalty


def score_part(index):
    info, reader = PARTS[index]
    counts = {"raw": 0, "protected": 0, "eligible": 0}

    def rows():
        for record in reader():
            counts["raw"] += 1
            document = FORMAT_DOCUMENT(record)
            if not document or not document.strip():
                continue
            key = document_key(document)
            if key in PROTECTED:
                counts["protected"] += 1
                continue
            tokens = int(record["token_count"] or 0)
            scores = score(document, float(record["language_score"] or 0), tokens)
            counts["eligible"] += 1
            yield (key, *scores, tokens, bool(ARITHMETIC.search(document)),
                   len(DIGITS.findall(document)) / len(document))

    result = np.fromiter(rows(), dtype=ROW)
    print(f"Scored {info['url']}: {counts}", flush=True)
    return result, {**info, **counts}


def main(config, protected, w10_receipt, catalog_lock, output, workers):
    from scripts.prepare_data import SOURCES, pretrain_parts
    from nanochat.common import get_base_dir

    global PARTS, FORMAT_DOCUMENT, PROTECTED
    expected = json.loads(w10_receipt.read_text())
    protected_groups = json.loads(protected.read_text())
    assert {name: len(keys) for name, keys in protected_groups.items()} == expected["protected_keys_by_source"]
    PROTECTED = {bytes.fromhex(key) for keys in protected_groups.values() for key in keys}
    spec = json.loads(config.read_text())["pretrain"]["fineweb_selection_markers"]
    PARTS, FORMAT_DOCUMENT = pretrain_parts("fineweb", spec, workers)
    urls = [info["url"] for info, _ in PARTS]
    assert urls == [item["url"] for item in expected["inputs"]]
    lock = json.loads(catalog_lock.read_text())
    assert set(lock) == set(urls)
    registry = SOURCES["fineweb"]
    raw = Path(get_base_dir()) / "raw" / registry["repo"].replace("/", "--") / registry["config"] / registry["split"]
    for i, url in enumerate(urls):
        with (raw / f"{i:05d}.parquet").open("rb") as file:
            digest = sha256()
            for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == lock[url], url

    with ProcessPoolExecutor(max_workers=min(workers, len(PARTS))) as pool:
        batches, inputs = zip(*pool.map(score_part, range(len(PARTS))))
    for actual, prior in zip(inputs, expected["inputs"]):
        assert all(actual[key] == prior[key] for key in ("raw", "protected", "eligible"))
        actual["sha256"] = lock[actual["url"]]

    all_rows = np.concatenate(batches)
    del batches
    # np.unique returns the first eligible row in catalog order for each key.
    _, first = np.unique(all_rows["key"], return_index=True)
    unique = all_rows[first]
    del all_rows
    assert len(unique) == expected["unique_eligible"]
    keep = len(unique) // 4
    assert keep == expected["unique_kept_per_arm"]

    def top_quarter(field):
        # The unique rows are already in digest order, so stable descending sort preserves W10 ties.
        return np.argsort(-unique[field], kind="stable")[:keep]

    def membership_payload(indices):
        return unique["key"][np.sort(indices)].tobytes()

    full = top_quarter("full")
    full_digest = sha256(membership_payload(full)).hexdigest()
    assert full_digest == expected["arms"]["rule"]["membership_sha256"]
    full_mask = np.zeros(len(unique), dtype=bool)
    full_mask[full] = True
    selections = {arm: top_quarter(arm) for arm in ARMS if arm != "random"}
    selections["random"] = np.random.Generator(np.random.PCG64(RANDOM_SEED)).choice(len(unique), keep, replace=False)

    def statistics(indices):
        rows = unique[indices]
        overlap = int(full_mask[indices].sum())
        return {"unique_docs": len(indices), "arithmetic_docs": int(rows["arithmetic"].sum()),
                "arithmetic_fraction": float(rows["arithmetic"].mean()),
                "mean_digit_fraction": float(rows["digit_fraction"].mean()),
                "catalog_tokens": int(rows["tokens"].sum()), "w10_rule_overlap_docs": overlap,
                "w10_rule_overlap_fraction": overlap / len(indices), "data_flops": 0}

    output.mkdir(parents=True, exist_ok=True)
    arms = {}
    for arm, indices in selections.items():
        payload = membership_payload(indices)
        (output / f"{arm}.keys").write_bytes(payload)
        arms[arm] = {**statistics(indices), "membership_sha256": sha256(payload).hexdigest(),
                     "threshold": None if arm == "random" else float(unique[arm][indices[-1]])}
    receipt = {"inputs": inputs, "unique_eligible": len(unique), "unique_kept_per_arm": keep,
               "protected_keys_by_source": expected["protected_keys_by_source"], "random_seed": RANDOM_SEED,
               "arithmetic_pattern": ARITHMETIC.pattern, "digit_pattern": DIGITS.pattern,
               "w10_rule": {**statistics(full), "membership_sha256": full_digest}, "arms": arms}
    staging = output / "selection.json.tmp"
    staging.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    staging.replace(output / "selection.json")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:6]), int(sys.argv[6]))
