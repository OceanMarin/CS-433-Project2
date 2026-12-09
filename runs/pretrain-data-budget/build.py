"""Build W24 sources from catalog rows, keeping frozen W2 BPB documents excluded."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq

from capacity import count
from code_selection import hits, reference_index
from nanochat.datapipe import build_source, doc_key
from nanochat.common import get_base_dir
from scripts.prepare_data import SOURCES, check_catalog, hf_request, pretrain_parts

W2_NAMES = {"fineweb": "fineweb", "finemath": "finemath_fullbudget", "codeparrot": "codeparrot_fullbudget"}
SPECS = {
    "finemath_w24_fresh": ("finemath", 20),
    "codeparrot_w24_fresh": ("codeparrot", 10),
    "finemath_w24_quality": ("finemath", 10),
}
BENCHMARK = re.compile(
    r"\b(?:mawps|addsub|singleop|multiarith|asdiv|svamp|gsm[\W_]*8k|gsm[\W_]*symbolic|"
    r"mbpp|humaneval|calc[\W_]*x|(?:eleutherai|gpt[\W_]*3)[\W_]+arithmetic|l[īi]la[\W_]+benchmark)\b",
    re.I,
)
HOLDOUTS = set()
ADMITTED = set()
QUALITY = None
CODE_INDEX = None


def digest(text):
    return sha256(text.encode("utf-8")).digest()


def checksum(path):
    with path.open("rb") as reader:
        hash_value = sha256()
        for block in iter(lambda: reader.read(1 << 20), b""):
            hash_value.update(block)
        return hash_value.hexdigest()


def eligible_math(text, row):
    return bool(text and doc_key(text) not in HOLDOUTS and
                not BENCHMARK.search(row.get("url") or "") and not BENCHMARK.search(text))


def keep(document, row):
    if "score" in row:
        accepted = eligible_math(document, row) and (QUALITY is None or digest(document) in QUALITY)
    else:
        accepted = (doc_key(document) not in HOLDOUTS and not BENCHMARK.search(document)
                    and not hits(document, CODE_INDEX))
    if accepted:
        ADMITTED.add(digest(document))
    return accepted


def catalog_inputs(source, reference):
    reg = SOURCES[source]
    endpoint = f"https://huggingface.co/api/datasets/{reg['repo']}/parquet/{reg['config']}/{reg['split']}"
    urls = json.loads(hf_request(endpoint))
    manifest = json.loads((reference / W2_NAMES[source] / "manifest.json").read_text())
    used = [part["url"] for part in manifest["inputs"]]
    assert urls[:len(used)] == used, (source, used, urls)
    return {"endpoint": endpoint, "used_by_w2": len(used), "unused_by_w2": len(urls) - len(used), "urls": urls}


def rank_quality(parts, to_document):
    scores = {}
    hist = {}
    for _, rows in parts:
        for row in rows():
            text = to_document(row)
            if not eligible_math(text, row):
                continue
            score = row["score"]
            assert score is not None and math.isfinite(score)
            key = digest(text)
            scores[key] = max(score, scores.get(key, -math.inf))
            integer = str(row["int_score"])
            hist[integer] = hist.get(integer, 0) + 1
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    selected = ordered[: len(ordered) // 4]
    assert selected
    return set(selected), {"ranking": "descending catalog score, ascending text SHA-256 on ties",
                           "eligible_distinct_documents": len(ordered), "selected_documents": len(selected),
                           "min_selected_score": scores[selected[-1]], "max_score": scores[selected[0]],
                           "raw_eligible_int_score_histogram": hist}


def audit_membership(directory):
    total = {}
    for split in ("train", "val"):
        seen = set()
        for path in sorted((directory / split).glob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
                for text in batch.column(0).to_pylist():
                    key = digest(text)
                    assert key in ADMITTED and key not in seen and doc_key(text) not in HOLDOUTS
                    seen.add(key)
        total[split] = len(seen)
    return total


def build(root, reference, references, fineweb_val, name, workers):
    global CODE_INDEX, QUALITY
    source, shards = SPECS[name]
    catalog = {key: catalog_inputs(key, reference) for key in W2_NAMES}
    for key, old_name in W2_NAMES.items():
        directory = fineweb_val if key == "fineweb" else reference / old_name / "val"
        paths = sorted(directory.glob("*.parquet"))
        assert paths, directory
        manifest = json.loads((reference / old_name / "manifest.json").read_text())
        texts = [text for path in paths for text in pq.read_table(path, columns=["text"]).column(0).to_pylist()]
        assert len(texts) == manifest["counts"]["val"]
        HOLDOUTS.update(map(doc_key, texts))
    spec = {"registry": source, "num_shards": shards, "filter": "build:keep", "seed": 1337,
            "notes": "W24 catalog shards in one stream, with W2 held-outs excluded"}
    reg = SOURCES[source]
    if source == "finemath":
        reg["columns"] = ["text", "url", "score", "int_score"]
    sys.modules["build"] = sys.modules[__name__]
    check_catalog("pretrain", name, spec)
    parts, formatter = pretrain_parts(name, spec, workers)
    assert [part["url"] for part, _ in parts] == catalog[source]["urls"][:shards]
    assert len(parts) == shards
    raw = root / "corpus/raw" / reg["repo"].replace("/", "--") / reg["config"] / reg["split"]
    frozen = [dict(part, sha256=checksum(raw / f"{i:05d}.parquet")) for i, (part, _) in enumerate(parts)]
    receipt = {"catalog": catalog, "parts": frozen, "w2_holdout_normalized_keys": len(HOLDOUTS)}
    if name.endswith("quality"):
        QUALITY, receipt["quality"] = rank_quality(parts, formatter)
    if source == "codeparrot":
        filenames = ("mbpp.jsonl", "HumanEval.jsonl.gz", "MbppPlus.jsonl.gz", "HumanEvalPlus.jsonl.gz")
        paths = [references / fname for fname in filenames]
        CODE_INDEX, receipt["code_exclusion_references"] = reference_index(Path("data/val/code_val.jsonl"), *paths)
        receipt["code_reference_sha256"] = {path.name: checksum(path) for path in paths}
    def rows():
        # One spill lifetime prevents stale buffered reads when the writer truncates between parts.
        for _, read in parts:
            yield from read()
    build_source(name, "pretrain", spec, [({"catalog_parts": frozen}, rows)], formatter,
                 ["data/val"], num_workers=workers, force=True)
    data = Path(get_base_dir()) / "data"
    receipt["membership_verified"] = audit_membership(data / name)
    receipt["capacity"] = count(data, (name,), workers)[name]
    return receipt


if __name__ == "__main__":
    root, reference, references, fineweb_val, name, workers = sys.argv[1:]
    # Keep a clean machine-readable receipt while the course pipeline prints progress.
    from contextlib import redirect_stdout

    root = Path(root)
    ready = root / "selection" / f"{name}.json"
    if not ready.is_file():
        owner = root / f"building-{name}"
        # A shared metadata operation protects the spill across different Jed nodes.
        owner.mkdir()
        try:
            with redirect_stdout(sys.stderr):
                receipt = build(root, Path(reference), Path(references), Path(fineweb_val), name, int(workers))
            built = Path(get_base_dir()) / "data" / name
            canonical = root / "corpus/data" / name
            if built != canonical:
                from shutil import copytree
                candidate = canonical.with_name(f"{name}.publish-{owner.stat().st_ino}")
                copytree(built, candidate)
                candidate.rename(canonical)
            temporary = ready.with_suffix(".verified")
            temporary.write_text(json.dumps(receipt, indent=2) + "\n")
            temporary.replace(ready)
        finally:
            owner.rmdir()
    print(ready.read_text(), end="")
