"""Freeze catalog probes and verify the model inventory before GPU scoring."""

import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

from nanochat.tokenizer import RustBPETokenizer
import pyarrow.parquet as pq
from tasks.eval_suite import extract_math_answer, load_suite


SFT = ("gsm8k", "tinygsm", "mbpp")
PRE = {"fineweb": "fineweb", "finemath_fullbudget": "finemath", "codeparrot_fullbudget": "codeparrot"}
COUNTS = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        return checksum.hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def answer_text(content):
    if isinstance(content, str):
        return content
    return "".join(part["text"] for part in content if part["type"] == "text")


def qa(question):
    return f"Question: {question}\nAnswer:"


def short_function(text):
    if len(text.encode()) > 1400 or not re.search(r"(?m)^def ", text):
        return False
    try:
        return any(isinstance(node, ast.FunctionDef) for node in ast.parse(text).body)
    except (SyntaxError, ValueError):
        return False


def freeze(root, sft, pre, suite, tokenizer_dir):
    tokenizer = RustBPETokenizer.from_directory(str(tokenizer_dir))
    bos = tokenizer.get_bos_token_id()
    provenance = {}
    probes = {}
    shots = {}
    for source in SFT:
        directory = sft / source
        manifest_path = directory / "manifest.json"
        train, val = directory / "train.jsonl", directory / "val.jsonl"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["kind"] == "sft" and manifest["spec"]["registry"] == source
        provenance[source] = {
            "manifest_sha256": digest(manifest_path),
            "fingerprint": manifest["fingerprint"],
            "val_sha256": digest(val),
            "train_sha256": digest(train),
        }
        candidates = []
        for index, row in enumerate(rows(train)):
            prompt, answer = (message["content"] for message in row["messages"])
            answer = answer_text(answer)
            if source == "gsm8k":
                numeric = extract_math_answer(answer)
                if numeric is None:
                    continue
                answer = str(numeric)
            if len(tokenizer.encode(qa(prompt) + " " + answer)) <= 144:
                candidates.append({"row": index, "question": prompt, "answer": answer})
            if len(candidates) == 2:
                break
        assert len(candidates) == 2
        shots[source] = candidates
        examples = sorted(enumerate(rows(val)), key=lambda x: hashlib.sha256(
            f"w30-v1:{source}:{x[0]}".encode()
        ).digest())
        name = f"answer_{source}_bpb"
        probes[name] = []
        for _, row in examples:
            prompt, answer = (message["content"] for message in row["messages"])
            prefix = tokenizer.encode(qa(prompt), prepend=bos)
            ids = prefix + tokenizer.encode(" " + answer_text(answer))
            ids = ids[:513]
            if len(ids) > len(prefix):
                probes[name].append([ids, len(prefix)])
            if len(probes[name]) == 128:
                break
        assert len(probes[name]) >= 8, (source, len(probes[name]))

    for source, registry in PRE.items():
        directory = pre / source
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["kind"] == "pretrain" and manifest["spec"]["registry"] == registry
        parquet = sorted((directory / "val").glob("*.parquet"))
        assert parquet
        provenance[source] = {
            "manifest_sha256": digest(manifest_path),
            "fingerprint": manifest["fingerprint"],
            "val_sha256": {path.name: digest(path) for path in parquet},
        }
        documents = [
            text for path in parquet for batch in pq.ParquetFile(path).iter_batches(columns=["text"])
            for text in batch.column(0).to_pylist() if text and text.strip()
        ]
        documents.sort(key=lambda value: hashlib.sha256(value.encode()).digest())
        selected = {f"general_{registry}_bpb": documents[:128]}
        if registry == "finemath":
            expressions = re.compile(r"\d\s*(?:[+\-*/=×÷]|\$)\s*\d")
            selected["target_arithmetic_bpb"] = [
                doc for doc in documents if len(expressions.findall(doc[:1000])) >= 4
            ][:128]
        if registry == "codeparrot":
            selected["target_python_bpb"] = [doc for doc in documents if short_function(doc)][:128]
        for name, docs in selected.items():
            assert len(docs) >= 24, (name, len(docs))
            probes[name] = [
                [ids[:385], 1] for ids in tokenizer.encode(docs, prepend=bos)
            ]

    items = load_suite(str(suite))
    assert {subset: sum(item["subset"] == subset for item in items) for subset in COUNTS} == COUNTS
    assert len({item["id"] for item in items}) == len(items) == 638
    use_shots = {"arithmetic": "gsm8k", "gsm8k_easy": "gsm8k", "python_math": "tinygsm", "mbpp_easy": "mbpp"}
    fewshot = {}
    for item in items:
        examples = shots[use_shots[item["subset"]]]
        prefix = "\n\n".join(qa(row["question"]) + " " + row["answer"] for row in examples)
        prompt = tokenizer.encode(prefix + "\n\n" + qa(item["question"]), prepend=bos)
        assert len(prompt) <= 930, (item["id"], len(prompt))
        fewshot[item["id"]] = prompt
    write_json(root / "probes.json", {"teacher_forced": probes, "fewshot": fewshot, "shots": shots,
                                     "catalog": provenance, "tokenizer_sha256": digest(tokenizer_dir / "tokenizer.pkl"),
                                     "suite_sha256": {p.name: digest(p) for p in sorted(suite.glob("*.jsonl"))}})
    return {key: len(value) for key, value in probes.items()}


def inventory(root, cold):
    catalog = list(csv.DictReader((root / "checkpoints.csv").open(encoding="utf-8")))
    known = dict(line.split(maxsplit=1)[::-1] for line in (root / "base-weights.sha256").read_text().splitlines())
    cold_meta = json.loads((cold.parent / "meta_004737.json").read_text())
    stage, = cold_meta["compute_ledger"]["stages"]
    catalog.append({"base_id": "cold-rebuild/d14-20-40-40-s42", "ledger_uid": stage["uid"],
                    "kuma_directory": str(cold.parent), "weights": cold.name, "weights_sha256": digest(cold),
                    "pretrain_steps": 4737, "depth": 14, "pretrain_flops": stage["flops"], "context": 1024})
    available, missing, seen = [], [], set()
    for row in catalog:
        path = Path(row["kuma_directory"]) / row["weights"]
        metadata = path.with_name(path.name.replace("model_", "meta_")).with_suffix(".json")
        sha = row["weights_sha256"]
        if path != cold:
            assert known[str(path)] == sha, path
        if sha in seen:
            raise ValueError(f"Duplicate base digest {sha}")
        seen.add(sha)
        row["path"] = str(path)
        if not path.is_file():
            missing.append(row)
            continue
        if not metadata.is_file():
            catalog_meta = root / row["metadata"]
            if not catalog_meta.is_file():
                missing.append(row)
                continue
            stage_dir = root / "load" / row["base_id"]
            stage_dir.mkdir(parents=True, exist_ok=True)
            load_path = stage_dir / path.name
            stage_metadata = stage_dir / metadata.name
            for link, source in ((load_path, path), (stage_metadata, catalog_meta)):
                if not link.is_symlink():
                    link.symlink_to(source)
                assert link.resolve() == source.resolve()
            metadata = stage_metadata
            row["load_path"] = str(load_path)
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["uid"] == row["ledger_uid"], path
        assert stage["step"] == int(row["pretrain_steps"]) and stage["flops"] == float(row["pretrain_flops"]), path
        row["metadata_sha256"] = digest(metadata)
        available.append(row)
    w2 = "fullbudget-mixture/d14-20-40-40-s42"
    available.sort(key=lambda row: (row["base_id"] != w2, row["base_id"]))
    write_json(root / "inventory.json", {"available": available, "missing": missing})
    return len(available), [row["base_id"] for row in missing]


if __name__ == "__main__":
    root, sft, pre, suite, tokenizer_dir, cold = map(Path, sys.argv[1:])
    models, missing = inventory(root, cold)
    print(json.dumps({"available": models, "missing": missing, "probe_rows": freeze(root, sft, pre, suite, tokenizer_dir)}))
