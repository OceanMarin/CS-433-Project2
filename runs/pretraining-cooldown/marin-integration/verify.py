"""Verify the two matched Marin recipe runs and their official receipts."""

import hashlib
import json
import math
from pathlib import Path
import sys


PARENTS = {"cd25": ("bche_fm40_cp40_cd25_pre2457", 2457), "pre2394": ("bche_pre2394", 2394)}
RECIPE = "gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5"
SOURCES = ("gsm8k", "mbpp", "tinygsm", "metamathqa")
MARIN_PREFIXES = dict(zip(SOURCES, ("041b5f20507a", "b141a30b4cec", "d9fe02320b57", "1fdb072cdec5")))
PER_TOKEN = 773_851_824
TOKENS_PER_UPDATE = 512 * 192
COURSE_BUDGET = 3e18
OLD_ENVELOPE = 1.0564980701638164e18


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent(root, arm):
    tag, step = PARENTS[arm]
    return read(root / f"nanochat/base_checkpoints/{tag}/meta_{step:06}.json")


def budget(root):
    rows = {}
    for arm in PARENTS:
        meta = parent(root, arm)
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["step"] == PARENTS[arm][1]
        assert stage["tokens"] == stage["step"] * 524_288
        assert math.isclose(stage["flops"], stage["tokens"] * PER_TOKEN, rel_tol=1e-12)
        assert meta["device_batch_size"] == 32
        assert meta["total_batch_size"] // meta["max_seq_len"] == 512
        assert tuple(meta["user_config"][key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")) == (0.3, 0.008, 0.02)
        assert stage["flops"] == meta["compute_ledger"]["train_flops"]
        upper = stage["flops"] + 1120 * PER_TOKEN * TOKENS_PER_UPDATE
        assert upper < COURSE_BUDGET, upper
        rows[arm] = {"base_flops": stage["flops"], "max_sft_flops": 1120 * PER_TOKEN * TOKENS_PER_UPDATE,
                     "max_total_flops": upper, "positions_per_update": TOKENS_PER_UPDATE,
                     "updates_in_old_envelope": round((OLD_ENVELOPE - stage["flops"]) / (PER_TOKEN * TOKENS_PER_UPDATE))}
    assert parent(root, "cd25")["model_config"] == parent(root, "pre2394")["model_config"]
    write(root / "budget-preflight.json", {"arms": rows, "course_budget": COURSE_BUDGET, "old_envelope": OLD_ENVELOPE})
    print(json.dumps(rows, indent=2))


def inputs(root):
    data = root / "nanochat/data/sft"
    config = read(root / "sft-study.json")["sft"]
    suite_files = {path.name: path.read_bytes() for path in (root / "repo/data/val").glob("*.jsonl")}
    assert len(suite_files) == 2 and all(b"\r\n" not in text for text in suite_files.values())
    suites = {name: hashlib.sha256(text).hexdigest() for name, text in suite_files.items()}
    crlf_suites = {name: hashlib.sha256(text.replace(b"\n", b"\r\n")).hexdigest() for name, text in suite_files.items()}
    fingerprints = {}
    for name in SOURCES:
        manifest = read(data / name / "manifest.json")
        assert manifest["spec"] == config[name]
        manifest_suites = {row["file"]: row["sha256"] for row in manifest["decontamination"]["suites"]}
        assert manifest_suites in (suites, crlf_suites), (name, manifest_suites)
        assert manifest["data_flops"] == 0 and manifest["counts"]["train"] > 0
        fingerprints[name] = {key: manifest[key] for key in ("fingerprint", "spec", "counts", "inputs")}
        fingerprints[name]["manifest_validation_hashes"] = manifest_suites
        fingerprints[name]["marin_build_prefix"] = MARIN_PREFIXES[name]
        fingerprints[name]["matches_marin_build_prefix"] = manifest["fingerprint"].startswith(MARIN_PREFIXES[name])
        print(name, manifest["fingerprint"], "Marin log prefix match:", fingerprints[name]["matches_marin_build_prefix"])
    tokenizer = {path.name: sha(path) for path in (root / "nanochat/tokenizer").iterdir() if path.is_file()}
    write(root / "fingerprints.json", {"sft": fingerprints, "tokenizer": tokenizer, "validation": suites,
                                      "equivalent_crlf_validation_hashes": crlf_suites})


def prediction_rows(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["family"], row["subset"], row["id"])
        assert key not in rows and type(row["correct"]) is bool
        rows[key] = row
    assert len(rows) == 638
    return rows


def result(root, arm):
    directory = root / f"nanochat/chatsft_checkpoints/{arm}"
    meta = read(max(directory.glob("meta_*.json")))
    metadata = meta["user_config"]
    tag, parent_step = PARENTS[arm]
    assert (metadata["model_tag"], metadata["model_step"]) == (tag, parent_step)
    assert metadata["load_optimizer"] == 0 and metadata["num_iterations"] == 1120
    assert metadata["max_seq_len"] == meta["max_seq_len"] == 192 and metadata["mixture"] == RECIPE
    assert meta["device_batch_size"] == 32 and meta["batch_size"] == 512
    step = meta["step"]
    assert 0 < step <= 1120
    assert (directory / f"model_{step:06}.pt").stat().st_size > 0
    ledger = meta["compute_ledger"]
    base, sft = ledger["stages"]
    assert base == parent(root, arm)["compute_ledger"]["stages"][0]
    assert sft["stage"] == "sft" and sft["step"] == step
    assert sft["tokens"] == step * TOKENS_PER_UPDATE
    assert math.isclose(sft["flops"], sft["tokens"] * PER_TOKEN, rel_tol=1e-12)
    fingerprints = read(root / "fingerprints.json")["sft"]
    assert sft["data"]["sft"] == {name: fingerprints[name]["fingerprint"] for name in SOURCES}

    evaluation = read(root / f"nanochat/results/{arm}.json")
    historical = read(root / "repo/sl192.json")
    assert evaluation["config"] == historical["config"] and evaluation["suite"] == historical["suite"] == "data/val"
    rows = prediction_rows(root / f"nanochat/results/{arm}_outputs.jsonl")
    assert rows.keys() == prediction_rows(root / "repo/sl192_outputs.jsonl").keys()
    assert evaluation["summary"]["num_problems"] == 638
    assert evaluation["budget"]["total_flops"] == ledger["train_flops"]
    assert evaluation["budget"]["within_budget"] and ledger["train_flops"] <= COURSE_BUDGET
    write(root / f"{arm}.verified.json", {"metadata": meta, "evaluation": evaluation, "actual_steps": step,
                                         "positions_per_update": TOKENS_PER_UPDATE, "micro_batches_per_update": 16})
    print(f"Verified {arm} at step {step}, {evaluation['summary']['final_score']:.8%}, {ledger['train_flops']:.17g} FLOPs")


if __name__ == "__main__":
    operation, root, *args = sys.argv[1:]
    {"budget": budget, "inputs": inputs, "result": result}[operation](Path(root), *args)
