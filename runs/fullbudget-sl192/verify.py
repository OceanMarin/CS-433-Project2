"""Check the sl192 parent, inputs, official validation outputs, and FLOP ledger."""

import json
import math
from pathlib import Path
import sys


PARENTS = {"pre6977_sft417": 6977, "pre6857_sft537": 6857}
RECIPE = "gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5"
PER_TOKEN = 773_851_824
POSITIONS = 512 * 192
CAP = 1120
BUDGET = 3e18
SUBSETS = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def parent(root, arm):
    return read(root / f"nanochat/base_checkpoints/{arm}/meta_{PARENTS[arm]:06}.json")


def budget(root, marin):
    shared = read(marin / "fingerprints.json")["sft"]
    fingerprints = {}
    for name in RECIPE.split(","):
        source = name.split(":")[0]
        manifest = read(root / f"nanochat/data/sft/{source}/manifest.json")
        assert shared[source]["matches_marin_build_prefix"]
        assert manifest["fingerprint"] == shared[source]["fingerprint"]
        fingerprints[source] = manifest["fingerprint"]
    rows = {}
    for arm, step in PARENTS.items():
        meta = parent(root, arm)
        stage, = meta["compute_ledger"]["stages"]
        assert stage["stage"] == "base_train" and stage["step"] == step
        assert stage["mixture"] == {"fineweb": 1.0} and stage["init_from"] is None
        assert stage["tokens"] == step * 524_288
        assert math.isclose(stage["flops"], stage["tokens"] * PER_TOKEN, rel_tol=1e-12)
        assert meta["device_batch_size"] == 32 and meta["batch_size"] == 512
        assert tuple(meta["user_config"][key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")) == (0.3, 0.008, 0.02)
        assert stage["flops"] == meta["compute_ledger"]["train_flops"]
        max_total = stage["flops"] + CAP * POSITIONS * PER_TOKEN
        assert max_total <= BUDGET
        rows[arm] = {"base_flops": stage["flops"], "max_total_flops": max_total, "base_bpb": meta["val_bpb"]}
    assert len({json.dumps(parent(root, arm)["model_config"], sort_keys=True) for arm in PARENTS}) == 1
    receipt = {"arms": rows, "sft_fingerprints": fingerprints, "max_sft_flops": CAP * POSITIONS * PER_TOKEN}
    write(root / "budget-preflight.json", receipt)
    print(json.dumps(receipt, indent=2))


def predictions(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        key = item["family"], item["subset"], item["id"]
        assert key not in rows and type(item["correct"]) is bool
        rows[key] = item["correct"]
    assert len(rows) == sum(SUBSETS.values())
    return rows


def result(root, marin, arm):
    output = root / "nanochat/results"
    checkpoint = root / f"nanochat/chatsft_checkpoints/{arm}"
    meta = read(max(checkpoint.glob("meta_*.json")))
    config = meta["user_config"]
    step = meta["step"]
    assert (config["model_tag"], config["model_step"]) == (arm, PARENTS[arm])
    assert config["load_optimizer"] == 0 and config["num_iterations"] == CAP
    assert config["max_seq_len"] == meta["max_seq_len"] == 192 and config["mixture"] == RECIPE
    assert (meta["device_batch_size"], meta["batch_size"], meta["total_batch_size"]) == (32, 512, POSITIONS)
    assert 0 < step <= CAP and (checkpoint / f"model_{step:06}.pt").stat().st_size > 0
    ledger = meta["compute_ledger"]
    base, sft = ledger["stages"]
    assert base == parent(root, arm)["compute_ledger"]["stages"][0]
    assert sft["stage"] == "sft" and sft["step"] == step and sft["tokens"] == step * POSITIONS
    assert math.isclose(sft["flops"], sft["tokens"] * PER_TOKEN, rel_tol=1e-12)
    assert sft["data"]["sft"] == read(root / "budget-preflight.json")["sft_fingerprints"]
    assert math.isclose(ledger["train_flops"], base["flops"] + sft["flops"], rel_tol=1e-12)

    evaluation = read(output / f"{arm}.json")
    original = read(marin / "repo/sl192.json")
    assert evaluation["config"] == original["config"] and evaluation["suite"] == original["suite"] == "data/val"
    rows = predictions(output / f"{arm}_outputs.jsonl")
    assert rows.keys() == predictions(marin / "repo/sl192_outputs.jsonl").keys()
    assert evaluation["summary"]["num_problems"] == len(rows)
    counts = {}
    for subset, size in SUBSETS.items():
        answers = [correct for (_, name, _), correct in rows.items() if name == subset]
        assert len(answers) == size
        counts[subset] = sum(answers)
    score = sum(counts[name] / size for name, size in SUBSETS.items()) / len(SUBSETS)
    assert math.isclose(score, evaluation["summary"]["final_score"], rel_tol=1e-12)
    assert evaluation["budget"]["total_flops"] == ledger["train_flops"] <= BUDGET
    assert evaluation["budget"]["within_budget"]
    write(root / f"{arm}.verified.json", {"metadata": meta, "evaluation": evaluation, "correct": counts})
    print(f"Verified {arm} at update {step}, {score:.8%}, {ledger['train_flops']:.17g} FLOPs")


if __name__ == "__main__":
    operation, root, marin, *args = sys.argv[1:]
    {"budget": budget, "result": result}[operation](Path(root), Path(marin), *args)
