"""Record input provenance, plan compute, and check the full-budget receipts."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from scripts.plan_budget import build_model, cost
from tasks.eval_suite import aggregate_scores

STEPS = {"d12": 6977, "d14": 4737}
BATCH = 512
CONTEXT = 1024
SFT_CONTEXT = 192
SFT_CAP = 1120
PRETRAIN_TARGET = 2.83e18
TRAIN_BUDGET = 3e18
SFT_RECIPE = "gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5"
HISTORICAL = Path(os.environ.get("FULLBUDGET_HISTORICAL_ROOT", "/scratch/bche/cs433-pretraining-mixture-a5c7c4a/corpus"))
MARIN = Path(os.environ.get("FULLBUDGET_MARIN_ROOT", "/scratch/bche/cs433-marin-integration-9796ab9"))
# First epoch-2 reads in job 5225395_1, which used the same four-rank packer.
FIRST_WRAP = {"finemath": 1580, "codeparrot": 1715}
SUBSETS = {"math/arithmetic": 200, "math/gsm8k_easy": 147,
           "code/python_math": 200, "code/mbpp_easy": 91}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def budget(root):
    arms = {}
    for tag, steps in STEPS.items():
        spec = {"depth": int(tag[1:]), "max_seq_len": CONTEXT, "window_pattern": "L"}
        model = build_model(spec)
        per_token = model.estimate_flops()
        if tag == "d14":
            assert steps == round(PRETRAIN_TARGET / (per_token * BATCH * CONTEXT))
        plan = {
            "models": {tag: spec},
            "train": [
                {"model": tag, "stage": "pretraining", "tokens": steps * BATCH * CONTEXT},
                # sl192 still charges the base model's full-context estimate per position.
                {"model": tag, "stage": "sft", "tokens": SFT_CAP * BATCH * SFT_CONTEXT},
            ],
        }
        report = cost(plan)
        assert report["total"] <= TRAIN_BUDGET
        arms[tag] = {
            "steps": steps,
            "flops_per_token": per_token,
            "pretrain_positions": steps * BATCH * CONTEXT,
            "pretrain_flops": report["rows"][0][3],
            "sft_flops_upper_bound": report["rows"][1][3],
            "total_flops_upper_bound": report["total"],
        }
    write(root / "budget-preflight.json", arms)
    print(json.dumps(arms, indent=2))


def sample_capacity(directory, tokenizer):
    """Estimate BPE+Bos length before and after the packer's maximum document length."""
    from pyarrow.parquet import ParquetFile

    stride = 32
    rows = sampled = raw = capped = 0
    for parquet in sorted((directory / "train").glob("*.parquet")):
        for batch in ParquetFile(parquet).iter_batches(batch_size=4096, columns=["text"]):
            texts = batch.column(0)[(-rows) % stride::stride].to_pylist()
            lens = [len(ids) + 1 for ids in tokenizer.encode(texts, num_threads=4)]
            rows += batch.num_rows
            sampled += len(lens)
            raw += sum(lens)
            capped += sum(min(n, CONTEXT + 1) for n in lens)
    return {"train_docs": rows, "sampled_docs": sampled,
            "estimated_raw_tokens": round(rows * raw / sampled),
            "estimated_capped_tokens": round(rows * capped / sampled)}


def inputs(root):
    from nanochat.tokenizer import get_tokenizer

    runner = root / "runner"
    corpus = root / "corpus"
    config = read(runner / "configs/data/fullbudget-pretrain.json")
    historical_sft = read(MARIN / "fingerprints.json")
    suite = {path.name: path.read_bytes() for path in Path("data/val").glob("*.jsonl")}
    acceptable_hashes = [
        {name: hashlib.sha256(text.replace(b"\n", newline)).hexdigest() for name, text in suite.items()}
        for newline in (b"\n", b"\r\n")
    ]
    assert acceptable_hashes[0] == historical_sft["validation"]
    result = {"validation": acceptable_hashes[0], "pretrain": {}, "sft": {}, "capacity": {}}
    for kind, group in config.items():
        for name, spec in group.items():
            prefix = corpus / "data" if kind == "pretrain" else corpus / "data/sft"
            path = prefix / name / "manifest.json"
            manifest = read(path)
            assert manifest["spec"] == spec and manifest["data_flops"] == 0
            assert manifest["counts"]["train"] > 0
            hashes = {row["file"]: row["sha256"] for row in manifest["decontamination"]["suites"]}
            assert hashes in acceptable_hashes
            if kind == "pretrain":
                assert len(manifest["inputs"]) == spec["num_shards"]
            else:
                assert manifest["fingerprint"] == historical_sft["sft"][name]["fingerprint"]
            result[kind][name] = manifest["fingerprint"]
            shutil.copyfile(path, root / "manifests" / f"{kind}-{name}.json")

    result["tokenizer"] = {
        name: hashlib.sha256((corpus / "tokenizer" / name).read_bytes()).hexdigest()
        for name in historical_sft["tokenizer"]
    }
    assert result["tokenizer"] == historical_sft["tokenizer"]
    tokenizer = get_tokenizer()
    for source, first_wrap in FIRST_WRAP.items():
        old = sample_capacity(HISTORICAL / "data" / source, tokenizer)
        new_name = source + "_fullbudget"
        new = sample_capacity(corpus / "data" / new_name, tokenizer)
        ratio = new["estimated_capped_tokens"] / old["estimated_capped_tokens"]
        projected_passes = {tag: steps / (first_wrap * ratio) for tag, steps in STEPS.items()}
        result["capacity"][source] = {"old": old, "new": new, "capped_tokens_ratio": ratio,
                                      "projected_passes": projected_passes}
        print(source, json.dumps(result["capacity"][source]))
    write(root / "inputs.json", result)


def base(root, tag, steps):
    directory = root / tag / "nanochat/base_checkpoints" / tag
    for step in [*range(1000, steps, 1000), steps]:
        suffix = f"{step:06}"
        for name in [f"model_{suffix}.pt", *(f"optim_{suffix}_rank{rank}.pt" for rank in range(4))]:
            assert (directory / name).stat().st_size > 0, name
        meta = read(directory / f"meta_{suffix}.json")
        stage, = meta["compute_ledger"]["stages"]
        expected = read(root / "inputs.json")
        plan = read(root / "budget-preflight.json")[tag]
        assert stage["stage"] == "base_train" and stage["init_from"] in (None, "")
        assert meta["model_config"]["n_layer"] == int(tag[1:])
        assert meta["user_config"]["warmdown_ratio"] == 0.25
        assert stage["tokens"] == step * CONTEXT * BATCH
        assert stage["flops"] == float(stage["tokens"] * plan["flops_per_token"])
        assert stage["data"]["pretrain"] == expected["pretrain"]
        assert stage["mixture"] == {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
    return meta


def result(root, tag, steps):
    base_meta = base(root, tag, steps)
    directory = root / tag
    sft_dir = directory / "nanochat/chatsft_checkpoints/sl192"
    sft_meta = read(max(sft_dir.glob("meta_*.json")))
    stage_pre, stage_sft = sft_meta["compute_ledger"]["stages"]
    step = sft_meta["step"]
    args = sft_meta["user_config"]
    assert stage_pre == base_meta["compute_ledger"]["stages"][0]
    assert (args["model_tag"], args["model_step"]) == (tag, steps)
    assert args["load_optimizer"] == 0 and args["num_iterations"] == SFT_CAP
    assert (sft_meta["device_batch_size"], sft_meta["batch_size"], sft_meta["max_seq_len"]) == (32, BATCH, SFT_CONTEXT)
    assert 0 < step <= SFT_CAP and (sft_dir / f"model_{step:06}.pt").stat().st_size > 0
    assert stage_sft["stage"] == "sft" and stage_sft["mixture"] == SFT_RECIPE
    assert stage_sft["data"]["sft"] == read(root / "inputs.json")["sft"]
    assert stage_sft["tokens"] == step * BATCH * SFT_CONTEXT
    assert stage_sft["flops"] == float(stage_sft["tokens"] * read(root / "budget-preflight.json")[tag]["flops_per_token"])

    evaluation = read(directory / "evaluation.json")
    historic = read(MARIN / "repo/sl192.json")
    assert evaluation["config"] == historic["config"] and evaluation["suite"] == historic["suite"]
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    keys = {(row["family"], row["subset"], row["id"]) for row in rows}
    historic_rows = [json.loads(line) for line in (MARIN / "repo/sl192_outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(keys) == sum(SUBSETS.values())
    assert keys == {(row["family"], row["subset"], row["id"]) for row in historic_rows}
    summary = evaluation["summary"]
    assert {name: item["n"] for name, item in summary["subsets"].items()} == SUBSETS
    assert all(summary[key] == value for key, value in aggregate_scores(rows).items())
    ledger = evaluation["budget"]
    assert ledger["pretrain_flops"] == stage_pre["flops"] and ledger["sft_flops"] == stage_sft["flops"]
    assert ledger["rl_flops"] == 0 and ledger["total_flops"] <= TRAIN_BUDGET
    assert ledger["total_flops"] == sft_meta["compute_ledger"]["train_flops"]
    write(directory / "verified.json", {"base_metadata": base_meta, "sft_metadata": sft_meta,
                                        "evaluation": evaluation})


if __name__ == "__main__":
    action, root, *args = sys.argv[1:]
    if args:
        tag, steps = args
        assert int(steps) == STEPS[tag]
        {"base": base, "result": result}[action](Path(root), tag, int(steps))
    else:
        {"budget": budget, "inputs": inputs}[action](Path(root))
