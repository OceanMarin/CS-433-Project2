"""Verify the curriculum-front checkpoint and compare it with the Marin receipts."""

import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np


def main(root, out, job):
    sys.path.insert(0, str(root))
    from verify import prediction_rows, read, write
    from ranking_report import paired
    from optimizer_check import group_configuration

    front = root / "curriculum-front"
    cache = front / "nanochat"
    arm = "curriculum-front"
    base_path = cache / f"base_checkpoints/{arm}/meta_002457.json"
    directory = cache / f"chatsft_checkpoints/{arm}"
    meta_path = max(directory.glob("meta_*.json"))
    base, meta = read(base_path), read(meta_path)
    args = meta["user_config"]
    step = meta["step"]
    log = (out / "slurm.log").read_text(encoding="utf-8")
    assert meta_path.name == f"meta_{step:06}.json" and f"=== DONE {arm}" in log
    checkpoint = directory / f"model_{step:06}.pt"
    assert checkpoint.stat().st_size > 0
    assert (args["model_tag"], args["model_step"], args["output_tag"]) == (arm, 2457, arm)
    assert args["num_iterations"] == 1120 and 0 < step <= 1120
    assert args["load_optimizer"] == 0 and args["init_lr_frac"] == 0.8
    assert args["mixture"] == "gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5"
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (192, 32, 512)
    assert "Distributed world size: 1" in log and "Total batch size 98,304 => gradient accumulation steps: 16" in log
    for value in ("device_batch_size=32", "batch_size=512", "embedding_lr=0.3", "unembedding_lr=0.008", "matrix_lr=0.02"):
        assert f"Inherited {value} from pretrained checkpoint" in log

    base_stage, = base["compute_ledger"]["stages"]
    ledger = meta["compute_ledger"]
    parent, sft = ledger["stages"]
    assert base_stage["stage"] == "base_train" and base_stage["step"] == 2457
    assert parent == base_stage and bool(parent["uid"])
    assert sft["stage"] == "sft" and sft["step"] == step and sft["uid"] != parent["uid"]
    assert sft["parent"] == f"base:{arm}:2457"
    assert sft["tokens"] == step * 98_304 and math.isclose(sft["flops"], sft["tokens"] * 773_851_824, rel_tol=1e-12)
    assert parent["flops"] + sft["flops"] == ledger["train_flops"] < 3e18

    fingerprints = read(root / "fingerprints.json")
    sources = {name: row["fingerprint"] for name, row in fingerprints["sft"].items()}
    assert sft["data"]["sft"] == sources
    assert all(read(cache / f"data/sft/{name}/manifest.json")["fingerprint"] == digest for name, digest in sources.items())
    for name, digest in fingerprints["tokenizer"].items():
        assert hashlib.sha256((cache / "tokenizer" / name).read_bytes()).hexdigest() == digest
    for name, digest in fingerprints["validation"].items():
        assert hashlib.sha256((root / "repo/data/val" / name).read_bytes()).hexdigest() == digest

    evaluation_path = cache / f"results/{arm}.json"
    predictions_path = cache / f"results/{arm}_outputs.jsonl"
    evaluation = read(evaluation_path)
    assert evaluation["model"] == f"sft:{arm}" and evaluation["summary"]["num_problems"] == 638
    assert evaluation["budget"]["total_flops"] == ledger["train_flops"] and evaluation["budget"]["within_budget"]
    assert evaluation["budget"]["sft_flops"] == sft["flops"] and evaluation["budget"]["pretrain_flops"] == parent["flops"]
    rows = prediction_rows(predictions_path)
    accuracies = []
    for subset, receipt in evaluation["summary"]["subsets"].items():
        selected = [row for key, row in rows.items() if "/".join(key[:2]) == subset]
        assert len(selected) == receipt["n"]
        accuracy = sum(row["correct"] for row in selected) / len(selected)
        assert math.isclose(accuracy, receipt["accuracy"], abs_tol=1e-12)
        accuracies.append(accuracy)
    score = evaluation["summary"]["final_score"]
    assert len(accuracies) == 4 and math.isclose(sum(accuracies) / 4, score, abs_tol=1e-12)

    optimizer = group_configuration(directory / f"optim_{step:06}_rank0.pt")
    expected_groups = read(root / "ranking/optimizer-evidence.json")["groups"]
    # JSON persists beta tuples as arrays. Compare their serialized representation.
    assert json.dumps(optimizer, sort_keys=True) == json.dumps(expected_groups, sort_keys=True)
    assert all(group["initial_lr"] == 0.016 for group in optimizer if group["kind"] == "muon")
    rng = np.random.default_rng(42)
    comparisons = {}
    for label, reference_root, name, reference_job in (
        ("FineWeb pre2394 replay", root, "pre2394", "5226975_1"),
        ("20/40/40 cooldown 0.25", root, "cd25", "5226975_0"),
        ("Mixed 60/40/0 matrix LR 0.02", root / "ranking", "fw60fm40-lr002", "5227196_1"),
    ):
        reference = read(reference_root / f"{name}.verified.json")
        ref_args = reference["metadata"]["user_config"]
        ignored = {"model_tag", "model_step", "output_tag"}
        assert {key: value for key, value in args.items() if key not in ignored} == {
            key: value for key, value in ref_args.items() if key not in ignored}
        assert reference["actual_steps"] == step and reference["evaluation"]["config"] == evaluation["config"]
        assert reference["evaluation"]["suite"] == evaluation["suite"] == "data/val"
        ref_score = reference["evaluation"]["summary"]["final_score"]
        estimate = paired(rows, prediction_rows(reference_root / f"nanochat/results/{name}_outputs.jsonl"), rng)
        assert math.isclose(estimate["delta_pp"], 100 * (score - ref_score), abs_tol=1e-10)
        comparisons[label] = {"score": ref_score, "job": reference_job, **estimate}

    for source, name in ((base_path, "base.metadata.json"), (meta_path, "checkpoint.metadata.json"),
                         (evaluation_path, "evaluation.json"), (predictions_path, "predictions.jsonl"),
                         (root / "fingerprints.json", "fingerprints.json")):
        shutil.copyfile(source, out / name)
    write(out / "optimizer-groups.json", optimizer)
    write(out / "comparison.json", {"job": job, "score": score, "requested_updates": args["num_iterations"],
                                    "actual_updates": step, "base_uid": parent["uid"], "ledger": ledger,
                                    "paired_draws": 20_000, "bootstrap_seed": 42, "comparisons": comparisons})
    (out / "checkpoint-path").write_text(str(checkpoint) + "\n", encoding="utf-8")

    analysis = (out / "analysis.txt").read_text(encoding="utf-8").split("\n\n", 1)[0]
    assert analysis in log
    report = ["# Front-loaded FineMath under Marin sl192 SFT", "",
              f"Kuma job `{job}` scored **{score:.4%}** on all 638 public validation items. "
              f"The dataset-driven loader stopped after **{step} updates** under the requested 1,120-update cap.", "",
              "| Comparison | Reference score | Front minus reference in pp [paired 95% interval] | Reference Slurm job |",
              "|---|---:|---:|---|"]
    for label, row in comparisons.items():
        low, high = row["interval_pp"]
        report.append(f"| {label} | {row['score']:.4%} | {row['delta_pp']:+.3f} [{low:+.3f}, {high:+.3f}] | `{row['job']}` |")
    report += ["", "Intervals use 20,000 paired resamples of the same validation items within the four equally weighted subsets. "
               "They condition on the trained checkpoints. The mixed 60/40/0 reference supplies the same-mixture comparison, "
               "with continuous document mixing in place of the front-loaded source schedule.", "",
               f"The ledger matched the shared base's full pretraining stage and UID `{parent['uid']}`. "
               f"The new SFT stage used {sft['tokens']:,} token positions and `{sft['flops']:.16g}` FLOPs. "
               f"Pretraining used `{parent['flops']:.16g}` FLOPs and cumulative training used `{ledger['train_flops']:.17g}` FLOPs. "
               "The four-L40S curriculum pretraining stage is inherited from the shared checkpoint. SFT used one L40S.", "",
               "The run used team commit `9796ab994331a7eabc27792091aedb5c76e2dd2d`, seed 42, the same four SFT fingerprints and tokenizer hashes, "
               "and fresh optimizer state with matched saved parameter-group settings. The geometry was 512 sequences of length 192 per update, "
               "with 32 sequences per microbatch and 16 microbatches per update.", "",
               "## `analyze.py`", "", "```text", analysis, "```", "",
               f"The final model is preserved on Kuma at `{checkpoint}`. The local weight copy is under `results/`. "
               "`SHA256SUMS` covers the compact evidence, and `model.sha256` records the weight checksum.", ""]
    (out / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Verified {job}: {step} updates, 638 items, {score:.8%}, {ledger['train_flops']:.17g} FLOPs")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
