"""Verify matched inputs and full official evaluations on Kuma."""

import hashlib
import json
import math
from pathlib import Path
import shutil
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_inputs(corpus, experiment):
    config = read(experiment / "data.json")
    control = read(experiment / "control/sft.metadata.json")
    control_stages = control["compute_ledger"]["stages"]
    reference = {kind: stage["data"][kind] for kind, stage in zip(("pretrain", "sft"), control_stages)}
    suite_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in Path("data/val").glob("*.jsonl")}
    fingerprints = {}
    for kind in ("pretrain", "sft"):
        fingerprints[kind] = {}
        for name, spec in config[kind].items():
            parent = corpus / "data" if kind == "pretrain" else corpus / "data/sft"
            source = parent / name / "manifest.json"
            manifest = read(source)
            assert manifest["spec"] == spec, (name, manifest["spec"], spec)
            assert manifest["data_flops"] == 0
            assert {item["file"]: item["sha256"] for item in manifest["decontamination"]["suites"]} == suite_hashes
            assert manifest["counts"]["train"] > 0
            fingerprint = manifest["fingerprint"]
            if name in reference[kind]:
                assert fingerprint == reference[kind][name]
            fingerprints[kind][name] = fingerprint
            shutil.copyfile(source, experiment / "manifests" / f"{name}.json")
    fingerprints["tokenizer"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sorted((corpus / "tokenizer").iterdir()) if path.is_file()}
    fingerprints["validation"] = suite_hashes
    write(experiment / "fingerprints.json", fingerprints)


def verify_result(arm, experiment, checkpoint_dir, phase):
    results = experiment / arm
    control = experiment / "control"
    reference = read(control / "sft.evaluation.json")
    evaluation = read(results / f"{phase}.evaluation.json")
    meta = read(checkpoint_dir / ("meta_002457.json" if phase == "base" else "meta_000147.json"))
    base_meta = meta if phase == "base" else read(results / "base.metadata.json")
    control_sft = read(control / "sft.metadata.json")
    control_base = read(control / "base.metadata.json")
    expected_mixture = {"fineweb": 1.0} if arm == "control" else read(experiment / f"{arm}.json")["sources"]
    inputs = read(experiment / "fingerprints.json")
    assert base_meta["model_config"] == control_base["model_config"]
    assert {k: v for k, v in base_meta["user_config"].items() if k not in {"mixture", "init_seed"}} == {
        k: v for k, v in control_base["user_config"].items() if k not in {"mixture", "init_seed"}}
    if phase == "sft":
        assert meta["model_config"] == control_sft["model_config"]
        assert meta["user_config"] == control_sft["user_config"]

    ledger = meta["compute_ledger"]
    stages = ledger["stages"]
    assert [(stage["stage"], stage["step"]) for stage in stages] == (
        [("base_train", 2457)] if phase == "base" else [("base_train", 2457), ("sft", 147)])
    assert stages[0]["mixture"] == expected_mixture
    assert stages[0]["init_from"] is None
    assert stages[0]["data"]["pretrain"] == {name: inputs["pretrain"][name] for name in expected_mixture}
    assert stages[0]["flops"] <= 1e18
    if phase == "sft":
        assert stages[:1] == base_meta["compute_ledger"]["stages"]
        assert stages[1]["data"]["sft"] == inputs["sft"]
    for stage in stages:
        assert stage["tokens"] == stage["step"] * 524_288
        assert math.isclose(stage["flops"], stage["step"] * 405_721_225_101_312, rel_tol=1e-12)

    assert evaluation["config"] == reference["config"]
    assert evaluation["suite"] == reference["suite"] == "data/val"
    assert evaluation["budget"]["total_flops"] == ledger["train_flops"]
    assert evaluation["budget"]["data_flops"] == 0 and evaluation["budget"]["within_budget"]
    rows = [json.loads(line) for line in (results / f"{phase}.predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    reference_keys = {(r["id"], r["family"], r["subset"]) for r in
                      map(json.loads, (control / "sft.predictions.jsonl").read_text(encoding="utf-8").splitlines())}
    assert len(rows) == len(reference_keys) == evaluation["summary"]["num_problems"] == 638
    assert {(r["id"], r["family"], r["subset"]) for r in rows} == reference_keys
    subset_scores = []
    for subset, reference_subset in reference["summary"]["subsets"].items():
        subset_rows = [row for row in rows if f'{row["family"]}/{row["subset"]}' == subset]
        subset_result = evaluation["summary"]["subsets"][subset]
        assert len(subset_rows) == subset_result["n"] == reference_subset["n"]
        assert all(type(row["correct"]) is bool for row in subset_rows)
        accuracy = sum(row["correct"] for row in subset_rows) / len(subset_rows)
        assert math.isclose(accuracy, subset_result["accuracy"], abs_tol=1e-12)
        subset_scores.append(accuracy)
    assert math.isclose(sum(subset_scores) / 4, evaluation["summary"]["final_score"], abs_tol=1e-12)
    if arm != "control":
        write(results / f"{phase}.metadata.json", meta)
    write(results / f"{phase}.ledger.json", ledger)
    print(f"Verified {arm} {phase}: {evaluation['summary']['final_score']:.6%}, 638 items, {ledger['train_flops']:.16g} FLOPs")


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        verify_inputs(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        _, _, arm, experiment, checkpoint_dir, phase = sys.argv
        verify_result(arm, Path(experiment), Path(checkpoint_dir), phase)
