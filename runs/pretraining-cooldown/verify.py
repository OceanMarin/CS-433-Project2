"""Verify provenance, matched configurations, ledgers, and official predictions."""

import hashlib
import json
import math
from pathlib import Path
import sys


ARMS = {"fineweb": "control", "20-40-40": "20-40-40"}
PHASES = {"base": 2457, "sft": 147}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predictions(path):
    keyed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["family"], row["subset"], row["id"])
        assert key not in keyed and type(row["correct"]) is bool, (path, key)
        keyed[key] = int(row["correct"])
    assert len(keyed) == 638, path
    return keyed


def verify_evaluation(directory, phase, ledger):
    evaluation = read(directory / f"{phase}.evaluation.json")
    summary = evaluation["summary"]
    budget = evaluation["budget"]
    rows = predictions(directory / f"{phase}.predictions.jsonl")
    assert evaluation["suite"] == "data/val" and summary["num_problems"] == len(rows)
    assert budget["within_budget"] and budget["data_flops"] == 0
    assert budget["total_flops"] == ledger["train_flops"]
    groups = {}
    for (family, subset, _), correct in rows.items():
        groups.setdefault(f"{family}/{subset}", []).append(correct)
    assert groups.keys() == summary["subsets"].keys()
    assert sorted(map(len, groups.values())) == [91, 147, 200, 200]
    for key, values in groups.items():
        recorded = summary["subsets"][key]
        assert recorded["n"] == len(values)
        assert math.isclose(recorded["accuracy"], sum(values) / len(values), abs_tol=1e-12)
    score = sum(sum(values) / len(values) for values in groups.values()) / len(groups)
    assert math.isclose(summary["final_score"], score, abs_tol=1e-12)
    return evaluation["config"], rows.keys()


def preflight(root, historical, archive):
    runner = historical / "runner"
    fingerprints = read(runner / "fingerprints.json")
    validation = {path.name: sha256(path) for path in Path("data/val").glob("*.jsonl")}
    assert validation == fingerprints["validation"]
    tokenizer = historical / "corpus/tokenizer"
    for directory in (tokenizer, archive / "tokenizer", archive / "base/tokenizer"):
        assert {name: sha256(directory / name) for name in fingerprints["tokenizer"]} == fingerprints["tokenizer"]
    for kind, prefix in (("pretrain", "data"), ("sft", "data/sft")):
        for name, expected in fingerprints[kind].items():
            directory = historical / "corpus" / prefix / name
            manifest = read(directory / "manifest.json")
            assert manifest == read(runner / "manifests" / f"{name}.json")
            assert manifest["fingerprint"] == expected and manifest["data_flops"] == 0
            assert {item["file"]: item["sha256"] for item in manifest["decontamination"]["suites"]} == validation
            for output in manifest["outputs"]:
                assert (directory / output["file"]).stat().st_size == output["bytes"]

    receipts = {}
    for line in (root / "control-job-receipts.psv").read_text().splitlines():
        job, state, status, allocation = line.split("|")
        assert state == "COMPLETED" and status == "0:0" and "gres/gpu:nvidia_l40s=4" in allocation.split(",")
        receipts[job] = allocation
    assert receipts.keys() == {"5184157_147", "5221211_1", "5221211_2"}

    mixture_configs = {"fineweb": Path("configs/mixtures/baseline.json"), "20-40-40": root / "20-40-40.json"}
    assert read(mixture_configs["20-40-40"]) == read(runner / "20-40-40.json")
    certificate = {"fingerprints": fingerprints, "controls": {}, "control_allocations": receipts, "seed": 42}
    evaluation_protocol = None
    for arm, historical_arm in ARMS.items():
        directory = runner / historical_arm
        expected_mix = read(mixture_configs[arm])["sources"]
        certificate["controls"][arm] = {}
        for phase, step in PHASES.items():
            reference = read(directory / f"{phase}.metadata.json")
            checkpoint = (archive / "base" if phase == "base" else archive) if arm == "fineweb" else (
                historical / arm / ("base_checkpoints/d12" if phase == "base" else "chatsft_checkpoints/d12")
            )
            assert reference == read(checkpoint / f"meta_{step:06d}.json")
            args = reference["user_config"]
            ledger = reference["compute_ledger"]
            stages = ledger["stages"]
            assert args["num_iterations"] == reference["step"] == step
            assert args["device_batch_size"] == 32 and args["batch_size"] == 512
            assert stages[0]["mixture"] == expected_mix and stages[0]["init_from"] is None
            assert stages[0]["data"]["pretrain"] == {name: fingerprints["pretrain"][name] for name in expected_mix}
            if phase == "base":
                assert args["warmdown_ratio"] == 0.65 and args["resume_from_step"] == -1
                assert args["depth"] == 12 and args["max_seq_len"] == 1024 and args["window_pattern"] == "L"
            else:
                assert args["fixed_steps"] and args["load_optimizer"] == 1 and args["source"] == "base"
                assert args["mixture"] == "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
                assert stages[1]["data"]["sft"] == fingerprints["sft"]
            assert [(stage["stage"], stage["step"]) for stage in stages] == (
                [("base_train", 2457)] if phase == "base" else [("base_train", 2457), ("sft", 147)]
            )
            protocol = verify_evaluation(directory, phase, ledger)
            if evaluation_protocol is None:
                evaluation_protocol = protocol
            assert protocol == evaluation_protocol
            certificate["controls"][arm][phase] = args
    controls = certificate["controls"]
    assert controls["fineweb"]["sft"] == controls["20-40-40"]["sft"]
    assert {key: val for key, val in controls["fineweb"]["base"].items() if key != "mixture"} == {
        key: val for key, val in controls["20-40-40"]["base"].items() if key != "mixture"
    }
    write(root / "preflight.json", certificate)
    print("Verified historical effective arguments, checkpoint provenance, validation suite, and cache fingerprints.")


def verify_result(root, historical, arm, phase, checkpoint):
    reference_dir = historical / "runner" / ARMS[arm]
    reference = read(reference_dir / f"{phase}.metadata.json")
    result = read(checkpoint)
    expected = reference["user_config"].copy()
    assert result["step"] == reference["step"] == PHASES[phase]
    assert result["model_config"] == reference["model_config"]
    if phase == "base":
        expected["warmdown_ratio"] = 0.25
        if arm == "20-40-40":
            expected["mixture"] = str(root / "20-40-40.json")
    assert result["user_config"] == expected, (result["user_config"], expected)
    ledger = result["compute_ledger"]
    baseline = reference["compute_ledger"]
    assert ledger["train_flops"] == baseline["train_flops"]
    assert len(ledger["stages"]) == len(baseline["stages"])
    for stage, control in zip(ledger["stages"], baseline["stages"]):
        for field in ("stage", "step", "tokens", "flops", "data", "mixture"):
            assert stage[field] == control[field], (field, stage, control)
        assert stage["tokens"] == stage["step"] * 524_288
        assert math.isclose(stage["flops"], stage["step"] * 405_721_225_101_312, rel_tol=1e-12)
    if phase == "base":
        assert ledger["stages"][0]["init_from"] is None
        assert result["dataloader_state_dict"] == reference["dataloader_state_dict"]
    else:
        assert ledger["stages"][:1] == read(root / arm / "base.ledger.json")["stages"]
    assert verify_evaluation(root / arm, phase, ledger) == verify_evaluation(reference_dir, phase, baseline)
    write(root / arm / f"{phase}.metadata.json", result)
    write(root / arm / f"{phase}.ledger.json", ledger)
    print(f"Verified {arm} {phase}, 638 items and {ledger['train_flops']:.16g} FLOPs")


if __name__ == "__main__":
    command, root, historical, *args = sys.argv[1:]
    if command == "preflight":
        preflight(Path(root), Path(historical), Path(args[0]))
    else:
        assert command == "result"
        arm, phase, checkpoint = args
        verify_result(Path(root), Path(historical), arm, phase, Path(checkpoint))
