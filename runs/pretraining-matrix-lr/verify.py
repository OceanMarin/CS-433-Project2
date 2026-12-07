"""Check matched training artifacts and official item scores for the matrix-LR sweep."""

import json
import math
from pathlib import Path
import re
import sys


STEPS = {"base": 2457, "sft": 147}
BASE_FLOPS = 9.968570500739236e17
SFT_FLOPS = 5.964102008989286e16
GEOMETRY = {"device_batch_size": 32, "max_seq_len": 1024, "total_batch_size": 524288}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def checkpoint(root, phase):
    subdir = "base_checkpoints" if phase == "base" else "chatsft_checkpoints"
    return root / subdir / "d12"


def training(control, result, phase, rate):
    step = STEPS[phase]
    directory = checkpoint(result, phase)
    metadata = read(directory / f"meta_{step:06d}.json")
    reference = read(control / f"{phase}.metadata.json")
    issues = [line for line in (result / f"{phase}.training.log").read_text().splitlines()
              if re.search(r"\b(?:loss|bpb):\s*[-+]?(?:nan|inf)\b", line, re.I)]
    if issues or not math.isfinite(metadata["val_bpb"]):
        write(result / f"{phase}.divergence.json",
              {"stage": phase, "matrix_lr": rate, "first_nonfinite_log": issues[:1],
               "nonfinite_log_lines": len(issues), "final_val_bpb": str(metadata["val_bpb"])})
        raise ValueError(f"Non-finite {phase} training metrics for {result.name}")

    assert metadata["step"] == reference["step"] == step
    assert metadata["model_config"] == reference["model_config"]
    assert {key: metadata[key] for key in GEOMETRY} == GEOMETRY
    expected_config = reference["user_config"].copy()
    if phase == "base":
        expected_config.update(matrix_lr=rate, mixture=str(result.parent / "runner/60-40-0.json"))
        assert metadata["mixture"] == reference["mixture"]
        assert metadata["dataloader_state_dict"] == reference["dataloader_state_dict"]
    else:
        verified_lr = read(result / "sft-lr-before-training.json")
        assert verified_lr["actual_candidate"] and verified_lr["checked_ranks"] == [0, 1, 2, 3]
        assert verified_lr["candidate_rates"] == [rate]
        expected_config.update(matrix_lr=0.02, embedding_lr=0.3, unembedding_lr=0.008,
                               model_step=2457, max_seq_len=1024)
    assert metadata["user_config"] == expected_config

    ledger = metadata["compute_ledger"]
    stages = ledger["stages"]
    historical = reference["compute_ledger"]["stages"]
    assert len(stages) == len(historical) == (1 if phase == "base" else 2)
    for index, (stage, historical_stage) in enumerate(zip(stages, historical)):
        for key in ("stage", "step", "tokens", "mixture", "data"):
            assert stage[key] == historical_stage[key], (phase, key)
        assert stage["tokens"] == stage["step"] * GEOMETRY["total_batch_size"]
        assert math.isclose(stage["flops"], (BASE_FLOPS, SFT_FLOPS)[index], rel_tol=1e-12)
    assert stages[0]["init_from"] is None
    assert math.isclose(ledger["train_flops"], BASE_FLOPS + (SFT_FLOPS if phase == "sft" else 0), rel_tol=1e-12)
    if phase == "sft":
        assert stages[:1] == read(result / "base.ledger.json")["stages"]
        assert stages[1]["parent"] == "base:d12:2457"
        from lr_check import load_shard

        for rank in range(4):
            groups = load_shard(directory, step, rank)["param_groups"]
            for group, restored in zip(groups, verified_lr["group_settings_after_restore"], strict=True):
                assert group["kind"] == restored["kind"]
                assert group["initial_lr"] == restored["initial_lr"]
                assert group["lr"] == restored["initial_lr"] * verified_lr["lr_multipliers"][-1]
    for filename in [f"model_{step:06d}.pt", *(f"optim_{step:06d}_rank{rank}.pt" for rank in range(4))]:
        assert (directory / filename).stat().st_size > 0
    write(result / f"{phase}.metadata.json", metadata)
    write(result / f"{phase}.ledger.json", ledger)


def predictions(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 638 and all(type(row["correct"]) is bool for row in rows)
    items = {(f"{row['family']}/{row['subset']}", row["id"]): row["correct"] for row in rows}
    assert len(items) == 638
    return items


def evaluation(control, result, phase):
    reference = read(control / f"{phase}.evaluation.json")
    actual = read(result / f"{phase}.evaluation.json")
    ledger = read(result / f"{phase}.ledger.json")
    assert actual["config"] == reference["config"]
    assert actual["suite"] == reference["suite"] == "data/val"
    assert actual["budget"]["total_flops"] == ledger["train_flops"]
    assert actual["budget"]["data_flops"] == 0 and actual["budget"]["within_budget"]
    summary = actual["summary"]
    assert summary["num_problems"] == 638
    assert summary["subsets"].keys() == reference["summary"]["subsets"].keys()
    items = predictions(result / f"{phase}.predictions.jsonl")
    assert items.keys() == predictions(control / f"{phase}.predictions.jsonl").keys()
    accuracies = []
    for name, subset in summary["subsets"].items():
        correct = [score for (group, _), score in items.items() if group == name]
        assert len(correct) == subset["n"] == reference["summary"]["subsets"][name]["n"]
        accuracy = sum(correct) / len(correct)
        assert math.isclose(accuracy, subset["accuracy"], abs_tol=1e-12)
        accuracies.append(accuracy)
    assert len(accuracies) == 4
    assert math.isclose(sum(accuracies) / 4, summary["final_score"], abs_tol=1e-12)


if __name__ == "__main__":
    _, mode, control, result, phase, *args = sys.argv
    if mode == "training":
        training(Path(control), Path(result), phase, float(args[0]))
    elif mode == "evaluation":
        evaluation(Path(control), Path(result), phase)
    else:
        raise ValueError(mode)
