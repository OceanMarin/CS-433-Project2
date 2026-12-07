"""Read real terminal optimizer payloads and verify the effective Marin settings."""

import math
from pathlib import Path
import sys

import torch

from verify import read, write


def group_configuration(path):
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    groups = []
    for group in payload["param_groups"]:
        fields = {key: value for key, value in group.items() if key != "params"}
        fields["parameter_count"] = len(group["params"])
        if group["kind"] == "muon":
            state = payload["state"][group["params"][0]]
            rows, columns = state["momentum_buffer"].shape[-2:]
            multiplier = max(1.0, rows / columns) ** 0.5
            fields["matrix_shape"] = [rows, columns]
            fields["shape_multiplier"] = multiplier
            fields["initial_effective_matrix_lr"] = group["initial_lr"] * multiplier
            fields["final_effective_matrix_lr"] = group["lr"] * multiplier
        groups.append(fields)
    return groups


def check(root):
    ranking = root / "ranking"
    standard = (ranking / "standard-job-id").read_text().strip()
    special = (ranking / "lr001-job-id").read_text().strip()
    initial = (root / "train-job-id").read_text().strip()
    trials = {"fw60fm40-lr002": (ranking, f"{standard}_1"), "fw60fm40-lr001": (ranking, f"{special}_0"),
              "fineweb": (ranking, f"{standard}_2"), "cd25": (root, f"{initial}_0"),
              "pre2394": (root, f"{initial}_1")}
    original = None
    comparable = None
    evidence = {}
    inherited = ("device_batch_size=32", "batch_size=512", "embedding_lr=0.3", "unembedding_lr=0.008")
    for arm, (directory, job) in trials.items():
        metadata = read(directory / f"{arm}.verified.json")["metadata"]
        step = metadata["step"]
        args = metadata["user_config"]
        log = (directory / "logs" / f"sft-{job}.out").read_text(encoding="utf-8")
        assert args["load_optimizer"] == 0 and args["init_lr_frac"] == 0.8
        assert all(f"Inherited {value} from pretrained checkpoint" in log for value in inherited)
        assert "Total batch size 98,304 => gradient accumulation steps: 16" in log
        expected = ("NOTE: --matrix-lr=0.02 overrides pretrained value of 0.01" if arm == "fw60fm40-lr001"
                    else "Inherited matrix_lr=0.02 from pretrained checkpoint")
        assert expected in log, (arm, expected)
        shared_args = {key: value for key, value in args.items() if key not in ("model_tag", "model_step", "output_tag", "matrix_lr")}
        if comparable is None:
            comparable = shared_args
        assert shared_args == comparable
        optimizer = directory / f"nanochat/chatsft_checkpoints/{arm}/optim_{step:06}_rank0.pt"
        groups = group_configuration(optimizer)
        if original is None:
            original = groups
        assert groups == original, arm
        assert all(math.isclose(group["initial_lr"], 0.016) for group in groups if group["kind"] == "muon")
        evidence[arm] = {"job": job, "step": step, "matrix_lr_evidence": expected, "group_config_matches_control": True}
    write(ranking / "optimizer-evidence.json", {"runs": evidence, "groups": original, "shared_sft_arguments": comparable})


if __name__ == "__main__":
    check(Path(sys.argv[1]))
