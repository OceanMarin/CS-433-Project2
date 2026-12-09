"""Check W25 input lineages and gate every RL checkpoint before evaluation."""

from decimal import Decimal
import json
from pathlib import Path
import sys

from combo_reference import SEEDS, evaluation, read
from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
from nanochat.rl import COST_PER_TOKEN, PROBLEM_SOURCES, SOURCES, excluded_problems
from scripts.evaluate import OFFICIAL_CONFIG
from scripts.plan_budget import build_model

CAP = 3_000_000_000_000_000_000
DOSES = {50: 3_200_000, 25: 5_000_000}
INTERMEDIATE_STEPS = (25, 50)
SCOUT = "SCOUTING ONLY, not submittable"


def metadata(root, seed, step):
    return read(root / f"nanochat/chatsft_checkpoints/t-s{seed}/meta_{step:06d}.json")


def verified_evaluation(stem, model, ledger):
    receipt, groups = evaluation(
        stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
        OFFICIAL_CONFIG, ledger["train_flops"],
    )
    assert receipt["model"] == model and receipt["suite"] == "data/val"
    return receipt, groups


def prepare(root, parent):
    model = build_model({"depth": 14})
    per_position = model.estimate_flops()
    pre_update = per_position * 524_288
    sft_update = per_position * 98_304
    plan_cost = Decimal(str(COST_PER_TOKEN)) * per_position

    def plan(pre, parent_updates, tail, dose):
        start = pre * pre_update + (parent_updates + tail) * sft_update
        projected = start + int(dose * plan_cost)
        assert projected <= CAP
        return dict(pretrain_updates=pre, parent_updates=parent_updates, tail_updates=tail,
                    code_tokens=dose, start_flops=start, available_flops=CAP-start,
                    projected_total_flops=projected, projected_margin_flops=CAP-projected)

    options = {
        "tail75": plan(4737, 1416, 75, 1_600_000),
        "tail50": plan(4737, 1416, 50, DOSES[50]),
        "tail25": plan(4737, 1416, 25, DOSES[25]),
        "shorter_parent": plan(4737, 1150, 75, 20_000_000),
        "shorter_pretrain": plan(4685, 1416, 75, 20_000_000),
    }
    for seed in SEEDS:
        tag = f"t-s{seed}"
        old = metadata(root, seed, 75)
        common = old["compute_ledger"]["stages"][:2]
        for tail in (25, 50, 75):
            meta = metadata(root, seed, tail)
            ledger = meta["compute_ledger"]
            pre, sft, end = ledger["stages"]
            assert meta["step"] == tail and vars(model.config) == meta["model_config"]
            assert ledger["stages"][:2] == common
            assert (pre["stage"], sft["stage"], end["stage"]) == ("base_train", "sft", "sft")
            assert (pre["step"], sft["step"], end["step"]) == (4737, 1416, tail)
            assert pre["mixture"] == {"fineweb": 0.2, "finemath_fullbudget": 0.4,
                                      "codeparrot_fullbudget": 0.4}
            assert sft["mixture"] == "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
            assert end["mixture"] == "gsm8k:16,mbpp:8,tinygsm:0.125"
            assert sft["parent"] == "base:d14:4737" and end["parent"] == f"sft:double-s{seed}:1416"
            assert meta["user_config"]["init_lr_frac"] == 0.4
            for stage, positions in zip((pre, sft, end), (524_288, 98_304, 98_304)):
                assert stage["tokens"] == stage["step"] * positions
                assert stage["flops"] == per_position * stage["tokens"]
            assert ledger["train_flops"] == options[f"tail{tail}"]["start_flops"]
            if tail in (50, 75):
                verified_evaluation(parent / f"results/{tag}-{tail}", f"sft:{tag}:{tail}", ledger)
    data = fingerprints(SOURCES["code"], "rl")
    for source in data:
        manifest = read_manifest(source, "rl")
        assert manifest["spec"] == PROBLEM_SOURCES[source]
        assert manifest["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))
    print(json.dumps({"flops_per_position": per_position, "pretrain_update_flops": pre_update,
                      "sft_update_flops": sft_update, "planner_flops_per_rl_token": str(plan_cost),
                      "rl_fingerprints": data, "options": options}, indent=2))


def rl_checkpoints(root, tail, seed):
    start = metadata(root, seed, tail)
    before = start["compute_ledger"]
    tag = f"t-s{seed}"
    checkpoint_dir = root / f"arms/t{tail}/nanochat/chatrl_checkpoints/{tag}"
    planned_sources = read(root / "preflight.json")["rl_fingerprints"]
    checkpoints = {}
    for path in sorted(checkpoint_dir.glob("meta_*.json")):
        step = int(path.stem.split("_")[1])
        meta = read(path)
        ledger = meta["compute_ledger"]
        stage = ledger["stages"][-1]
        assert ledger["stages"][:-1] == before["stages"]
        assert meta["model_config"] == start["model_config"]
        assert stage["stage"] == "rl" and stage["step"] == step
        assert stage["parent"] == f"sft:{tag}:{tail}" and stage["model_tag"] == tag
        assert stage["data"] == {"rl": planned_sources}
        assert stage["math_tokens"] == 0 and stage["code_tokens"] > 0
        assert stage["flops"] >= stage["rollout_flops"] > 0
        assert ledger["train_flops"] == before["train_flops"] + stage["flops"]
        assert path.with_name(f"model_{step:06d}.pt").stat().st_size > 0
        checkpoints[step] = ledger
    return checkpoints


def selection(checkpoints, tail):
    final = max(checkpoints)
    assert checkpoints[final]["stages"][-1]["code_tokens"] >= DOSES[tail]
    candidates = [(f"step-{step}", step) for step in INTERMEDIATE_STEPS if step < final]
    assert all(step in checkpoints for _, step in candidates)
    candidates.append(("final", final))
    return [(label, step) for label, step in candidates if checkpoints[step]["train_flops"] <= CAP]


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "dose":
        print(DOSES[int(args[0])])
    elif command == "prepare":
        prepare(*map(Path, args))
    elif command == "select":
        directory, tail, seed = Path(args[0]), int(args[1]), int(args[2])
        checkpoints = rl_checkpoints(directory, tail, seed)
        for step, ledger in checkpoints.items():
            if ledger["train_flops"] > CAP:
                print(f"{SCOUT}: tail {tail}, seed {seed}, RL step {step}, "
                      f"{ledger['train_flops']:.0f} FLOPs", file=sys.stderr)
        for label, step in selection(checkpoints, tail):
            print(label, step)
    else:
        raise SystemExit(f"Unknown action {command}")
