"""Validate the runner's inputs, training budget, and checkpoint lineage."""

import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from schedule_train import Annealing, FINAL, INITIAL, STEPS, SWITCH, scheduled_loader

PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
PARENT_STEPS = 1742
BASE_POSITIONS = 524_288
SFT_POSITIONS = 98_304
BUDGET = 3e18


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def equal(left, right):
    assert math.isclose(left, right, rel_tol=1e-14), (left, right)


def preflight(root, w2):
    import torch
    from nanochat import dataloader
    from nanochat.datapipe import fingerprints
    from nanochat.inference import MeteredLM
    from nanochat.tokenizer import get_tokenizer
    from scripts.evaluate import OFFICIAL_CONFIG
    from scripts.plan_budget import build_model
    from tasks.eval_suite import load_suite
    from tasks.registry import mixture_sources

    inputs = read(w2 / "inputs.json")
    for path, expected in {
        **{Path("data/val") / k: v for k, v in inputs["validation"].items()},
        **{root / "nanochat/tokenizer" / k: v for k, v in inputs["tokenizer"].items()},
    }.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    assert fingerprints(INITIAL, "pretrain") == inputs["pretrain"]
    assert fingerprints(mixture_sources(PARENT_MIX), "sft") == inputs["sft"]
    for name in INITIAL:
        for split in ("train", "val"):
            assert list((root / "nanochat/data" / name / split).glob("*.parquet"))

    tokenizer = get_tokenizer()
    lm = SimpleNamespace(tokenizer=tokenizer)
    items = load_suite("data/val")
    lengths = [len(MeteredLM.render_chat(lm, item["question"])) for item in items]
    assert len(lengths) == 638 and max(lengths) + OFFICIAL_CONFIG["max_new_tokens"] <= 1024
    assert all(length + OFFICIAL_CONFIG["max_new_tokens"] > 512 for length in lengths)

    native = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    adapted = scheduled_loader(native)
    mix = list(INITIAL.items())
    kwargs = {"device": "cpu", "buffer_size": 100, "tokenizer_batch_size": 16}
    control = native(tokenizer, 4, 1024, "train", mix, **kwargs)
    audits = {}

    def audit(label, tokens, sources, buffer_count):
        audits[label] = dict(tokens)

    annealing = Annealing(4, 36, audit)
    candidate = adapted(tokenizer, 4, 1024, "train", mix, schedule=annealing, **kwargs)
    for _ in range(4):
        x, y, state = next(candidate)
        ref_x, ref_y, ref_state = next(control)
        assert state == ref_state and torch.equal(x, ref_x) and torch.equal(y, ref_y)
    for _ in range(33):
        next(candidate)
    assert audits["final"]["fineweb"] == audits["boundary"]["fineweb"]
    for source in FINAL:
        assert audits["final"][source] > audits["boundary"][source]

    model = build_model({"depth": 12, "max_seq_len": 1024, "window_pattern": "L"})
    unit = model.estimate_flops()
    pretrain = STEPS * BASE_POSITIONS * unit
    equal(pretrain, read(w2 / "budget-preflight.json")["d12"]["pretrain_flops"])
    by_step = {step: pretrain + (PARENT_STEPS + step) * SFT_POSITIONS * unit for step in (75, 100)}
    assert by_step[100] <= BUDGET
    receipt = {"flops_per_position": unit, "pretrain_flops": pretrain,
               "projected_combo_totals": by_step, "parent_steps": PARENT_STEPS,
               "prompt_lengths": {"count": len(lengths), "min": min(lengths), "max": max(lengths),
                                  "official_max_new_tokens": OFFICIAL_CONFIG["max_new_tokens"]},
               "pretrain_sources": inputs["pretrain"], "sft_sources": inputs["sft"],
               "cpu_loader_check": audits}
    (root / "preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


def base(root):
    directory = root / "nanochat/base_checkpoints/anneal"
    plan = read(root / "preflight.json")
    for step in (*range(1000, STEPS, 1000), STEPS):
        assert (directory / f"model_{step:06d}.pt").stat().st_size > 0
        for rank in range(4):
            assert (directory / f"optim_{step:06d}_rank{rank}.pt").stat().st_size > 0
        meta = read(directory / f"meta_{step:06d}.json")
        ledger = meta["compute_ledger"]
        equal(ledger["train_flops"], step * BASE_POSITIONS * plan["flops_per_position"])
        stage, = ledger["stages"]
        assert stage["data"]["pretrain"] == plan["pretrain_sources"]
        expected = [{"updates": min(step, SWITCH), "source_weights": INITIAL}]
        if step > SWITCH:
            expected.append({"updates": step - SWITCH, "source_weights": FINAL})
        assert stage["mixture_schedule"] == expected

    for rank in range(4):
        initial = read(root / f"boundary-rank{rank}.json")["fetched_tokens"]
        final = read(root / f"final-rank{rank}.json")["fetched_tokens"]
        assert final["fineweb"] == initial["fineweb"]
        delta = {source: final[source] - initial[source] for source in FINAL}
        for source, weight in FINAL.items():
            assert abs(delta[source] / sum(delta.values()) - weight) < 0.005, delta


def parent(root, tag):
    directory = root / "nanochat"
    plan = read(root / "preflight.json")
    base_stages = read(directory / "base_checkpoints/anneal/meta_006977.json")["compute_ledger"]["stages"]
    parent_path = directory / "chatsft_checkpoints" / tag
    assert sorted(parent_path.glob("meta_*.json"))[-1].name == "meta_001742.json"
    meta = read(parent_path / "meta_001742.json")
    ledger = meta["compute_ledger"]
    assert ledger["stages"][:-1] == base_stages
    stage = ledger["stages"][-1]
    assert stage["data"]["sft"] == plan["sft_sources"] and stage["mixture"] == PARENT_MIX
    assert stage["tokens"] == PARENT_STEPS * SFT_POSITIONS
    assert meta["user_config"]["num_iterations"] == 2220 and meta["user_config"]["load_optimizer"] == 0
    equal(ledger["train_flops"] + 100 * SFT_POSITIONS * plan["flops_per_position"],
          plan["projected_combo_totals"]["100"])
    assert plan["projected_combo_totals"]["100"] <= BUDGET


if __name__ == "__main__":
    operation, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    if operation == "preflight":
        preflight(root, Path(args[0]))
    elif operation == "base":
        base(root)
    elif operation == "parent":
        parent(root, args[0])
    else:
        raise ValueError(operation)
