"""Verify inputs, checkpoint lineage, and the prespecified BPB selection."""

import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from average_train import LateAverages, STEPS, VARIANTS, patched_source
from d14_verify import BUDGET, FINAL, PARENT, PARENT_CAP, POSITIONS, SFT_POSITIONS, TAIL, W2, W2_BASE, read, verify_sft
from resume_loader import PackingBoundary, adapted_loader


MIXTURE = {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
SEEDS = (1, 2, 42)


def checkpoint_smoke(config):
    from nanochat.checkpoint_manager import build_model, save_checkpoint
    from nanochat.gpt import GPT, GPTConfig

    tiny = {**config, "n_layer": 1, "n_head": 1, "n_kv_head": 1, "n_embd": 128}
    model = GPT(GPTConfig(**tiny))
    model.init_weights()
    averages = LateAverages()
    ledger = {"train_flops": 123.0}
    with TemporaryDirectory(dir=Path(__file__).parent.parent) as temp:
        raw = Path(temp) / "raw"
        with torch.no_grad():
            for lag in range(600, -1, -25):
                model.resid_lambdas.fill_(lag)
                averages.observe(STEPS - lag, model)
        state = model.state_dict()
        meta = {"model_config": tiny, "step": STEPS, "compute_ledger": ledger, "val_bpb": 0.9}
        save_checkpoint(raw, STEPS, state, None, meta)
        averages.save(save_checkpoint, raw, STEPS, state, meta)
        assert state["resid_lambdas"].item() == 0
        for tag in VARIANTS:
            loaded, _, receipt = build_model(raw.with_name(tag), STEPS, torch.device("cpu"), "train")
            assert receipt["compute_ledger"] == ledger and receipt["val_bpb"] is None
            target = {"mean200": 100, "mean600": 300,
                      "exp100": sum(lag * 2 ** (-lag / 100) for lag in range(0, 601, 25)) /
                      sum(2 ** (-lag / 100) for lag in range(0, 601, 25))}[tag]
            assert math.isclose(loaded.resid_lambdas.item(), target, abs_tol=1e-4)


def packing_smoke(root):
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as native
    from nanochat.tokenizer import get_tokenizer

    boundary = PackingBoundary()
    loader = adapted_loader(boundary)
    args = (get_tokenizer(), 4, 128, "train", list(MIXTURE.items()))
    options = {"device": "cpu", "buffer_size": 23, "tokenizer_batch_size": 7}
    original = native(*args, **options)
    uninterrupted = loader(*args, **options)
    with TemporaryDirectory(dir=root) as temp:
        for index in range(24):
            expected_x, expected_y, _ = next(original)
            live_x, live_y, _ = next(uninterrupted)
            assert torch.equal(live_x, expected_x) and torch.equal(live_y, expected_y)
            if index not in {0, 5, 12, 23}:
                continue
            boundary.save(temp, index)
            restored = PackingBoundary.load(temp, index)
            replay = adapted_loader(PackingBoundary())(*args, **options, resume_state_dict=restored)
            replay_x, replay_y, _ = next(replay)
            assert torch.equal(replay_x, expected_x) and torch.equal(replay_y, expected_y)
            replay_x, replay_y, _ = next(replay)
            next_x, next_y, _ = next(original)
            assert torch.equal(replay_x, next_x) and torch.equal(replay_y, next_y)
            live_x, live_y, _ = next(uninterrupted)
            assert torch.equal(live_x, next_x) and torch.equal(live_y, next_y)


def plan(root):
    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from tasks.registry import mixture_sources
    from trainer import adapted_source

    patched_source(Path("scripts/base_train.py"))
    adapted_source(Path("scripts/chat_sft.py"))
    expected = read(W2 / "inputs.json")
    assert fingerprints(MIXTURE, "pretrain") == expected["pretrain"]
    assert fingerprints(mixture_sources(PARENT), "sft") == expected["sft"]
    tail_data = fingerprints(mixture_sources(TAIL), "sft")
    for scope, directory in (("tokenizer", W2 / "corpus/tokenizer"), ("validation", Path("data/val"))):
        for name, digest in expected[scope].items():
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
    reference = read(W2_BASE / "meta_004737.json")
    config = reference["model_config"]
    with torch.device("meta"):
        per_position = int(GPT(GPTConfig(**config)).estimate_flops())
    pretrain_flops = per_position * STEPS * POSITIONS
    sft_update = per_position * SFT_POSITIONS
    cap = min(2220, (BUDGET - pretrain_flops) // sft_update - 100)
    assert cap == PARENT_CAP
    assert pretrain_flops == read(W2 / "budget-preflight.json")["d14"]["pretrain_flops"]
    assert reference["compute_ledger"]["train_flops"] == float(pretrain_flops)
    for seed in SEEDS:
        checkpoint_root = FINAL / "nanochat/chatsft_checkpoints"
        parent_receipt = read(checkpoint_root / f"double-s{seed}/meta_001416.json")
        tail_receipt = read(checkpoint_root / f"t-s{seed}/meta_000100.json")
        expected_sft = {**expected, "model_config": config, "sft_flops_per_update": sft_update}
        parent_ledger = verify_sft(parent_receipt, reference["compute_ledger"], expected_sft,
                                   PARENT, expected["sft"], f"base:d14:{STEPS}", 2220, cap, 0.8)
        verify_sft(tail_receipt, parent_ledger, expected_sft, TAIL, tail_data,
                   f"sft:double-s{seed}:{cap}", 150, 100, 0.4)
    checkpoint_smoke(config)
    packing_smoke(root)
    return {**expected, "tail_data": tail_data, "model_config": config, "flops_per_position": per_position,
            "pretrain_flops": pretrain_flops, "sft_flops_per_update": sft_update, "parent_stop_cap": cap,
            "training_flops_at_cap": pretrain_flops + (cap + 100) * sft_update,
            "checkpoint_smoke": "passed", "packing_resume_smoke": "passed"}


def bases(root):
    expected = read(root / "preflight.json")
    reference = read(W2_BASE / "meta_004737.json")
    directory = root / "pretrain/nanochat/base_checkpoints"
    meta_name = f"meta_{STEPS:06}.json"
    raw = read(directory / "raw" / meta_name)
    for key in ("step", "model_config", "mixture", "max_seq_len", "batch_size", "total_batch_size"):
        assert raw[key] == reference[key], key
    for key, value in reference["user_config"].items():
        if key not in {"mixture", "model_tag", "resume_from_step"}:
            assert raw["user_config"][key] == value, key
    assert raw["user_config"]["resume_from_step"] in {-1, 1000, 2000, 3000, 4000}
    ledger = raw["compute_ledger"]
    stage, = ledger["stages"]
    assert stage["stage"] == "base_train" and stage["step"] == STEPS
    assert stage["tokens"] == STEPS * POSITIONS and stage["data"]["pretrain"] == expected["pretrain"]
    assert ledger["train_flops"] == stage["flops"] == float(expected["pretrain_flops"])
    records = {"raw": raw}
    for tag in ("raw", *VARIANTS):
        assert (directory / tag / f"model_{STEPS:06}.pt").stat().st_size > 0
        if tag == "raw":
            continue
        meta = read(directory / tag / meta_name)
        audit = meta["weight_averaging"]
        assert audit["source_tag"] == "raw" and audit["variant"] == tag
        span = 200 if tag == "mean200" else 600
        assert audit["samples"] == [[step, 2 ** (-(STEPS - step) / 100) if tag == "exp100" else 1.0]
                                    for step in range(STEPS - span, STEPS + 1, 25)]
        assert meta == {**raw, "val_bpb": None, "weight_averaging": audit}
        records[tag] = meta
    return records


def select(root):
    expected = read(root / "preflight.json")
    probe = read(root / "pretrain/bpb.json")
    assert probe["sequence_length"] == 1024
    tags = ("raw", *VARIANTS, "w2")
    assert probe["checkpoints"] == {tag: f"base:{tag}:{STEPS}" for tag in tags}
    for source in MIXTURE:
        evidence = probe["sources"][source]
        assert evidence["fingerprint"] == expected["pretrain"][source]
        assert evidence["target_bytes"] > 0 and set(evidence["bpb"]) == set(tags)
        assert all(math.isfinite(value) and value > 0 for value in evidence["bpb"].values())
    weighted = {tag: sum(weight * probe["sources"][source]["bpb"][tag] for source, weight in MIXTURE.items())
                for tag in tags}
    return {"selected": min(VARIANTS, key=lambda tag: (weighted[tag], VARIANTS.index(tag))),
            "weighted_bpb": weighted}


def parent(root, arm, seed):
    expected = read(root / "preflight.json")
    base_ledger = read(root / "pretrain/base.json")[arm]["compute_ledger"]
    directory = root / arm / "nanochat/chatsft_checkpoints" / f"double-s{seed}"
    metadata, = directory.glob("meta_*.json")
    meta = read(metadata)
    assert meta["step"] == PARENT_CAP and (directory / f"model_{PARENT_CAP:06}.pt").stat().st_size > 0
    return verify_sft(meta, base_ledger, expected, PARENT, expected["sft"],
                      f"base:{arm}:{STEPS}", 2220, PARENT_CAP, 0.8)


if __name__ == "__main__":
    action, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "parent-step":
        parent(root, *args)
        print(PARENT_CAP)
    elif action == "selected":
        selection = read(root / "selection.json")
        assert selection == select(root)
        print(selection["selected"])
    else:
        print(json.dumps({"bases": bases, "plan": plan, "select": select}[action](root), indent=2))
