"""Plan matched runs and verify checkpoint, corpus and pilot evidence."""

import json
from pathlib import Path
import re
from statistics import median
import sys

from check_verify import (
    BUDGET, FINAL, PARENT, PARENT_CAP, POSITIONS, SFT_POSITIONS, STEPS, TAIL, W2_BASE,
    plan as reference_plan, verify_sft,
)
from combo_reference import evaluation
from model_variant import ARMS, install

MIXTURE = {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
PILOT_STEPS = 500


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(root):
    import torch

    install("w2")
    from nanochat.gpt import GPT, GPTConfig

    reference = reference_plan(root)
    target = reference["pretrain_flops"]
    assert target == 2_830_116_177_932_451_840 and STEPS == 4737
    pilot_target = reference["flops_per_position"] * POSITIONS * PILOT_STEPS
    arms = {}
    for arm in ARMS:
        with torch.device("meta"):
            model = GPT(GPTConfig(**reference["model_config"], architecture=arm))
        rate = model.estimate_flops()
        per_update = rate * POSITIONS
        sft_update = rate * SFT_POSITIONS
        max_pretrain = min(target, BUDGET - (PARENT_CAP + 100) * sft_update)
        full_steps = max_pretrain // per_update
        pilot_steps = (pilot_target + per_update // 2) // per_update
        assert target - per_update < full_steps * per_update <= target
        assert abs(pilot_steps * per_update - pilot_target) <= per_update // 2
        arms[arm] = {
            "model_config": vars(model.config),
            "total_params": model.num_scaling_params()["total"],
            "matmul_params": model.num_matmul_params(),
            "flops_per_position": rate,
            "prefill_flops_1024": model.estimate_prefill_flops(1024),
            "decode_flops_1024": model.estimate_decode_flops(1024),
            "tokens_at_w2_flops": target // rate,
            "pilot_steps": pilot_steps,
            "pilot_flops": pilot_steps * per_update,
            "full_steps": full_steps,
            "full_flops": full_steps * per_update,
            "full_tokens": full_steps * POSITIONS,
            "sft_flops_per_update": sft_update,
            "tail100_total": full_steps * per_update + (PARENT_CAP + 100) * sft_update,
        }
    return {**reference, "arms": arms}


def verify_base(root, phase, arm):
    data = read(root / "preflight.json")
    spec = data["arms"][arm]
    step = spec[f"{phase}_steps"]
    out = root / phase / arm
    prefix = out / "nanochat/base_checkpoints" / arm
    for filename in (f"model_{step:06}.pt", *(f"optim_{step:06}_rank{i}.pt" for i in range(4))):
        assert (prefix / filename).stat().st_size > 0, filename
    meta = read(prefix / f"meta_{step:06}.json")
    assert meta["model_config"] == spec["model_config"]
    original = read(W2_BASE / f"meta_{STEPS:06}.json")["user_config"]
    args = meta["user_config"]
    diagnostic_keys = {"eval_every", "sample_every", "save_every"}
    allowed_keys = {"num_iterations", "mixture", "model_tag"} | diagnostic_keys
    assert {k: v for k, v in args.items() if k not in allowed_keys} == {
        k: v for k, v in original.items() if k not in allowed_keys
    }
    stage, = meta["compute_ledger"]["stages"]
    assert stage["stage"] == "base_train" and stage["init_from"] is None
    assert stage["tokens"] == step * POSITIONS and meta["step"] == stage["step"] == step
    assert stage["data"]["pretrain"] == data["pretrain"] and stage["mixture"] == MIXTURE
    assert stage["flops"] == meta["compute_ledger"]["train_flops"] == float(spec[f"{phase}_flops"])
    return meta


def pilot_table(root):
    plan_data = read(root / "preflight.json")
    config = read(FINAL / "results/t-s1-100.json")["config"]
    results = {}
    identities = {}
    for arm in ARMS:
        out = root / "pilot" / arm
        if not (out / "base.done").is_file():
            continue
        spec = plan_data["arms"][arm]
        verify_base(root, "pilot", arm)
        receipt, _ = evaluation(out / "official.json", out / "official.predictions.jsonl",
                                config, spec["pilot_flops"])
        assert receipt["model"] == f"base:{arm}:{spec['pilot_steps']}"
        bpb = read(out / "bpb.json")
        assert bpb["step"] == spec["pilot_steps"]
        assert bpb["positions_per_source"] == 10_485_760 and bpb["world_size"] == 4
        rates = [int(rate.replace(",", "")) for step, rate in re.findall(
            r"step (\d+)/\d+.*?tok/sec: ([\d,]+)", (out / "base.log").read_text(encoding="utf-8")
        ) if 100 <= int(step) < spec["pilot_steps"]]
        assert len(rates) == spec["pilot_steps"] - 100
        for name, source in bpb["sources"].items():
            identity = (source["fingerprint"], source["bytes_by_global_batch"], source["ordered_token_digests_by_rank"])
            assert source["fingerprint"] == plan_data["pretrain"][name]
            assert identities.setdefault(name, identity) == identity
        sources = {name: bpb["sources"][name]["bpb"] for name in MIXTURE}
        results[arm] = {
            "sources": sources,
            "weighted_bpb": sum(weight * sources[name] for name, weight in MIXTURE.items()),
            "tokens_per_second": median(rates),
        }
    return results


def sft_meta(root, arm, seed, step=None):
    out = root / "full" / arm
    config = read(root / "preflight.json")
    spec = config["arms"][arm]
    parent = out / "nanochat/chatsft_checkpoints" / f"double-s{seed}"
    meta = read(parent / f"meta_{PARENT_CAP:06}.json")
    previous = read(out / "base.json")["compute_ledger"]
    assert meta["step"] == PARENT_CAP
    ledger = verify_sft(meta, previous, spec, PARENT, config["sft"],
                        f"base:{arm}:{spec['full_steps']}", 2220, PARENT_CAP, 0.8)
    if step is None:
        return ledger
    tail = out / "nanochat/chatsft_checkpoints" / f"t-s{seed}"
    meta = read(tail / f"meta_{step:06}.json")
    args = meta["user_config"]
    assert meta["step"] == step
    assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    return verify_sft(meta, ledger, spec, TAIL, config["tail_data"],
                      f"sft:double-s{seed}:{PARENT_CAP}", 150, 100, 0.4)


if __name__ == "__main__":
    action, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "plan":
        result = plan(root)
    elif action == "base":
        result = verify_base(root, *args)
    elif action == "select":
        pilots = pilot_table(root)
        assert set(pilots) == set(ARMS), "All four verified pilot receipts are required"
        selected = min(ARMS[1:], key=lambda arm: (pilots[arm]["weighted_bpb"], arm))
        result = {"selected": selected, "pilots": pilots}
    elif action == "step":
        phase, arm = args
        result = read(root / "preflight.json")["arms"][arm][f"{phase}_steps"]
    elif action == "sft":
        arm, seed, step = args
        result = sft_meta(root, arm, seed, int(step))
    elif action == "winner":
        print(read(root / "selection.json")["selected"])
        sys.exit(0)
    else:
        raise ValueError(action)
    print(json.dumps(result, indent=2))
