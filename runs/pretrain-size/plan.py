"""Compute exact steps and SFT caps using the course budget planner."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from nanochat.datapipe import fingerprints
from scripts.plan_budget import build_model, scaling_params
from tasks.registry import mixture_sources
from trainer import adapted_source


TARGET = 2_830_000_000_000_000_000
CAP = 3_000_000_000_000_000_000
PARENT = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL = "gsm8k:16,mbpp:8,tinygsm:0.125"


def main(root):
    from os import environ

    corpus = Path(environ["NANOCHAT_BASE_DIR"])
    inputs = json.loads((root / "inputs.json").read_text())
    mixture = json.loads((root / "fullbudget-pretrain.json").read_text())["sources"]
    assert mixture == {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
    assert fingerprints(mixture, "pretrain") == inputs["pretrain"]
    assert fingerprints(mixture_sources(PARENT), "sft") == inputs["sft"]
    for filename, expected in inputs["tokenizer"].items():
        assert sha256((corpus / "tokenizer" / filename).read_bytes()).hexdigest() == expected
    for filename, expected in inputs["validation"].items():
        assert sha256((Path("data/val") / filename).read_bytes()).hexdigest() == expected
    adapted_source(Path("scripts/chat_sft.py"))
    hashes = {}
    for source in mixture:
        files = sorted((corpus / "data" / source / "val").glob("*.parquet"))
        assert files
        hashes[source] = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    preflight = {"held_out_sha256": hashes}
    for depth, existing_steps in ((10, None), (12, 6977), (14, 4737), (16, None)):
        tag = f"d{depth}"
        spec = {"depth": depth, "max_seq_len": 1024, "window_pattern": "L"}
        model = build_model(spec)
        per_position = int(model.estimate_flops())
        pretrain_per_update = per_position * 524_288
        steps = existing_steps or (TARGET + pretrain_per_update // 2) // pretrain_per_update
        pretrain = steps * pretrain_per_update
        sft_per_update = per_position * 98_304
        parent_cap = min(2220, (CAP - pretrain) // sft_per_update - 100)
        total = pretrain + (parent_cap + 100) * sft_per_update
        assert abs(pretrain - TARGET) / TARGET < 0.001 and 0 < parent_cap and total <= CAP
        plan = {"models": {tag: spec}, "train": [{"model": tag, "steps": steps, "batch_size": 512}]}
        (root / f"plan-{tag}.json").write_text(json.dumps(plan, indent=2) + "\n")
        info = {"base_step": steps, "width": model.config.n_embd, "positions": steps * 524_288,
                "total_params": model.num_scaling_params()["total"], "scaling_params": scaling_params(model),
                "model_config": vars(model.config), "pretrain_flops_exact": pretrain,
                "flops_per_position": per_position, "sft_flops_per_update": sft_per_update,
                "parent_stop_cap": parent_cap, "total_flops_at_cap": total}
        preflight[tag] = info
        print(tag, json.dumps(info))
    preflight["parent_data"] = inputs["sft"]
    preflight["tail_data"] = fingerprints(mixture_sources(TAIL), "sft")
    (root / "budget-preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
