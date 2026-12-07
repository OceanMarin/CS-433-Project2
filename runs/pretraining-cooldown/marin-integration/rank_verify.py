"""Check the ranking arms against the initial Marin integration geometry."""

import math
from pathlib import Path
import sys

import verify


ARMS = {"fw60fm40-lr001": (0.01, {"fineweb": 0.6, "finemath": 0.4}),
        "fw60fm40-lr002": (0.02, {"fineweb": 0.6, "finemath": 0.4}),
        "fineweb": (0.02, {"fineweb": 1.0})}


def budget(root):
    models = {}
    original = verify.read(root.parent / "budget-preflight.json")["arms"]["cd25"]
    cooldown_meta = verify.read(root.parent / "nanochat/base_checkpoints/bche_fm40_cp40_cd25_pre2457/meta_002457.json")
    for arm, (lr, mixture) in ARMS.items():
        meta = verify.parent(root, arm)
        stage, = meta["compute_ledger"]["stages"]
        args = meta["user_config"]
        assert stage["stage"] == "base_train" and stage["mixture"] == mixture and stage["step"] == 2457
        assert args["matrix_lr"] == lr and args["warmdown_ratio"] == 0.65
        assert args["embedding_lr"] == 0.3 and args["unembedding_lr"] == 0.008
        assert args["init_from"] is None and args["resume_from_step"] == -1
        assert meta["model_config"] == cooldown_meta["model_config"]
        assert meta["device_batch_size"] == 32 and meta["total_batch_size"] // meta["max_seq_len"] == 512
        assert stage["tokens"] == 2457 * 524_288 and math.isclose(stage["flops"], stage["tokens"] * verify.PER_TOKEN)
        assert stage["flops"] == meta["compute_ledger"]["train_flops"] == original["base_flops"]
        models[arm] = original | {"base_mixture": mixture, "base_matrix_lr": lr, "pretraining_seed": 42}
    assert original["max_total_flops"] < verify.COURSE_BUDGET
    verify.write(root / "preflight.json", models)


if __name__ == "__main__":
    mode, root, *args = sys.argv[1:]
    root = Path(root)
    verify.PARENTS = {arm: (arm, 2457) for arm in ARMS}
    if mode == "budget":
        budget(root)
    else:
        assert mode == "result"
        arm, = args
        verify.result(root, arm)
        args = verify.read(root / f"{arm}.verified.json")["metadata"]["user_config"]
        expected = 0.02 if arm == "fw60fm40-lr001" and (root / "lr001-policy").read_text().strip() == "pin" else None
        assert args["matrix_lr"] == expected
