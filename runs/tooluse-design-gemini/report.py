"""Preflight, exact CPU loader dry-run, verification, and paired reporting for W46."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
from types import SimpleNamespace

import numpy as np

from combo_reference import SUBSETS, evaluation, read, run_stats


CAP = 3_000_000_000_000_000_000
POSITIONS = 98_304
PRETRAIN_POSITIONS = 524_288
BASE_STEP = 4737
SEEDS = (1, 2, 42, 3, 4, 5)
SCREEN_SEEDS = SEEDS[:3]
EXTEND_SEEDS = SEEDS[3:]
PRIMARY_TAIL = 25
TAIL_STEPS = (25, 50, 75, 100)
GATE_THRESHOLD_PP = 1.0
PARENT_CALL_RATE_MIN = 0.60
PARENT_SUBSET_MAX_DROP_PP = 3.0
T_CRIT = {2: 12.706204736432095, 3: 4.302652729696142, 6: 2.570581836613384}

W38_STACKED_ROOT = Path("/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs")
W38_STACK512_ROOT = Path("/scratch/bche/cs433-sft-redesign-e4c296a-w38/runs")
W42_ROOT = Path("/scratch/bche/cs433-stack512-confirm-w42-bfcd01/runs")

CONTROL_PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
CURRIC_P2_MIX = "gsm8k:24,mbpp:4,tinygsm:1"
CONTROL_TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
CLEAN_TAIL_MIX = "gsm8k:12,mbpp:8,tinygsm:0.25"

CLEAN_TAIL_CFG = {
    "mix": CLEAN_TAIL_MIX,
    "horizon": 100,
    "stop": 100,
    "seq": 256,
    "micro": 24,
    "batch": 384,
    "init_lr_frac": 0.4,
    "warmdown_ratio": 0.5,
    "wrapper": "tail_select",
    "selection": {"source": "gsm8k", "tag": "gsm8k_short12", "repeats": 32, "max_tokens": 257},
}

STANDARD_TAIL_CFG = {
    "mix": CONTROL_TAIL_MIX,
    "horizon": 150,
    "stop": 100,
    "seq": 192,
    "micro": 32,
    "batch": 512,
    "init_lr_frac": 0.4,
    "warmdown_ratio": 0.5,
    "wrapper": "w5",
}

ARMS = {
    "tail_clean_stacked": {
        "parent_mode": "reuse",
        "reuse_kind": "stacked",
        "control": "control_stacked",
        "parents": [
            {"mix": CONTROL_PARENT_MIX, "horizon": 1416, "stop": 1416, "seq": 256, "micro": 24, "batch": 384,
             "init_lr_frac": 0.8, "warmdown_ratio": 0.5, "load_optimizer": 0, "parent_ref": "base:w2:4737"},
        ],
        "tail": CLEAN_TAIL_CFG,
    },
    "tail_clean_stack512": {
        "parent_mode": "reuse",
        "reuse_kind": "stack512",
        "control": "control_stack512",
        "parents": [
            {"mix": CONTROL_PARENT_MIX, "horizon": 2220, "stop": 1416, "seq": 512, "micro": 12, "batch": 192,
             "init_lr_frac": 0.8, "warmdown_ratio": 0.5, "load_optimizer": 0, "parent_ref": "base:w2:4737"},
        ],
        "tail": CLEAN_TAIL_CFG,
    },
    "parent_curric": {
        "parent_mode": "train",
        "reuse_kind": None,
        "control": "control_stacked",
        "parents": [
            {"mix": CONTROL_PARENT_MIX, "horizon": 1416, "stop": 1062, "seq": 256, "micro": 24, "batch": 384,
             "init_lr_frac": 0.8, "warmdown_ratio": 0.5, "load_optimizer": 0, "parent_ref": f"base:d14:{BASE_STEP}"},
            {"mix": CURRIC_P2_MIX, "horizon": 354, "stop": 354, "seq": 256, "micro": 24, "batch": 384,
             "init_lr_frac": 0.4, "warmdown_ratio": 1.0, "load_optimizer": 1, "parent_ref": "sft:parent1:1062"},
        ],
        "tail": STANDARD_TAIL_CFG,
    },
}

CONTROLS = {
    "control_stacked": "stacked",
    "control_stack512": "stack512",
}


def reused_parent_dir(kind, seed):
    if kind == "stacked":
        return W38_STACKED_ROOT / f"w2-stacked-s{seed}" if seed in SCREEN_SEEDS else W42_ROOT / f"stacked-s{seed}"
    if kind == "stack512":
        return W38_STACK512_ROOT / f"w2-stack512-s{seed}" if seed in SCREEN_SEEDS else W42_ROOT / f"stack512-s{seed}"
    raise ValueError(f"Unknown reused parent kind: {kind}")


def reused_control_tail_stem(kind, seed, step):
    w42_stem = W42_ROOT / f"{kind}-s{seed}" / f"tail-{step}"
    if w42_stem.with_suffix(".json").is_file():
        return w42_stem
    return reused_parent_dir(kind, seed) / f"tail-{step}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RowCache:
    """Render each catalog train row once at 257 tokens and slice to smaller capacities."""

    def __init__(self):
        from nanochat.datapipe import source_root
        from nanochat.tokenizer import get_tokenizer
        from tasks import registry

        self.tokenizer = get_tokenizer()
        self.end = self.tokenizer.encode_special("<|assistant_end|>")
        self.tasks = {}
        self.lengths = {}
        self.masks = {}
        self.complete257 = {}
        self.complete193 = {}
        for name in ("gsm8k", "mbpp", "tinygsm", "metamathqa"):
            task, _ = registry.build_task(name)
            self.tasks[name] = task
            n = len(task)
            lens = np.empty(n, dtype=np.int16)
            m257 = np.empty(n, dtype=np.int16)
            m193 = np.empty(n, dtype=np.int16)
            c257 = np.empty(n, dtype=np.bool_)
            c193 = np.empty(n, dtype=np.bool_)
            path = Path(source_root(name, "sft")) / "train.jsonl"
            i = 0
            with open(path, "rb") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if "messages" not in row:
                        row = {"messages": [{"role": "user", "content": row["question"]},
                                            {"role": "assistant", "content": row["answer"]}]}
                    ids, mask = self.tokenizer.render_conversation(row, max_tokens=257)
                    lens[i] = len(ids)
                    m257[i] = sum(mask[1:])
                    m193[i] = sum(mask[1:193])
                    c257[i] = ids[-1] == self.end
                    c193[i] = len(ids) <= 193 and ids[-1] == self.end
                    i += 1
            assert i == n, (name, i, n)
            self.lengths[name] = lens
            self.masks[name] = {257: m257, 193: m193}
            self.complete257[name] = c257
            self.complete193[name] = c193


def build_sim_dataset(cache, spec, selection=None, seed=1):
    """Build exact TaskMixture index mapping matching registry.build_sft_mixture + chat_sft shuffle."""
    from tasks import registry
    from tasks.common import TaskMixture, Task
    from tail_select import SelectedTaggedRows

    train, _, _ = registry.build_sft_mixture(spec)
    sources = []
    for part in spec.split(","):
        name, _, epochs = part.strip().rpartition(":")
        ep = float(epochs)
        sources.extend([name] * (int(ep) + (1 if ep - int(ep) > 0 else 0)))
    if selection:
        task = cache.tasks[selection["source"]]
        selected = SelectedTaggedRows(task, selection["indices"], selection["tag"])
        train = TaskMixture(list(train.tasks) + [selected] * selection["repeats"])
        sources.extend([selection["tag"]] * selection["repeats"])
    assert len(sources) == len(train.tasks)
    if seed != 42:
        order = list(range(len(train)))
        random.Random(seed).shuffle(order)
        train.order = np.asarray(order, dtype=np.int64)
    return train, sources


def simulate_loader(cache, train, sources, selection, seq, micro, batch, steps):
    """Run exact sft_data_generator_bos_bestfit packing loop from scripts/chat_sft.py."""
    path = Path("scripts/chat_sft.py")
    src = path.read_text(encoding="utf-8")
    loader = next(
        n for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "sft_data_generator_bos_bestfit"
    )
    code = ast.get_source_segment(src, loader)
    code = code[:code.index("        # Build tensors")]
    changes = {
        "ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_capacity)":
            "source_name, conv_len, targets, is_complete = conversation\n"
            "            ids = range(conv_len)\n"
            "            mask = (targets, is_complete)",
        "conv_buffer.append((ids, mask))": "conv_buffer.append((ids, mask, source_name))",
        "for i, (conv, _) in enumerate(conv_buffer):": "for i, (conv, _, _) in enumerate(conv_buffer):",
        "conv, conv_mask = conv_buffer.pop(best_idx)":
            "conv, (targets, is_complete), source_name = conv_buffer.pop(best_idx)\n"
            "                    counts[source_name]['rows'] += 1\n"
            "                    counts[source_name]['assistant_targets'] += int(targets)\n"
            "                    counts[source_name]['complete'] += int(is_complete)\n"
            "                    conv_mask = [0] * len(conv)",
    }
    for old, new in changes.items():
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    code += "        yield consumed, epoch\n"

    cap = seq + 1
    assert cap in (193, 257)
    sel_indices = selection["indices"] if selection else None

    class FastDataset:
        def __len__(self):
            return len(train)

        def __getitem__(self, index):
            pos = int(train.order[index])
            slot = int(np.searchsorted(train.starts, pos, side="right")) - 1
            src_name = sources[slot]
            local_idx = pos - int(train.starts[slot])
            if src_name == "gsm8k_short12":
                base_idx = sel_indices[local_idx]
                base_name = "gsm8k"
            else:
                base_idx = local_idx
                base_name = src_name
            conv_len = min(int(cache.lengths[base_name][base_idx]), cap)
            targets = int(cache.masks[base_name][cap][base_idx])
            is_complete = bool((cache.complete257 if cap == 257 else cache.complete193)[base_name][base_idx])
            return src_name, conv_len, targets, is_complete

    counts = defaultdict(Counter)
    args = SimpleNamespace(max_seq_len=seq, device_batch_size=micro, fixed_steps=True, num_iterations=steps)
    scope = dict(
        train_dataset=FastDataset(), tokenizer=cache.tokenizer, ddp_rank=0, ddp_world_size=1,
        args=args, grad_accum_steps=batch // micro, counts=counts,
    )
    exec(compile(code, str(path), "exec"), scope)
    gen = scope[loader.name]("train")
    grad_accum = batch // micro
    consumed = 0
    epoch = 1
    for _ in range(steps * grad_accum):
        consumed, epoch = next(gen)
    # Assert no wraparound (consumed < len(train)) so fixed one-pass stopping hits exact step count
    assert consumed < len(train), f"Pool exhausted: consumed={consumed} >= len={len(train)}"
    total_targets = sum(c["assistant_targets"] for c in counts.values())
    total_rows = sum(c["rows"] for c in counts.values())
    summary = {
        "pool_rows": len(train),
        "consumed_rows": consumed,
        "pool_fraction": consumed / len(train),
        "epoch_cursor": epoch,
        "total_positions": steps * POSITIONS,
        "total_assistant_targets": total_targets,
        "sources": {
            k: {
                "rows": int(v["rows"]),
                "row_share": v["rows"] / total_rows,
                "assistant_targets": int(v["assistant_targets"]),
                "target_share": v["assistant_targets"] / total_targets,
                "complete_rows": int(v["complete"]),
                "complete_rate": v["complete"] / v["rows"],
            }
            for k, v in sorted(counts.items())
        },
    }
    return summary


def preflight(root, final):
    import torch
    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from tasks import registry
    from tail_select import indices_digest, select_gsm8k_short12
    from trainer import adapted_source

    adapted_source(Path("scripts/chat_sft.py"))
    reference = read(final / "preflight.json")
    base = read(root / "nanochat/base_checkpoints/d14/meta_004737.json")
    ledger = base["compute_ledger"]
    config = base["model_config"]
    assert config == reference["model_config"] and ledger == reference["base_ledger"]
    assert base["step"] == reference["base_step"] == BASE_STEP
    with torch.device("meta"):
        flops_per_position = int(GPT(GPTConfig(**config)).estimate_flops())
    stage, = ledger["stages"]
    base_flops = flops_per_position * stage["tokens"]
    assert ledger["train_flops"] == float(base_flops)
    per_update = flops_per_position * POSITIONS
    assert per_update == reference["flops_per_update"]

    data_fp = {
        "parent": fingerprints(registry.mixture_sources(CONTROL_PARENT_MIX), "sft"),
        "tail": fingerprints(registry.mixture_sources(CONTROL_TAIL_MIX), "sft"),
    }
    assert data_fp == {k: reference["data"][k] for k in data_fp}

    cache = RowCache()
    tail_sel_cfg = CLEAN_TAIL_CFG["selection"]
    gsm_indices = select_gsm8k_short12(cache.tasks["gsm8k"], cache.tokenizer, max_tokens=tail_sel_cfg["max_tokens"])
    gsm_digest = indices_digest(gsm_indices)
    tail_selection = {**tail_sel_cfg, "indices": gsm_indices, "count": len(gsm_indices), "sha256": gsm_digest}
    (root / "selection" / "gsm8k_short12.json").write_text(json.dumps(tail_selection, indent=2) + "\n")

    # Verify all 12 reused W38/W42 parents (deterministic=True, exact FLOPs, SHA-256)
    reused_parents = {}
    sha_lines = []
    for kind in ("stacked", "stack512"):
        p_cfg = next(a["parents"][0] for a in ARMS.values() if a["reuse_kind"] == kind)
        reused_parents[kind] = {}
        for seed in SEEDS:
            origin = reused_parent_dir(kind, seed)
            pt = origin / "nanochat/chatsft_checkpoints/parent/model_001416.pt"
            mt_path = origin / "nanochat/chatsft_checkpoints/parent/meta_001416.json"
            r0_path = origin / "parent/rank-0.json"
            mode = read(r0_path)
            assert mode["deterministic"] and not mode["deterministic_warn_only"] and mode["math_sdp"], r0_path
            assert not any(mode[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp")), r0_path
            mt = read(mt_path)
            st = mt["compute_ledger"]["stages"][-1]
            assert mt["step"] == st["step"] == p_cfg["stop"] == 1416
            assert mt["model_config"] == config
            assert mt["compute_ledger"]["stages"][:-1] == ledger["stages"]
            assert (st["model_tag"], st["parent"], st["mixture"]) == ("parent", p_cfg["parent_ref"], p_cfg["mix"])
            assert st["data"]["sft"] == data_fp["parent"]
            assert (mt["max_seq_len"], mt["device_batch_size"], mt["batch_size"]) == (p_cfg["seq"], p_cfg["micro"], p_cfg["batch"])
            assert mt["user_config"]["num_iterations"] == p_cfg["horizon"]
            expected_p_flops = base_flops + mt["step"] * per_update
            assert int(mt["compute_ledger"]["train_flops"]) == expected_p_flops <= CAP
            pt_sha = sha256_file(pt)
            mt_sha = sha256_file(mt_path)
            r0_sha = sha256_file(r0_path)
            sha_lines.extend([f"{pt_sha}  {pt}", f"{mt_sha}  {mt_path}", f"{r0_sha}  {r0_path}"])
            reused_parents[kind][str(seed)] = {
                "origin": str(origin),
                "step": mt["step"],
                "horizon": mt["user_config"]["num_iterations"],
                "train_flops": int(mt["compute_ledger"]["train_flops"]),
                "deterministic": True,
                "model_sha256": pt_sha,
                "meta_sha256": mt_sha,
                "receipt_sha256": r0_sha,
            }
    (root / "parents.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Verify all 48 reused control tail evals exist and match exact FLOPs
    eval_cfg = read(final / "results/t-s1-75.json")["config"]
    reused_controls = {}
    for ctrl_name, kind in CONTROLS.items():
        reused_controls[ctrl_name] = {}
        for seed in SEEDS:
            reused_controls[ctrl_name][str(seed)] = {}
            for step in TAIL_STEPS:
                stem = reused_control_tail_stem(kind, seed, step)
                exact_t_flops = base_flops + (1416 + step) * per_update
                res = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                 eval_cfg, float(exact_t_flops))
                assert stem.with_suffix(".calls.json").is_file(), stem
                reused_controls[ctrl_name][str(seed)][str(step)] = {
                    "stem": str(stem),
                    "final_score": res[0]["summary"]["final_score"],
                    "exact_flops": exact_t_flops,
                }

    arms_out = {}
    for arm_name, spec in ARMS.items():
        parent_steps = sum(p["stop"] for p in spec["parents"])
        assert parent_steps == 1416
        for p in spec["parents"]:
            assert p["seq"] * p["batch"] == POSITIONS and p["seq"] * p["micro"] == 6144
            assert p["batch"] % p["micro"] == 0 and p["seq"] <= config["sequence_len"]
        t = spec["tail"]
        assert t["seq"] * t["batch"] == POSITIONS and t["seq"] * t["micro"] == 6144
        assert t["batch"] % t["micro"] == 0 and t["seq"] <= config["sequence_len"]

        exact_flops = {
            "parent": base_flops + parent_steps * per_update,
            **{str(step): base_flops + (parent_steps + step) * per_update for step in TAIL_STEPS},
        }
        assert exact_flops["100"] == reference["max_lineage_flops_exact"] <= CAP

        dry_runs = {"parents": [], "tail": {}}
        if spec["parent_mode"] == "train":
            for idx, p in enumerate(spec["parents"]):
                train, srcs = build_sim_dataset(cache, p["mix"], None, seed=1)
                dry = simulate_loader(cache, train, srcs, None, p["seq"], p["micro"], p["batch"], p["stop"])
                assert len(train) > dry["consumed_rows"] * 1.05, (arm_name, idx, len(train), dry["consumed_rows"])
                dry_runs["parents"].append({"stage": idx + 1, "seed1": dry})
        else:
            dry_runs["parents"].append({"reused_kind": spec["reuse_kind"], "step": parent_steps, "horizon": spec["parents"][0]["horizon"]})

        sel = tail_selection if "selection" in t else None
        for eval_step in (PRIMARY_TAIL, 100):
            tr_t, sr_t = build_sim_dataset(cache, t["mix"], sel, seed=1)
            dry_t = simulate_loader(cache, tr_t, sr_t, sel, t["seq"], t["micro"], t["batch"], eval_step)
            assert len(tr_t) > dry_t["consumed_rows"] * 1.05, (arm_name, eval_step, len(tr_t), dry_t["consumed_rows"])
            dry_runs["tail"][f"step_{eval_step}_seed1"] = dry_t

        tail_data_fp = fingerprints(registry.mixture_sources(t["mix"]), "sft")
        parent_data_fps = [fingerprints(registry.mixture_sources(p["mix"]), "sft") for p in spec["parents"]]
        arms_out[arm_name] = {
            "parent_mode": spec["parent_mode"],
            "reuse_kind": spec["reuse_kind"],
            "control": spec["control"],
            "parents": spec["parents"],
            "tail": {k: v for k, v in t.items() if k != "selection"},
            "tail_mix": t["mix"],
            "tail_selection": tail_selection if sel is not None else None,
            "parent_data": parent_data_fps,
            "tail_data": tail_data_fp,
            "exact_flops": exact_flops,
            "dry_runs": dry_runs,
        }

    return {
        "base_ledger": ledger,
        "model_config": config,
        "base_step": BASE_STEP,
        "flops_per_position": flops_per_position,
        "flops_per_update": per_update,
        "cap": CAP,
        "data": data_fp,
        "reused_parents": reused_parents,
        "reused_controls": reused_controls,
        "arms": arms_out,
        "eval_config": eval_cfg,
    }


def task_arm_seed(phase, index):
    seeds = SCREEN_SEEDS if phase == "screen" else EXTEND_SEEDS
    arm = tuple(ARMS)[index % len(ARMS)]
    seed = seeds[index // len(ARMS)]
    return arm, seed


def paired_compare(left, right):
    assert len(left) == len(right) >= 2
    n_seeds = len(left)
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    deltas = np.zeros(n_seeds)
    for subset, size in SUBSETS.items():
        lhs = [group[subset] for _, group in left]
        rhs = [group[subset] for _, group in right]
        keys = sorted(lhs[0].keys())
        assert all(sorted(g.keys()) == keys for g in lhs + rhs)
        values = np.asarray([[a[k] - b[k] for k in keys] for a, b in zip(lhs, rhs)])
        deltas += 25 * values.mean(axis=1)
        combined = values.sum(axis=0)
        support = np.arange(-n_seeds, n_seeds + 1)
        freqs = [(combined == v).mean() for v in support]
        draws += 25 * (rng.multinomial(size, freqs, size=len(draws)) @ support) / (n_seeds * size)
    average = float(deltas.mean())
    sd = float(deltas.std(ddof=1))
    radius = T_CRIT[n_seeds] * sd / math.sqrt(n_seeds)
    return {
        "mean_pp": average,
        "seed_deltas_pp": deltas.tolist(),
        "item_ci_pp": np.quantile(draws, [0.025, 0.975]).tolist(),
        "seed_ci_pp": [average - radius, average + radius],
    }


def verify_stage(run_dir, plan, arm, stage_dir, tag, step, cfg, inherited, parent_ref, expected_data, expected_flops, is_tail=False, meta_dir=None):
    ckpt_dir = meta_dir if meta_dir is not None else (run_dir / "nanochat/chatsft_checkpoints" / tag)
    meta = read(ckpt_dir / f"meta_{step:06}.json")
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    args = meta["user_config"]
    assert meta["step"] == stage["step"] == step
    assert meta["model_config"] == plan["model_config"]
    assert ledger["stages"][:-1] == inherited["stages"]
    assert stage["stage"] == "sft"
    assert (stage["model_tag"], stage["parent"], stage["mixture"]) == (tag, parent_ref, cfg["mix"])
    assert stage["data"]["sft"] == expected_data
    assert stage["tokens"] == step * POSITIONS
    assert stage["flops"] == float(step * plan["flops_per_update"])
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (cfg["seq"], cfg["micro"], cfg["batch"])
    assert meta["total_batch_size"] == POSITIONS
    assert args["num_iterations"] == cfg["horizon"]
    assert args["warmdown_ratio"] == cfg["warmdown_ratio"]
    assert args["init_lr_frac"] == cfg["init_lr_frac"]
    if is_tail:
        assert args["load_optimizer"] == 0 and args["stop_after"] == cfg["stop"]
        assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    else:
        assert args["load_optimizer"] == cfg["load_optimizer"] and args["stop_after"] == cfg["stop"]
    assert int(ledger["train_flops"]) == expected_flops <= CAP
    assert ledger["train_flops"] == inherited["train_flops"] + stage["flops"]
    mode = read(run_dir / stage_dir / "rank-0.json")
    assert mode["deterministic"] and not mode["deterministic_warn_only"] and mode["math_sdp"]
    assert not any(mode[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    return meta


def verify_parent(root, plan, arm, seed):
    arm_plan = plan["arms"][arm]
    run_dir = root / "runs" / f"{arm}-s{seed}"
    inherited = plan["base_ledger"]
    metas = []
    if arm_plan["parent_mode"] == "reuse":
        p = arm_plan["parents"][0]
        kind = arm_plan["reuse_kind"]
        info = plan["reused_parents"][kind][str(seed)]
        origin = Path(info["origin"])
        meta = verify_stage(
            run_dir, plan, arm, "parent_receipt", "parent", p["stop"], p,
            inherited, p["parent_ref"], arm_plan["parent_data"][0], info["train_flops"],
            meta_dir=origin / "nanochat/chatsft_checkpoints/parent",
        )
        metas.append(meta)
    elif len(arm_plan["parents"]) == 1:
        p = arm_plan["parents"][0]
        meta = verify_stage(
            run_dir, plan, arm, "parent", "parent", p["stop"], p,
            inherited, p["parent_ref"], arm_plan["parent_data"][0], arm_plan["exact_flops"]["parent"],
        )
        metas.append(meta)
    else:
        p1, p2 = arm_plan["parents"]
        f1 = int(plan["base_ledger"]["train_flops"]) + p1["stop"] * plan["flops_per_update"]
        m1 = verify_stage(
            run_dir, plan, arm, "parent1", "parent1", p1["stop"], p1,
            inherited, p1["parent_ref"], arm_plan["parent_data"][0], f1,
        )
        m2 = verify_stage(
            run_dir, plan, arm, "parent", "parent", p2["stop"], p2,
            m1["compute_ledger"], p2["parent_ref"], arm_plan["parent_data"][1],
            arm_plan["exact_flops"]["parent"],
        )
        metas.extend([m1, m2])
    return metas


def load_control_results(plan):
    ctrl_groups = {}
    for ctrl_name, kind in CONTROLS.items():
        for seed in SEEDS:
            for step in TAIL_STEPS:
                info = plan["reused_controls"][ctrl_name][str(seed)][str(step)]
                stem = Path(info["stem"])
                res = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                 plan["eval_config"], float(info["exact_flops"]))
                calls = read(stem.with_suffix(".calls.json"))
                arith_calls = sum(v["calls"] > 0 for k, v in calls.items() if k.startswith("arithmetic/"))
                ctrl_groups.setdefault((ctrl_name, step), []).append((seed, res, arith_calls))
    return ctrl_groups


def load_run_results(root, plan):
    groups, rows, parent_evals, pending = {}, [], {}, []
    gate_arms = read(root / "gate.json")["arms"] if (root / "gate.json").is_file() else {}
    for arm in ARMS:
        arm_plan = plan["arms"][arm]
        t_cfg = arm_plan["tail"]
        parent_step = arm_plan["parents"][-1]["stop"]
        for seed in SEEDS:
            run_dir = root / "runs" / f"{arm}-s{seed}"
            if (run_dir / "skipped").is_file():
                continue
            if seed in EXTEND_SEEDS and gate_arms.get(arm, {}).get("extend") is False:
                continue
            if not (run_dir / "done").is_file():
                pending.append(f"{arm}-s{seed}")
                continue
            p_metas = verify_parent(root, plan, arm, seed)
            p_ledger = p_metas[-1]["compute_ledger"]
            p_stem = run_dir / "parent"
            if p_stem.with_suffix(".json").is_file():
                p_res = evaluation(p_stem.with_suffix(".json"), p_stem.with_suffix(".predictions.jsonl"),
                                   plan["eval_config"], p_ledger["train_flops"])
                p_calls = read(p_stem.with_suffix(".calls.json"))
                p_arith_calls = sum(v["calls"] > 0 for k, v in p_calls.items() if k.startswith("arithmetic/"))
                parent_evals[(arm, seed)] = (p_res, p_res[0]["summary"], p_arith_calls, p_metas[-1]["consumed_assistant_targets"])

            for step in TAIL_STEPS:
                t_meta = verify_stage(
                    run_dir, plan, arm, "tail", "tail", step, t_cfg,
                    p_ledger, f"sft:parent:{parent_step}", arm_plan["tail_data"],
                    arm_plan["exact_flops"][str(step)], is_tail=True,
                )
                if arm_plan.get("tail_selection"):
                    assert t_meta["consumed_assistant_targets"].get("gsm8k_short12", 0) > 0
                stem = run_dir / f"tail-{step}"
                res = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                 plan["eval_config"], t_meta["compute_ledger"]["train_flops"])
                calls = read(stem.with_suffix(".calls.json"))
                arith_calls = sum(v["calls"] > 0 for k, v in calls.items() if k.startswith("arithmetic/"))
                groups.setdefault((arm, step), []).append((seed, res, arith_calls))
                rows.append((arm, seed, step, res[0]["summary"], arith_calls, t_meta["consumed_assistant_targets"],
                             t_meta["compute_ledger"]["train_flops"]))
    return groups, rows, parent_evals, pending


def gate(root):
    plan = read(root / "preflight.json")
    ctrl_groups = load_control_results(plan)
    groups, _, parent_evals, _ = load_run_results(root, plan)

    arm_decisions = {}
    extend_arms = []
    for arm, spec in ARMS.items():
        ctrl = spec["control"]
        for step in TAIL_STEPS:
            have = {s for s, _, _ in groups.get((arm, step), [])}
            missing = [s for s in SCREEN_SEEDS if s not in have]
            if missing:
                raise RuntimeError(f"Missing screen results for {arm} tail {step}: {missing}")

        pair_25 = paired_compare(
            [r for s, r, _ in sorted(groups[(arm, 25)]) if s in SCREEN_SEEDS],
            [r for s, r, _ in sorted(ctrl_groups[(ctrl, 25)]) if s in SCREEN_SEEDS],
        )
        pair_75 = paired_compare(
            [r for s, r, _ in sorted(groups[(arm, 75)]) if s in SCREEN_SEEDS],
            [r for s, r, _ in sorted(ctrl_groups[(ctrl, 75)]) if s in SCREEN_SEEDS],
        )
        tail_pass = (pair_25["mean_pp"] >= GATE_THRESHOLD_PP) or (pair_75["mean_pp"] >= GATE_THRESHOLD_PP)

        parent_check = None
        parent_pass = True
        if arm == "parent_curric":
            curric_p = [parent_evals[(arm, s)] for s in SCREEN_SEEDS]
            base_p = [parent_evals[("tail_clean_stacked", s)] for s in SCREEN_SEEDS]
            arith_call_rate = statistics.mean(ac / 200.0 for _, _, ac, _ in curric_p)
            gsm_delta_pp = 100.0 * statistics.mean(
                c_sum["subsets"]["math/gsm8k_easy"]["accuracy"] - b_sum["subsets"]["math/gsm8k_easy"]["accuracy"]
                for (_, c_sum, _, _), (_, b_sum, _, _) in zip(curric_p, base_p)
            )
            py_delta_pp = 100.0 * statistics.mean(
                c_sum["subsets"]["code/python_math"]["accuracy"] - b_sum["subsets"]["code/python_math"]["accuracy"]
                for (_, c_sum, _, _), (_, b_sum, _, _) in zip(curric_p, base_p)
            )
            parent_pass = (
                (arith_call_rate >= PARENT_CALL_RATE_MIN)
                and (gsm_delta_pp >= -PARENT_SUBSET_MAX_DROP_PP)
                and (py_delta_pp >= -PARENT_SUBSET_MAX_DROP_PP)
            )
            parent_check = {
                "arith_call_rate": arith_call_rate,
                "min_arith_call_rate": PARENT_CALL_RATE_MIN,
                "gsm8k_easy_delta_pp": gsm_delta_pp,
                "python_math_delta_pp": py_delta_pp,
                "max_drop_pp": PARENT_SUBSET_MAX_DROP_PP,
                "passes": bool(parent_pass),
            }

        extend = bool(tail_pass and parent_pass)
        if extend:
            extend_arms.append(arm)
        arm_decisions[arm] = {
            "control": ctrl,
            "tail_25_delta_pp": pair_25["mean_pp"],
            "tail_25_item_ci_pp": pair_25["item_ci_pp"],
            "tail_75_delta_pp": pair_75["mean_pp"],
            "tail_75_item_ci_pp": pair_75["item_ci_pp"],
            "tail_threshold_pp": GATE_THRESHOLD_PP,
            "tail_passes": bool(tail_pass),
            "parent_kill_check": parent_check,
            "extend": extend,
        }

    drop_indices = [
        idx for idx in range(len(ARMS) * len(EXTEND_SEEDS))
        if not arm_decisions[task_arm_seed("extend", idx)[0]]["extend"]
    ]
    summary = {
        "screen_seeds": list(SCREEN_SEEDS),
        "extend_seeds": list(EXTEND_SEEDS),
        "extend_any": bool(extend_arms),
        "extend_arms": extend_arms,
        "drop_extend_indices": drop_indices,
        "arms": arm_decisions,
    }
    (root / "gate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if extend_arms else 1


def markdown(root):
    plan = read(root / "preflight.json")
    ctrl_groups = load_control_results(plan)
    groups, rows, parent_evals, pending = load_run_results(root, plan)

    all_groups = {**ctrl_groups, **groups}
    display_order = ("control_stacked", "tail_clean_stacked", "parent_curric", "control_stack512", "tail_clean_stack512")

    print("# W46 verified SFT tool-use validation results\n")
    print("Pending lineages — " + (", ".join(pending) if pending else "none") + ".\n")

    if (root / "gate.json").is_file():
        g = read(root / "gate.json")
        print("## Screen gate summary (seeds 1, 2, 42)\n")
        print("| Arm | Paired control | Δ tail 25 (pp) | Δ tail 75 (pp) | Tail gate (>= +1.0) | Parent gate | Decision |")
        print("|---|---|---:|---:|---|---|---|")
        for arm, info in g["arms"].items():
            p_txt = "N/A (reused)"
            if info["parent_kill_check"]:
                pk = info["parent_kill_check"]
                p_txt = (f"{'PASS' if pk['passes'] else 'FAIL'} "
                         f"(calls {pk['arith_call_rate']*100:.1f}%, GSM {pk['gsm8k_easy_delta_pp']:+.2f}, Py {pk['python_math_delta_pp']:+.2f})")
            print(f"| {arm} | {info['control']} | {info['tail_25_delta_pp']:+.2f} | {info['tail_75_delta_pp']:+.2f} | "
                  f"{'PASS' if info['tail_passes'] else 'FAIL'} | {p_txt} | **{'EXTEND' if info['extend'] else 'STOP'}** |")
        print()

    print("## Six-seed and three-seed recipe means\n")
    print("Primary endpoint: **tail 25**. Secondary endpoints: tails 50, 75, 100.\n")
    print("| Group | Arm | Tail | Mean | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arith calls / 200 | Δ vs paired control (pp) | Item 95% CI | Seed 95% CI |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for label, seed_subset in (("6-seed (1,2,42,3,4,5)", SEEDS), ("3-seed (1,2,42)", SCREEN_SEEDS)):
        for step in TAIL_STEPS:
            for arm in display_order:
                entries = sorted((s, r, c) for s, r, c in all_groups.get((arm, step), []) if s in seed_subset)
                if len(entries) != len(seed_subset):
                    continue
                runs = [r for _, r, _ in entries]
                stats = run_stats(runs)
                mean_calls = statistics.mean(c for _, _, c in entries)
                delta = ["—", "—", "—"]
                if arm in ARMS:
                    ctrl_name = ARMS[arm]["control"]
                    ctrl_bundle = [r for s, r, _ in sorted(all_groups[(ctrl_name, step)]) if s in seed_subset]
                    if len(ctrl_bundle) == len(seed_subset):
                        paired = paired_compare(runs, ctrl_bundle)
                        lo_i, hi_i = paired["item_ci_pp"]
                        lo_s, hi_s = paired["seed_ci_pp"]
                        delta = [f"{paired['mean_pp']:+.2f}", f"[{lo_i:+.2f}, {hi_i:+.2f}]", f"[{lo_s:+.2f}, {hi_s:+.2f}]"]
                subs = [f"{stats['means'][k]:.2f}%" for k in SUBSETS]
                print(f"| {label} | {arm} | {step} | {stats['mean_pct']:.2f}% | {stats['seed_sd_pp']:.2f} | "
                      + " | ".join(subs) + f" | {mean_calls:.1f} | " + " | ".join(delta) + " |")

    if parent_evals:
        print("\n## Parent checkpoint probe (kill criterion)\n")
        print("| Arm | Seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arith calls / 200 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for (arm, seed), (_, summary, acalls, _) in sorted(parent_evals.items()):
            subs = " | ".join(f"{summary['subsets'][k]['accuracy']:.2%}" for k in SUBSETS)
            print(f"| {arm} | {seed} | {summary['final_score']:.2%} | {subs} | {acalls} |")

    if rows:
        print("\n## Individual tail scores, call rates, and exact FLOPs\n")
        print("| Arm | Seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arith calls / 200 | FLOPs |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm, seed, step, summary, acalls, _, flops in rows:
            subs = " | ".join(f"{summary['subsets'][k]['accuracy']:.2%}" for k in SUBSETS)
            print(f"| {arm} | {seed} | {step} | {summary['final_score']:.2%} | {subs} | {acalls} | {int(flops):,} |")


if __name__ == "__main__":
    action, directory, *rest = sys.argv[1:]
    root = Path(directory)
    if action == "preflight":
        print(json.dumps(preflight(root, Path(rest[0])), indent=2))
    elif action == "parameters":
        arm, seed = task_arm_seed(rest[0], int(rest[1]))
        print(arm, seed)
    elif action == "reused-parent-dir":
        kind = ARMS[rest[0]]["reuse_kind"]
        print(reused_parent_dir(kind, int(rest[1])))
    elif action == "parent1-args":
        plan = read(root / "preflight.json")
        p = plan["arms"][rest[0]]["parents"][0]
        print(p["mix"], p["horizon"], p["stop"], p["seq"], p["micro"], p["batch"])
    elif action == "parent2-args":
        plan = read(root / "preflight.json")
        p = plan["arms"][rest[0]]["parents"][1]
        print(p["mix"], p["horizon"], p["stop"], p["seq"], p["micro"], p["batch"], p["init_lr_frac"], p["warmdown_ratio"])
    elif action == "tail-args":
        plan = read(root / "preflight.json")
        t = plan["arms"][rest[0]]["tail"]
        print(t["mix"], t["horizon"], t["stop"], t["seq"], t["micro"], t["batch"], t["init_lr_frac"], t["wrapper"])
    elif action == "verify-parent":
        verify_parent(root, read(root / "preflight.json"), rest[0], int(rest[1]))
    elif action == "gate":
        sys.exit(gate(root))
    elif action == "gate-drop-indices":
        g = read(root / "gate.json")
        print(" ".join(str(i) for i in g["drop_extend_indices"]))
    elif action == "gate-allows":
        g = read(root / "gate.json")
        sys.exit(0 if g["arms"][rest[0]]["extend"] else 1)
    elif action == "markdown":
        markdown(root)
    else:
        raise ValueError(f"Unknown action {action}")
