"""Verify frozen parent/control, tail ledgers and official paired comparisons."""

from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

from trainer import adapted_source


SCRATCH = Path("/scratch/bche")
BASE = SCRATCH / "results/checkpoints/full-budget/pre6977_sft417/base"
SCHEDULE = SCRATCH / "cs433-sft-schedule-9796ab9"
CONTROL = SCRATCH / "cs433-fullbudget-sl192-seeds-9796ab9" / "nanochat"
CALCULATOR = SCRATCH / "cs433-sft-calculator-9796ab9"
SEEDS = (1, 2, 42)
STEPS = (50, 75, 100)
PARENT_RECIPE = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL = {"A": "gsm8k:16,mbpp:8", "B": "gsm8k:16,mbpp:8,tinygsm:0.125"}
SUBSETS = {"math/arithmetic": 200, "math/gsm8k_easy": 147,
           "code/python_math": 200, "code/mbpp_easy": 91}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def preflight(root):
    from nanochat.datapipe import fingerprints
    from tasks.registry import mixture_sources

    adapted_source(Path("scripts/chat_sft.py"))
    base = read(BASE / "meta_006977.json")["compute_ledger"]
    flops_per_position = base["train_flops"] / base["stages"][0]["tokens"]
    parent_job = (SCHEDULE / "job-id").read_text().strip()
    parents = {}
    for seed in SEEDS:
        tag = f"double-s{seed}"
        meta = read(root / f"nanochat/chatsft_checkpoints/{tag}/meta_001742.json")
        ledger = meta["compute_ledger"]
        reference = read(SCHEDULE / f"results/{tag}-1742.json")
        assert reference["model"] == f"sft:{tag}:1742"
        assert reference["budget"]["total_flops"] == ledger["train_flops"]
        assert ledger["stages"][:-1] == base["stages"] and meta["step"] == 1742
        stage = ledger["stages"][-1]
        assert stage["data"]["sft"] == fingerprints(mixture_sources(PARENT_RECIPE), "sft")
        assert stage["mixture"] == PARENT_RECIPE and stage["tokens"] == 1742 * 98_304
        assert meta["user_config"]["load_optimizer"] == 0 and meta["user_config"]["num_iterations"] == 2220
        assert meta["max_seq_len"] == 192 and meta["device_batch_size"] == 32 and meta["batch_size"] == 512
        assert meta["user_config"]["init_lr_frac"] == 0.8 and meta["user_config"]["warmdown_ratio"] == 0.5
        log = (SCHEDULE / f"logs/{parent_job}_{SEEDS.index(seed) + 3}.out").read_text()
        assert f"Training mixture seed {seed};" in log and "NVIDIA L40S" in log
        tail_flops = 100 * 98_304 * flops_per_position
        assert ledger["train_flops"] + tail_flops <= 3e18
        parents[str(seed)] = {"ledger": ledger, "tail_flops_at_100": tail_flops,
                              "projected_total_at_100": ledger["train_flops"] + tail_flops}
    return {"base": base, "parents": parents, "tail_data": {
        arm: fingerprints(mixture_sources(mix), "sft") for arm, mix in TAIL.items()
    }}


def evaluation(path, predictions_path, expected_config, expected_total):
    receipt = read(path)
    assert receipt["config"] == expected_config and receipt["summary"]["num_problems"] == 638
    total = receipt["budget"]["total_flops"]
    assert max(total, expected_total) <= 3e18 and math.isclose(total, expected_total, rel_tol=1e-14)
    predictions = [json.loads(s) for s in predictions_path.read_text().splitlines()]
    assert len(predictions) == len({r["id"] for r in predictions}) == 638
    assert not any(r["over_allowance"] for r in predictions)
    groups = {}
    for subset, n in SUBSETS.items():
        rows = {r["id"]: int(r["correct"]) for r in predictions if f'{r["family"]}/{r["subset"]}' == subset}
        assert len(rows) == n
        reported = receipt["summary"]["subsets"][subset]
        assert reported["n"] == n and reported["accuracy"] == sum(rows.values()) / n
        groups[subset] = rows
    assert np.isclose(receipt["summary"]["final_score"], np.mean([sum(g.values()) / len(g) for g in groups.values()]))
    return receipt, groups


def compare(left, right):
    assert len(left) == len(right) == 3
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    deltas = np.zeros(3)
    for subset, size in SUBSETS.items():
        lhs = [group[subset] for _, group in left]
        rhs = [group[subset] for _, group in right]
        keys = lhs[0].keys()
        assert all(group.keys() == keys for group in lhs + rhs)
        values = np.asarray([[a[k] - b[k] for k in sorted(keys)] for a, b in zip(lhs, rhs)])
        deltas += 25 * values.mean(axis=1)
        combined = values.sum(axis=0)
        support = np.arange(-3, 4)
        freqs = [(combined == v).mean() for v in support]
        draws += 25 * (rng.multinomial(size, freqs, size=len(draws)) @ support) / (3 * size)
    average, sd = deltas.mean(), deltas.std(ddof=1)
    radius = 4.302652729696142 * sd / np.sqrt(3)
    return {"mean_pp": float(average), "seed_deltas_pp": deltas.tolist(),
            "item_ci_pp": np.quantile(draws, [0.025, 0.975]).tolist(),
            "seed_ci_pp": [float(average - radius), float(average + radius)]}


def run_stats(runs):
    scores = np.asarray([100 * r["summary"]["final_score"] for r, _ in runs])
    return {"mean_pct": float(scores.mean()), "seed_sd_pp": float(scores.std(ddof=1)),
            "seed_scores_pct": scores.tolist(),
            "means": {k: float(np.mean([100 * r["summary"]["subsets"][k]["accuracy"] for r, _ in runs]))
                      for k in SUBSETS}}


def collect(root):
    expected = read(root / "preflight.json")
    config = read(CONTROL / "results/seed-1.json")["config"]
    bundles = {"sl192": [], "double": [], "sl192-tail-100": []}
    details = {}
    for seed in SEEDS:
        tag = f"double-s{seed}"
        stem = SCHEDULE / f"results/{tag}-1742"
        parent = expected["parents"][str(seed)]["ledger"]
        bundles["double"].append(evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                            config, parent["train_flops"]))
        control_stem = CONTROL / "results" / (f"seed-{seed}" if seed != 42 else "seed-42-step-871")
        control_meta = read(CONTROL / f"chatsft_checkpoints/seed-{seed}/meta_000871.json")
        control_ledger = control_meta["compute_ledger"]
        assert control_ledger["stages"][:-1] == expected["base"]["stages"]
        bundles["sl192"].append(evaluation(control_stem.with_suffix(".json"),
                                          control_stem.with_name(control_stem.name + "_outputs.jsonl"),
                                          config, control_ledger["train_flops"]))
        old_tail = f"calculator-tail-s{seed}"
        old_meta = read(CALCULATOR / f"nanochat/chatsft_checkpoints/{old_tail}/meta_000100.json")
        old_ledger = old_meta["compute_ledger"]
        assert old_ledger["stages"][:-1] == control_ledger["stages"]
        assert old_ledger["stages"][-1]["mixture"] == TAIL["A"]
        old_stem = CALCULATOR / f"results/{old_tail}-mid"
        bundles["sl192-tail-100"].append(evaluation(
            old_stem.with_suffix(".json"), old_stem.with_suffix(".predictions.jsonl"), config, old_ledger["train_flops"],
        ))
        for arm, mix in TAIL.items():
            for step in STEPS:
                label = f"{arm}-{step}"
                result_tag = f"{arm}-s{seed}-{step}"
                stem = root / f"results/{result_tag}"
                meta = read(root / f"nanochat/chatsft_checkpoints/{arm}-s{seed}/meta_{step:06d}.json")
                ledger = meta["compute_ledger"]
                stage = ledger["stages"][-1]
                assert ledger["stages"][:-1] == parent["stages"]
                assert stage["stage"] == "sft" and stage["step"] == step and stage["tokens"] == step * 98_304
                assert stage["parent"] == f"sft:{tag}:1742" and stage["data"]["sft"] == expected["tail_data"][arm]
                assert stage["mixture"] == mix and math.isclose(
                    stage["flops"], expected["parents"][str(seed)]["tail_flops_at_100"] * step / 100, rel_tol=1e-14,
                )
                assert ledger["train_flops"] == parent["train_flops"] + stage["flops"]
                assert meta["user_config"]["num_iterations"] == 150 and meta["user_config"]["stop_after"] == 100
                assert meta["user_config"]["load_optimizer"] == 0
                assert [meta["user_config"][k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
                counts = meta["consumed_assistant_targets"]
                assert set(counts) == set(expected["tail_data"][arm])
                assert all(v > 0 for v in counts.values()) and sum(counts.values()) <= stage["tokens"]
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    config, ledger["train_flops"])
                receipt, by_subset = result
                assert receipt["model"] == f"sft:{arm}-s{seed}:{step}"
                calls = read(stem.with_suffix(".calls.json"))
                assert calls.keys() == by_subset["math/arithmetic"].keys() | by_subset["math/gsm8k_easy"].keys()
                totals = Counter({name: sum(calls[k]["calls"] > 0 for k in by_subset[name])
                                  for name in ("math/arithmetic", "math/gsm8k_easy")})
                details[result_tag] = {"ledger": ledger, "score": receipt["summary"]["final_score"],
                                       "correct": {k: sum(g.values()) for k, g in by_subset.items()},
                                       "calculator_items": dict(totals), "assistant_targets": counts}
                bundles.setdefault(label, []).append(result)
    summaries = {label: run_stats(runs) for label, runs in bundles.items()}
    for label in ("double", *(f"{arm}-{step}" for arm in TAIL for step in STEPS)):
        refs = ["sl192"] if label == "double" else ["sl192", "double"]
        if label.startswith("B-"):
            refs.append(label.replace("B-", "A-"))
        if label.endswith("-100"):
            refs.append("sl192-tail-100")
        summaries[label]["comparisons"] = {ref: compare(bundles[label], bundles[ref]) for ref in refs}
    late_spread = {}
    for arm in TAIL:
        trajectories = np.asarray([summaries[f"{arm}-{step}"]["seed_scores_pct"] for step in STEPS])
        late_spread[arm] = {"seedwise_pp": np.ptp(trajectories, axis=0).tolist(),
                            "mean_trajectory_pp": float(np.ptp(trajectories.mean(axis=1)))}
    return {"summary": summaries, "runs": details, "late_spread": late_spread}


if __name__ == "__main__":
    action, path = sys.argv[1:]
    print(json.dumps({"preflight": preflight, "collect": collect}[action](Path(path)), indent=2))
