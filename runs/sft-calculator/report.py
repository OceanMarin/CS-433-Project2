"""Verify ledger ancestry and report official per-item and between-seed results."""

import json
from contextlib import redirect_stdout
from pathlib import Path
import sys

import numpy as np


ARMS = ("gsm16", "fit192", "calculator-tail", "regular-tail", "control")
SEEDS = (1, 2, 42)
SUBSETS = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}
ARCHIVE = Path("/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9/nanochat/results")


def read(path):
    return json.loads(path.read_text())


def meta(root, stage, tag, step):
    return read(root / f"nanochat/{stage}_checkpoints/{tag}/meta_{step:06d}.json")


def preflight(root):
    from nanochat.datapipe import fingerprints
    from tasks.registry import build_task
    from trainer import select_gsm8k

    base = meta(root, "base", "pre6977_sft417", 6977)
    ledger = base["compute_ledger"]
    parent, = ledger["stages"]
    assert parent["step"] == 6977 and parent["stage"] == "base_train"
    assert base["user_config"]["embedding_lr"] == 0.3
    assert base["user_config"]["unembedding_lr"] == 0.008
    assert base["user_config"]["matrix_lr"] == 0.02
    data = fingerprints(["gsm8k", "mbpp", "tinygsm", "metamathqa"], "sft")
    cost_per_update = parent["flops"] / parent["tokens"] * 98_304
    controls = {}
    for seed in SEEDS:
        for step in (650, 871):
            row = meta(root, "chatsft", f"seed-{seed}", step)
            assert row["compute_ledger"]["stages"][0] == parent
            sft = row["compute_ledger"]["stages"][1]
            assert sft["data"]["sft"] == data and sft["tokens"] == 98_304 * step
            assert np.isclose(sft["flops"], cost_per_update * step, rtol=1e-12)
            assert (row["max_seq_len"], row["device_batch_size"], row["batch_size"]) == (192, 32, 512)
        controls[seed] = row["compute_ledger"]

    upper_bounds = {arm: (1120 if arm in ARMS[:2] else 1021) * cost_per_update for arm in ARMS[:4]}
    assert all(sft <= 1.69e17 and ledger["train_flops"] + sft <= 3e18 for sft in upper_bounds.values())
    gsm8k, _ = build_task("gsm8k")
    with redirect_stdout(sys.stderr):
        selected = select_gsm8k(gsm8k)
    print(json.dumps({"base": ledger, "controls": controls, "source_fingerprints": data,
                      "cost_per_update": cost_per_update, "sft_upper_bounds": upper_bounds,
                      "gsm8k_rows": len(gsm8k), "fit192_rows": len(selected.indices)}, indent=2))


def predictions(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    records = {r["id"]: r for r in rows}
    assert len(rows) == len(records) == sum(SUBSETS.values())
    assert not any(r["over_allowance"] for r in rows)
    return records


def collect(root):
    data = read(root / "preflight.json")
    results = root / "results"
    receipts, per_item, scores = {}, {}, {}
    for arm in ARMS:
        for phase in ("final", "mid"):
            for seed in SEEDS:
                label = f"{arm}-s{seed}-{phase}"
                path = results / f"{label}.json"
                call_path = results / f"{label}.calls.json"
                if not path.exists() or not call_path.exists():
                    continue
                evaluation = read(path)
                rows = predictions(results / f"{label}.predictions.jsonl")
                _, tag, step = evaluation["model"].split(":")
                step = int(step)
                saved = meta(root, "chatsft", tag, step)
                ledger = saved["compute_ledger"]
                assert ledger["stages"][:1] == data["base"]["stages"]
                sft_stages = ledger["stages"][1:]
                if arm.endswith("-tail"):
                    assert ledger["stages"][:-1] == data["controls"][str(seed)]["stages"]
                    assert sft_stages[-1]["parent"] == f"sft:seed-{seed}:871"
                    assert step == (150 if phase == "final" else 100)
                else:
                    assert len(sft_stages) == 1
                final_stage = sft_stages[-1]
                assert final_stage["step"] == saved["step"] == step
                assert final_stage["tokens"] == 98_304 * step
                assert all(data["source_fingerprints"][key] == value
                           for key, value in final_stage["data"]["sft"].items())
                assert np.isclose(final_stage["flops"], step * data["cost_per_update"], rtol=1e-12)
                budget = evaluation["budget"]
                assert sum(s["flops"] for s in sft_stages) == budget["sft_flops"] <= 1.69e17
                assert np.isclose(ledger["train_flops"], budget["total_flops"], rtol=1e-15)
                assert max(ledger["train_flops"], budget["total_flops"]) <= 3e18
                assert budget["rl_flops"] == budget["data_flops"] == 0
                if arm == "control" and phase == "final":
                    archive = f"seed-{seed}" if seed != 42 else "seed-42-step-871"
                    reference = predictions(ARCHIVE / f"{archive}_outputs.jsonl")
                    assert all(reference[k]["output"] == r["output"] for k, r in rows.items())
                count = {}
                per_item[label] = {}
                for subset, size in SUBSETS.items():
                    flags = {k: int(r["correct"]) for k, r in rows.items() if r["subset"] == subset}
                    assert len(flags) == size
                    count[subset] = sum(flags.values())
                    per_item[label][subset] = flags
                score = sum(count[s] / SUBSETS[s] for s in SUBSETS) / 4
                assert np.isclose(score, evaluation["summary"]["final_score"], rtol=1e-12)
                scores[label] = score * 100
                calls = read(call_path)
                diagnostics = {}
                for subset in ("arithmetic", "gsm8k_easy"):
                    assert set(per_item[label][subset]) <= calls.keys()
                    observations = [calls[k] for k in per_item[label][subset]]
                    diagnostics[subset] = {
                        "markers": sum(r["markers"] for r in observations),
                        "items_called": sum(r["calls"] > 0 for r in observations),
                        "items_returned": sum(r["returned"] > 0 for r in observations),
                        "correct_with_call": sum(
                            flag for key, flag in per_item[label][subset].items() if calls[key]["calls"]
                        ),
                    }
                receipts[label] = {
                    "model": evaluation["model"], "updates": sum(s["step"] for s in sft_stages),
                    "score_pct": scores[label], "correct": count, "calls": diagnostics, "budget": budget,
                }

    comparisons = {}
    for arm in ARMS[:-1]:
        for phase in ("final", "mid"):
            left = [f"{arm}-s{seed}-{phase}" for seed in SEEDS]
            refs = ["control", "regular-tail"] if arm == "calculator-tail" else ["control"]
            for ref in refs:
                ref_phase = "final" if arm.endswith("-tail") and ref == "control" else phase
                right = [f"{ref}-s{seed}-{ref_phase}" for seed in SEEDS]
                if not all(label in scores for label in left + right):
                    continue
                pairs = [scores[a] - scores[b] for a, b in zip(left, right)]
                rng = np.random.default_rng(42)
                draws = np.zeros(20_000)
                for subset, size in SUBSETS.items():
                    ids = sorted(per_item[left[0]][subset])
                    assert all(per_item[label][subset].keys() == set(ids) for label in left + right)
                    diffs = np.array([
                        sum(per_item[a][subset][k] - per_item[b][subset][k] for a, b in zip(left, right))
                        for k in ids
                    ])
                    support, counts = np.unique(diffs, return_counts=True)
                    draws += (rng.multinomial(size, counts / size, size=len(draws)) @ support) * (25 / (size * len(SEEDS)))
                comparisons[f"{arm}-{phase}-vs-{ref}"] = {
                    "mean_pct": float(np.mean([scores[a] for a in left])),
                    "control_mean_pct": float(np.mean([scores[b] for b in right])),
                    "seed_sd_pp": float(np.std([scores[a] for a in left], ddof=1)),
                    "delta_by_seed_pp": pairs, "delta_sd_pp": float(np.std(pairs, ddof=1)),
                    "delta_mean_pp": float(np.mean(pairs)),
                    "item_bootstrap_95_pp": np.quantile(draws, [0.025, 0.975]).tolist(),
                }
    print(json.dumps({"receipts": receipts, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    command, path = sys.argv[1:]
    {"preflight": preflight, "collect": collect}[command](Path(path))
