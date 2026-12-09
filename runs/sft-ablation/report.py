"""Verify frozen inputs, then join official receipts and bootstrap paired differences."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ARCHIVE = Path("/scratch/bche/cs433-marin-integration-9796ab9")
FUTURE_PRETRAIN = 405_721_225_101_312 * 6_977
SFT_CAP = 1.69e17
SUBSETS = {"math/arithmetic": 200, "math/gsm8k_easy": 147, "code/python_math": 200, "code/mbpp_easy": 91}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arms(root):
    with (root / "runner/arms.tsv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def preflight(root):
    import os
    from tasks.registry import mixture_sources
    from nanochat.datapipe import fingerprints

    base = next((root / "nanochat/base_checkpoints").glob("*/meta_002457.json"))
    base_meta = read(base)
    control = read(ARCHIVE / "nanochat/chatsft_checkpoints/cd25/meta_000871.json")
    parent, sft = control["compute_ledger"]["stages"]
    assert base_meta["compute_ledger"]["stages"] == [parent]
    assert Path(os.environ["NANOCHAT_BASE_DIR"]).resolve() == (root / "nanochat").resolve()
    assert fingerprints(list(sft["data"]["sft"]), "sft") == sft["data"]["sft"]
    flops_per_token = parent["flops"] / parent["tokens"]
    assert flops_per_token == sft["flops"] / sft["tokens"]
    result = {}
    for arm in arms(root):
        context, batch, microbatch, iterations = (int(arm[key]) for key in ("context", "sequences", "microbatch", "iterations"))
        assert context <= base_meta["model_config"]["sequence_len"] and batch % microbatch == 0
        assert batch * context == 98_304 and microbatch * context == 6_144
        worst = iterations * batch * context * flops_per_token
        assert worst <= SFT_CAP
        assert FUTURE_PRETRAIN + worst <= 3e18
        fp = fingerprints(mixture_sources(arm["mixture"]), "sft")
        result[arm["arm"]] = {"settings": arm, "data_fingerprints": fp, "sft_cap_flops": worst}
    return result


def predictions(path):
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    out = {r["id"]: r for r in entries}
    assert len(entries) == len(out) == sum(SUBSETS.values())
    assert not any(r["over_allowance"] for r in entries)
    assert {k: sum(f'{r["family"]}/{r["subset"]}' == k for r in entries) for k in SUBSETS} == SUBSETS
    return out


def paired(left, right, seed=42):
    return paired_seeds([left], [right], seed)


def paired_seeds(left, right, seed=42):
    n_seeds = len(left)
    assert n_seeds == len(right)
    keys = left[0].keys()
    assert all(rows.keys() == keys for rows in left + right)
    rng = np.random.default_rng(seed)
    draws = np.zeros(20_000)
    observed = 0.0
    support = np.arange(-n_seeds, n_seeds + 1)
    for subset, count in SUBSETS.items():
        values = np.asarray([
            sum(int(a[key]["correct"]) - int(b[key]["correct"]) for a, b in zip(left, right))
            for key in sorted(keys) if f'{left[0][key]["family"]}/{left[0][key]["subset"]}' == subset
        ])
        assert len(values) == count
        freqs = [(values == value).mean() for value in support]
        sampled = rng.multinomial(count, freqs, size=len(draws))
        draws += (sampled @ support) / (4 * count * n_seeds)
        observed += values.mean() / (4 * n_seeds)
    low, high = np.quantile(100 * draws, [0.025, 0.975])
    return [100 * observed, float(low), float(high)]


def record(label, model, eval_path, predictions_path, root, parent, reference):
    evaluation = read(eval_path)
    summary = evaluation["summary"]
    predictions_by_id = predictions(predictions_path)
    counts = {k: sum(r["correct"] for r in predictions_by_id.values() if f'{r["family"]}/{r["subset"]}' == k) for k in SUBSETS}
    assert all(summary["subsets"][k]["accuracy"] == counts[k] / num for k, num in SUBSETS.items())
    assert np.isclose(summary["final_score"], sum(counts[k] / n for k, n in SUBSETS.items()) / 4)
    assert evaluation["model"] == model or label == "control"
    _, tag, step = model.split(":")
    meta = read(root / f"nanochat/chatsft_checkpoints/{tag}/meta_{int(step):06d}.json")
    ledger = meta["compute_ledger"]
    assert len(ledger["stages"]) == 2
    actual_parent, sft = ledger["stages"]
    assert parent == actual_parent
    assert sft["step"] == meta["step"] == int(step)
    assert sft["tokens"] == meta["total_batch_size"] * meta["step"] == 98_304 * meta["step"]
    assert np.isclose(sft["flops"], sft["tokens"] * (parent["flops"] / parent["tokens"]), rtol=1e-12)
    assert ledger["train_flops"] == parent["flops"] + sft["flops"]
    assert ledger["train_flops"] == evaluation["budget"]["total_flops"]
    assert sft["flops"] == evaluation["budget"]["sft_flops"] <= SFT_CAP
    return {
        "label": label, "model": model, "scores": summary, "correct_counts": counts, "step": int(step),
        "compute_ledger": ledger, "vs_final_control_pp": paired(predictions_by_id, reference),
        "projected_total_at_6977_pretrain_updates": FUTURE_PRETRAIN + sft["flops"],
        "meta": meta["user_config"], "predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
    }


def collect(root):
    history = ARCHIVE / "nanochat/results"
    historical_predictions = history / "cd25_outputs.jsonl"
    reference = predictions(historical_predictions)
    parent = read(ARCHIVE / "nanochat/chatsft_checkpoints/cd25/meta_000871.json")["compute_ledger"]["stages"][0]
    rows = {"control": record("control", "sft:cd25:871", history / "cd25.json", historical_predictions, root, parent, reference)}
    historical_config = read(history / "cd25.json")["config"]
    input_checks = read(root / "preflight.json")
    labels = ["control-intermediate"] + [label for a in arms(root) for label in (a["arm"], a["arm"] + "-intermediate")]
    intermediate_reference = root / "results/control-intermediate.predictions.jsonl"
    mid = predictions(intermediate_reference) if intermediate_reference.exists() else None
    for label in labels:
        evaluation = root / f"results/{label}.json"
        if not evaluation.exists():
            continue
        receipt = read(evaluation)
        assert receipt["config"] == historical_config
        result = record(label, receipt["model"], evaluation, root / f"results/{label}.predictions.jsonl", root, parent, reference)
        arm = label.removesuffix("-intermediate")
        if arm in input_checks:
            expected = input_checks[arm]
            assert result["compute_ledger"]["stages"][-1]["data"]["sft"] == expected["data_fingerprints"]
            for saved, setting in (("max_seq_len", "context"), ("batch_size", "sequences"),
                                   ("device_batch_size", "microbatch"), ("num_iterations", "iterations")):
                assert result["meta"][saved] == int(expected["settings"][setting])
            assert result["meta"]["mixture"] == expected["settings"]["mixture"]
        if mid is not None and label.endswith("-intermediate"):
            result["vs_intermediate_control_pp"] = paired(
                predictions(root / f"results/{label}.predictions.jsonl"), mid,
            )
        rows[label] = result
    return rows


def seed_report(root):
    results = collect(root)
    diagnostic_root = Path("/scratch/bche/cs433-sft-diagnosis-9796ab9/runner")
    by_arm = {}
    labels = ("control", "context384", "less-metamath", "more-mbpp", "double-pass")
    history = ARCHIVE / "nanochat/results/cd25_outputs.jsonl"
    critical_t_2df = 4.302652729696142
    for stage in ("final", "intermediate"):
        suffix = "" if stage == "final" else "-intermediate"
        references = [f"control-s1{suffix}", f"control-s2{suffix}", "control" + suffix]
        for arm in labels:
            names = [f"{arm}-s1{suffix}", f"{arm}-s2{suffix}", arm + suffix]
            if not all(name in results for name in references + names):
                continue
            def rows(name):
                source = history if name == "control" else root / f"results/{name}.predictions.jsonl"
                return predictions(source)

            left, right = [rows(name) for name in names], [rows(name) for name in references]
            run_scores = np.asarray([100 * results[name]["scores"]["final_score"] for name in names])
            ref_scores = np.asarray([100 * results[name]["scores"]["final_score"] for name in references])
            differences = run_scores - ref_scores
            mean = differences.mean()
            sd = differences.std(ddof=1)
            radius = critical_t_2df * sd / np.sqrt(3)
            subsets = np.asarray([
                [100 * results[name]["correct_counts"][key] / SUBSETS[key] for key in SUBSETS] for name in names
            ])
            item_bootstrap = paired_seeds(left, right)
            assert np.isclose(mean, item_bootstrap[0])
            raw = {}
            if stage == "final":
                for seed, name in zip((1, 2, 42), names):
                    path = diagnostic_root / "raw-audit.json" if name == "control" else root / f"results/{name}.diagnostic.json"
                    if path.exists():
                        raw[seed] = read(path)["summary"]["arithmetic"]
                        assert raw[seed]["count"] == SUBSETS["math/arithmetic"]
                        assert raw[seed]["correct"] == results[name]["correct_counts"]["math/arithmetic"]
            by_arm.setdefault(arm, {})[stage] = {
                "seed_order": [1, 2, 42], "labels": names,
                "seed_scores_pct": run_scores.tolist(), "mean_score_pct": float(run_scores.mean()),
                "score_sd_pp": float(run_scores.std(ddof=1)),
                "subset_mean_pct": dict(zip(SUBSETS, subsets.mean(axis=0).tolist())),
                "subset_sd_pp": dict(zip(SUBSETS, subsets.std(axis=0, ddof=1).tolist())),
                "delta_by_seed_pp": differences.tolist(), "seed_delta_sd_pp": float(sd),
                "seed_paired_t95_pp": [float(mean - radius), float(mean + radius)],
                "item_bootstrap_delta_and_ci_pp": item_bootstrap,
                "arithmetic_raw_by_seed": raw,
            }
    return by_arm


if __name__ == "__main__":
    operation, root_path = sys.argv[1:]
    root = Path(root_path)
    function = {"preflight": preflight, "collect": collect, "seed-report": seed_report}[operation]
    print(json.dumps(function(root), indent=2))
