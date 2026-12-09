"""Verify W5b receipts and compare the same seed and item across checkpoints."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

from tasks.eval_suite import load_suite, math_answers_match


SEEDS = (1, 2, 42)
SCREEN = ("tiny08", "tiny17", "lower-lr")
CONTROL = ("calculator-tail", "regular-tail")
SUBSETS = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}
CALCULATOR = "gsm8k:16,mbpp:8"
RECIPES = {
    "tiny08": (CALCULATOR + ",tinygsm:0.08", 0.8),
    "tiny17": (CALCULATOR + ",tinygsm:0.17", 0.8),
    "lower-lr": (CALCULATOR, 0.4),
    "calculator-tail": (CALCULATOR, 0.8),
    "regular-tail": ("gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5", 0.8),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def predictions(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    data = {row["id"]: row for row in rows}
    assert len(rows) == len(data) == 638 and not any(r["over_allowance"] for r in rows)
    return data


def paired(left, right):
    rng = np.random.default_rng(42)
    bootstrap = np.zeros(20_000)
    for subset, n in SUBSETS.items():
        ids = sorted(k for k, row in left[0].items() if row["subset"] == subset)
        assert len(ids) == n
        differences = [sum(int(a[k]["correct"]) - int(b[k]["correct"]) for a, b in zip(left, right)) for k in ids]
        support, freq = np.unique(differences, return_counts=True)
        bootstrap += (rng.multinomial(n, freq / n, size=len(bootstrap)) @ support) * 25 / (n * len(SEEDS))
    return np.quantile(bootstrap, [0.025, 0.975]).tolist()


def score_group(rows):
    scores = [row["score"] for row in rows]
    return {"mean": mean(scores), "seed_sd": stdev(scores)}


def main():
    root, original = map(Path, sys.argv[1:3])
    stage = sys.argv[3]
    source = read(original / "preflight.json")
    math = {r["id"]: r["answer"] for r in load_suite("data/val", families=("math",))}
    groups, comparisons, all_rows, all_predictions = {}, {}, {}, {}
    setups = [(f"screen-{arm}", (100, 125, 150), 150) for arm in SCREEN]
    setups += [(arm, (100, 150), 150) for arm in CONTROL]
    if stage == "full":
        sweep = (root / "sweep-arm").read_text().strip()
        setups.append((f"sweep-{sweep}", range(25, 201, 25), 200))
    for arm, steps, cap in setups:
        for step in steps:
            runs = []
            for seed in SEEDS:
                tag = f"{arm}-s{seed}"
                label = f"{tag}-{step}"
                result = root / "results" / label
                evaluation = read(result.with_suffix(".json"))
                rows = predictions(result.with_suffix(".predictions.jsonl"))
                calls = read(result.with_suffix(".calls.json"))
                assert calls.keys() == math.keys()
                assert evaluation["model"] == f"sft:{tag}:{step}"
                saved = read(root / f"nanochat/chatsft_checkpoints/{tag}/meta_{step:06d}.json")
                ledger = saved["compute_ledger"]
                sft = ledger["stages"][-1]
                assert ledger["stages"][:-1] == source["controls"][str(seed)]["stages"]
                assert sft["stage"] == "sft" and sft["step"] == step and sft["tokens"] == 98_304 * step
                assert sft["parent"] == f"sft:seed-{seed}:871"
                assert np.isclose(sft["flops"], step * source["cost_per_update"], rtol=1e-12)
                assert all(source["source_fingerprints"][k] == v for k, v in sft["data"]["sft"].items())
                budget = evaluation["budget"]
                assert budget["sft_flops"] == sum(s["flops"] for s in ledger["stages"][1:]) <= 1.69e17
                assert np.isclose(budget["total_flops"], ledger["train_flops"], rtol=1e-15)
                assert max(budget["total_flops"], ledger["train_flops"]) <= 3e18
                assert saved["user_config"]["num_iterations"] == cap
                recipe = arm.removeprefix("screen-").removeprefix("sweep-")
                assert (sft["mixture"], saved["user_config"]["init_lr_frac"]) == RECIPES[recipe]
                assert (saved["max_seq_len"], saved["device_batch_size"], saved["batch_size"]) == (192, 32, 512)
                assert saved["user_config"]["load_optimizer"] == 0
                assert budget["rl_flops"] == budget["data_flops"] == 0
                if arm in CONTROL:
                    phase = "mid" if step == 100 else "final"
                    previous = predictions(original / f"results/{tag}-{phase}.predictions.jsonl")
                    assert all(previous[k]["output"] == row["output"] for k, row in rows.items())
                count = Counter(r["subset"] for r in rows.values() if r["correct"])
                score = sum(count[s] / n for s, n in SUBSETS.items()) * 25
                assert np.isclose(score, evaluation["summary"]["final_score"] * 100)
                diagnostic = Counter()
                for key, calc in calls.items():
                    if not key.startswith("arithmetic/"):
                        continue
                    row = rows[key]
                    diagnostic["called"] += calc["calls"] > 0
                    if row["correct"]:
                        continue
                    if not calc["calls"]:
                        diagnostic["no_call"] += 1
                        continue
                    diagnostic["failed_called"] += 1
                    returns = calc["returns"]
                    matched = [math_answers_match(value, math[key]) for value in returns]
                    if not any(matched):
                        diagnostic["no_correct_return"] += 1
                    elif any(matched[:-1]) and not matched[-1] and math_answers_match(row["extracted"], returns[-1]):
                        diagnostic["later_return_selected"] += 1
                    else:
                        diagnostic["other_correct_return_lost"] += 1
                    diagnostic["failed_called_truncated"] += calc["truncated"]
                runs.append(label)
                all_predictions[label] = rows
                all_rows[label] = {
                    "score": score, "correct": dict(count), "arithmetic": dict(diagnostic),
                    "gsm8k_called": sum(value["calls"] > 0 for key, value in calls.items() if key.startswith("gsm8k_easy/")),
                    "budget": budget, "mixture": sft["mixture"], "lr": saved["user_config"]["init_lr_frac"],
                }
            groups[f"{arm}-{step}"] = {"runs": runs, **score_group([all_rows[label] for label in runs])}

    for name, group in groups.items():
        if name.startswith(CONTROL):
            continue
        arm, step = name.rsplit("-", 1)
        for control in CONTROL:
            for reference in ([100, 150] if int(step) == 150 and arm.startswith("screen-") else [100]):
                key = f"{control}-{reference}"
                base = groups[key]
                diff = [all_rows[a]["score"] - all_rows[b]["score"]
                        for a, b in zip(group["runs"], base["runs"])]
                comparisons[f"{name}-vs-{key}"] = {
                    "delta_mean": mean(diff), "delta_by_seed": diff, "delta_seed_sd": stdev(diff),
                    "item_ci": paired([all_predictions[a] for a in group["runs"]],
                                      [all_predictions[b] for b in base["runs"]]),
                }
    def late(arm):
        scores = [groups[f"screen-{arm}-{step}"]["mean"] for step in (100, 125, 150)]
        return {"mean": mean(scores), "min": min(scores), "max": max(scores)}
    stability = {arm: late(arm) for arm in SCREEN}
    winner = max(SCREEN[:2], key=lambda arm: (stability[arm]["mean"], stability[arm]["min"]))
    if stage == "full":
        assert sweep == winner
    print(json.dumps({"screen_stability": stability, "sweep_arm": winner, "groups": groups,
                      "comparisons": comparisons, "runs": all_rows}, indent=2))


if __name__ == "__main__":
    main()
