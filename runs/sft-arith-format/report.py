"""Verify W26 and report paired official validation results."""

from collections import Counter
from importlib import import_module
from pathlib import Path
import json
import math
import sys

from combo_reference import compare, evaluation, read, run_stats, SEEDS, STEPS, SUBSETS
from nanochat.datapipe import fingerprints
from select_rows import digest
from tasks.eval_suite import load_suite, parse_number
from tasks.registry import build_sft_mixture, mixture_sources


BASE_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
ADDED_ROWS = 2048
ARMS = {"c": "Control", "g": "Structured GSM8K", "m": "Direct MetaMathQA"}
OPS = {"a": "addition", "s": "subtraction", "m": "multiplication", "c": "compound"}
w20 = import_module("w20_report")


def preflight(root):
    # Reuse W20's model, parent and official evaluator checks.
    plan = w20.preflight(root)
    audit = read(root / "selection-census.json") | read(root / "other-census.json")
    assert fingerprints(list(audit), "sft") == {s: a["manifest_fingerprint"] for s, a in audit.items()}
    assert {s for s, a in audit.items() if a["counts"]["rows_with_calls"]} == {"gsm8k"}
    selected_mixture = import_module("w26-trainer").selected_mixture
    arms = {}
    control_rows = None
    for arm, source in (("c", None), ("g", "gsm8k"), ("m", "metamathqa")):
        mix = BASE_MIX + (",metamathqa:0" if arm == "m" else "")
        selection = None
        if source:
            candidates = audit[source]["candidates"]
            # Prefer shorter candidates when the equal dose leaves a partial pass.
            ordered = sorted(candidates, key=lambda k: (candidates[k][0], int(k)))
            indices = list(map(int, ordered))
            assert 1 < len(indices) <= ADDED_ROWS
            selection = {"source": source, "tag": f"w26_{source}", "indices": indices,
                         "added_rows": ADDED_ROWS, "sha256": digest(indices),
                         "groups": dict(Counter(v[1] for v in candidates.values()))}
        train, _, description = selected_mixture(mix, selection, build_sft_mixture)
        if source:
            assert len(train) == control_rows + ADDED_ROWS
            added = train.tasks[-1]
            original = added.task[added.indices[0]]
            assert added[0] == {**original, "_combo_source": selection["tag"]}
        else:
            control_rows = len(train)
        arms[arm] = {"mixture": mix, "rows": len(train), "description": description, "selection": selection}
    plan["arms"] = arms
    plan["geometry"] = {}
    plan["data"] = {arm: fingerprints(mixture_sources(spec["mixture"]), "sft") for arm, spec in arms.items()}
    return plan


def checkpoint(root, plan, arm, seed, step):
    # W20 checks model geometry, schedule, parent lineage, ledger and data fingerprints.
    w20.ARMS = {key: (spec["mixture"], "") for key, spec in plan["arms"].items()}
    w20.GEOMETRY = {}
    ledger, targets = w20.verified_tail(root, plan, arm, seed, step, root)
    expected = plan["arms"][arm]
    selection = read(root / f"selection/{arm}-s{seed}.json")
    assert selection["seed"] == seed and selection["max_tokens"] == 193
    assert selection["mixture_rows"] == expected["rows"] and selection["description"] == expected["description"]
    assert 0 < sum(targets.values()) <= step * w20.POS
    if expected["selection"] is not None:
        assert targets[expected["selection"]["tag"]] > 0
    return ledger["train_flops"], targets


def arithmetic_groups():
    groups = {}
    for item in load_suite("data/val", families=("math",)):
        if item["subset"] == "arithmetic":
            op = OPS[item["id"].split("/")[1].split("-")[0][-1]]
            value = parse_number(item["answer"])
            assert value is not None and math.isfinite(value)
            sign = "negative" if value < 0 else "positive" if value > 0 else "zero"
            groups[item["id"]] = ("all", op, sign, f"{op}, {sign}")
    assert len(groups) == 200
    return groups


def collect(root):
    plan = read(root / "preflight.json")
    run_groups, rows, missing = {}, {}, []
    buckets = arithmetic_groups()
    for step in (75, 50, 100):
        for arm in ARMS:
            runs = []
            for seed in SEEDS:
                key = f"{arm}-s{seed}-{step}"
                stem = root / f"results/{key}"
                score_path, predictions, calls_path = [
                    stem.with_suffix(suffix) for suffix in (".json", ".predictions.jsonl", ".calls.json")
                ]
                if not all(p.is_file() for p in (score_path, predictions, calls_path)):
                    missing.append(key)
                    continue
                flops, targets = checkpoint(root, plan, arm, seed, step)
                result = evaluation(score_path, predictions, plan["eval_config"], flops)
                assert result[0]["model"] == f"sft:{arm}-s{seed}:{step}"
                arithmetic = result[1]["math/arithmetic"]
                calls = read(calls_path)
                assert arithmetic.keys() == buckets.keys()
                assert calls.keys() == arithmetic.keys() | result[1]["math/gsm8k_easy"].keys()
                breakdown = {}
                for item, correct in arithmetic.items():
                    called, returned = (calls[item][field] > 0 for field in ("calls", "returned"))
                    for group in buckets[item]:
                        breakdown.setdefault(group, Counter()).update(
                            {"trials": 1, "correct": correct, "called": called, "returned": returned,
                             "correct_called": correct and called}
                        )
                rows[key] = {"scores": result[0]["summary"], "flops": flops,
                             "assistant_targets": targets, "arithmetic": breakdown}
                runs.append(result)
            if len(runs) == len(SEEDS):
                run_groups[arm, step] = runs
    summary = {}
    for (arm, step), runs in run_groups.items():
        entry = run_stats(runs)
        if arm != "c" and ("c", step) in run_groups:
            control = run_groups["c", step]
            entry["comparison"] = compare(runs, control)
            control_means = run_stats(control)["means"]
            entry["subset_delta_pp"] = {k: entry["means"][k] - control_means[k] for k in SUBSETS}
        summary[f"{arm}/{step}"] = entry
    return {"summary": summary, "rows": rows, "missing": missing}


def markdown(root):
    data = collect(root)
    print("## Three-seed means\n")
    print("Tail update 75 is primary. Paired intervals compare with the same-array control at the same step.")
    print("Item intervals resample 20,000 times within subsets. Seed intervals use paired t intervals over three seeds.\n")
    print("| Arm | Update | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall Δ pp | Item 95% CI | Seed 95% CI |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for key, entry in data["summary"].items():
        arm, step = key.split("/")
        means = " | ".join(w20.pct(entry["means"][subset]) for subset in SUBSETS)
        comp = entry.get("comparison")
        delta = "— | — | —" if comp is None else (
            f"{comp['mean_pp']:+.2f} | {w20.ci(comp['item_ci_pp'])} | {w20.ci(comp['seed_ci_pp'])}")
        print(f"| {ARMS[arm]} | {step} | {entry['mean_pct']:.2f}% | {means} | {delta} |")
    for arm, label in ARMS.items():
        if all(f"{arm}/{step}" in data["summary"] for step in STEPS):
            peak = max(STEPS, key=lambda step: data["summary"][f"{arm}/{step}"]["mean_pct"])
            mean = data["summary"][f"{arm}/{peak}"]["mean_pct"]
            print(f"\nValidation-selected peak for {label} was {mean:.2f}% at tail update {peak}.")
    print("\n## Arithmetic at tail update 75\n")
    print("| Arm | Group | Correct / trials | Called / trials | Returned / trials | Correct / called |")
    print("|---|---|---:|---:|---:|---:|")
    for arm, label in ARMS.items():
        if f"{arm}/75" not in data["summary"]:
            continue
        totals = {}
        for seed in SEEDS:
            for group, counts in data["rows"][f"{arm}-s{seed}-75"]["arithmetic"].items():
                totals.setdefault(group, Counter()).update(counts)
        for group, c in sorted(totals.items()):
            n = c["trials"]
            print(f"| {label} | {group} | {c['correct']}/{n} ({100*c['correct']/n:.1f}%) | "
                  f"{c['called']}/{n} ({100*c['called']/n:.1f}%) | {c['returned']}/{n} | "
                  f"{c['correct_called']}/{c['called']} |")
    print("\n## Checkpoint evidence\n")
    print("| Run | Overall | Arithmetic | Called | Selected target share | Total training FLOPs |")
    print("|---|---:|---:|---:|---:|---:|")
    for key, row in data["rows"].items():
        scores, targets = row["scores"], row["assistant_targets"]
        selected = sum(value for name, value in targets.items() if name.startswith("w26_"))
        print(f"| {key} | {100*scores['final_score']:.2f}% | "
              f"{100*scores['subsets']['math/arithmetic']['accuracy']:.2f}% | "
              f"{row['arithmetic']['all']['called']}/200 | {100*selected/sum(targets.values()):.2f}% | "
              f"{row['flops']:.12e} |")
    if data["missing"]:
        print("\nPending checkpoints are " + ", ".join(data["missing"]) + ".")


if __name__ == "__main__":
    action, directory, *args = sys.argv[1:]
    root = Path(directory)
    if action == "mixture":
        print(read(root / "preflight.json")["arms"][args[0]]["mixture"])
    elif action == "markdown":
        markdown(root)
    else:
        print(json.dumps({"preflight": preflight, "collect": collect}[action](root), indent=2))
