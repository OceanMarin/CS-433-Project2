"""Render W30 proxy receipts against held-out-base three-seed SFT panels."""

from collections import defaultdict
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from prepare import digest
from targets import vector


W2 = "fullbudget-mixture/d14-20-40-40-s42"
COLD = "cold-rebuild/d14-20-40-40-s42"
PRIMARY = ("fewshot_macro_pct", "answer_macro_bpb", "target_macro_bpb", "general_macro_bpb")


def committed_targets(items):
    cold = Path("/scratch/bche/cs433-d14-cold-audit-ctx_8effedc19836")
    repeats = Path("/scratch/bche/cs433-d14-sft-repeats-ctx_1d01d0e2772c")
    panels = []
    for base in (W2, COLD):
        for step in (50, 75, 100):
            paths = []
            for seed in (1, 2, 42):
                directory = cold / f"cold-s{seed}" if base == COLD else (
                    cold / "w2-s1" if seed == 1 else repeats / f"B-s{seed}"
                )
                paths.append(directory / "results" / f"t-s{seed}-{step}.predictions.jsonl")
            if not all(path.is_file() for path in paths):
                print(f"Committed panel unavailable: {base} at {step}.\n")
                continue
            panels.append({"base_id": base, "recipe": "committed-final", "step": step,
                           "depth": 14, "compute_e18": 2.8, "contract": "W22 committed recipe",
                           "paths": list(map(str, paths)), "correctness": [vector(p, items) for p in paths]})
    return panels


def ranks(values):
    _, inv, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inv]


def rho(x, y):
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return np.corrcoef(ranks(x), ranks(y))[0, 1]


def leave_one_out(x, y):
    if len(x) < 3:
        return None
    predictions, null = [], []
    for idx in range(len(x)):
        keep = np.arange(len(x)) != idx
        t, s = x[keep], y[keep]
        dx = t - t.mean()
        variance = dx @ dx
        slope = max(0.0, (dx @ (s - s.mean())) / variance) if variance else 0.0
        predictions.append(s.mean() + slope * (x[idx] - t.mean()))
        null.append(s.mean())
    return np.abs(predictions - y).mean(), np.abs(null - y).mean(), rho(predictions, y)


def percent(correctness, strata):
    return 25 * sum(correctness[..., idx].mean(axis=-1) for idx in strata)


def interval(a, b, strata):
    diff = a - b
    rng = np.random.default_rng(433)
    paired = diff.mean(axis=0)
    draws = np.zeros(20_000)
    for idx in strata:
        draws += 25 * paired[rng.choice(idx, size=(len(draws), len(idx)), replace=True)].mean(axis=1)
    lo, hi = np.quantile(draws, (0.025, 0.975))
    per_seed = percent(diff, strata)
    half_width = 4.30265273 * per_seed.std(ddof=1) / np.sqrt(3)
    mean = per_seed.mean()
    return f"| {mean:+.2f} | [{lo:+.2f}, {hi:+.2f}] | [{mean-half_width:+.2f}, {mean+half_width:+.2f}] |"


def group_name(key):
    recipe, step, depth, compute, layout = key
    return f"{recipe} step {step}, d{depth}, {compute:.1f}e18 base FLOPs, contract {layout}"


def main(root):
    frozen = json.loads((root / "targets.json").read_text(encoding="utf-8"))
    items = frozen["items"]
    subsets = np.array([subset for _, subset in items])
    strata = [np.flatnonzero(subsets == subset) for subset in np.unique(subsets)]
    inventory = json.loads((root / "inventory.json").read_text())
    available = {r["base_id"]: r for r in inventory["available"]}
    input_sha = digest(root / "probes.json")
    scores = {}
    for path in sorted((root / "scores").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        base = row["base_id"]
        assert base not in scores and base in available
        assert row["weights_sha256"] == available[base]["weights_sha256"] and row["probe_sha256"] == input_sha
        records = row["fewshot_items"]
        assert len(records) == len(items) and {(r["id"], r["subset"]) for r in records} == {
            tuple(item) for item in items
        }
        scores[base] = row

    print("# W30 base-proxy results\n")
    print(f"{len(scores)}/{len(available)} available frozen bases have compatible proxy receipts. "
          f"Probe SHA-256 is `{input_sha}`.\n")
    incomplete = [*sorted(available.keys() - scores.keys()), *(r["base_id"] for r in inventory["missing"])]
    if incomplete:
        print("Pending or unavailable bases: " + ", ".join(incomplete) + ".\n")
    if not scores:
        return
    print("| Base | Few-shot macro % | Answer BPB | Targeted BPB | General BPB | Seconds | Budget status |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for base, row in sorted(scores.items()):
        cells = " | ".join(f"{row['metrics'][key]:.5f}" for key in PRIMARY)
        print(f"| {base} | {cells} | {row['seconds']:.1f} | {row['budget_status']} |")

    panels = frozen["panels"] + committed_targets(items)
    print("\n## Matched SFT panels\n")
    groups = defaultdict(list)
    layouts = defaultdict(dict)
    for panel in panels:
        base = panel["base_id"]
        prefix = (panel["recipe"], panel["step"], panel["depth"], panel["compute_e18"])
        layout = layouts[prefix].setdefault(panel["contract"], len(layouts[prefix]) + 1)
        if base not in scores:
            continue
        row = scores[base]
        if row["budget_status"] == "SCOUTING ONLY, not submittable":
            continue
        bit_matrix = np.array([[int(bit) for bit in seed] for seed in panel["correctness"]])
        seed_values = percent(bit_matrix, strata)
        groups[(*prefix, layout)].append((base, seed_values, bit_matrix, row["metrics"]))

    print("| Cohort | Base | Seed 1 % | Seed 2 % | Seed 42 % | Mean % |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for key, group in sorted(groups.items()):
        for base, y, _, _ in group:
            print(f"| {group_name(key)} | {base} | {y[0]:.2f} | {y[1]:.2f} | {y[2]:.2f} | {y.mean():.2f} |")

    print("\n### Within-cohort rank and held-out-base calibration\n")
    print("The positive direction is higher accuracy or lower BPB. LOO fits one nonnegative slope and an "
          "intercept on the other bases in the same cohort. The null predicts their mean. "
          "Metric choice and these estimates share the archive, so ranking multiple candidates is exploratory.\n")
    print("| Cohort | n | Metric | Spearman ρ | LOO MAE pp | Null MAE pp | LOO ρ |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for key, group in sorted(groups.items()):
        if len(group) < 2:
            continue
        y = np.array([row[1].mean() for row in group])
        for metric in sorted(group[0][3], key=lambda name: (name not in PRIMARY, name)):
            x = np.array([row[3][metric] for row in group]) * (-1 if metric.endswith("_bpb") else 1)
            held_out = leave_one_out(x, y)
            values = " | ".join(f"{v:.3f}" for v in held_out) if held_out else "— | — | —"
            print(f"| {group_name(key)} | {len(group)} | {metric} | {rho(x, y):.3f} | {values} |")

    print("\n### Final-recipe paired SFT intervals at fixed step 75\n")
    print("Item intervals resample the shared items within each subset. Seed intervals are paired t "
          "intervals over seeds 1, 2, and 42. Both condition on the specific frozen bases.\n")
    print("| Cohort | A minus B | Δ pp | Item 95% CI | SFT seed 95% CI |")
    print("| --- | --- | ---: | ---: | ---: |")
    for key, group in sorted(groups.items()):
        if key[0] not in ("final-tlr04", "committed-final") or key[1] != 75:
            continue
        for (a, _, x, _), (b, _, y, _) in itertools.combinations(group, 2):
            print(f"| {group_name(key)} | {a} − {b} " + interval(x, y, strata))

    print("\n### Validation-selected sensitivity\n")
    peaks = {}
    for key, group in sorted(groups.items()):
        if key[0] not in ("final-tlr04", "committed-final"):
            continue
        for base, values, _, _ in group:
            label = (key[0], base)
            result = (values.mean(), key[1])
            if label not in peaks or result > peaks[label]:
                peaks[label] = result
    print("| Protocol | Base | Best observed step | Mean % |")
    print("| --- | --- | ---: | ---: |")
    for (recipe, base), (value, step) in sorted(peaks.items()):
        print(f"| {recipe} | {base} | {step} | {value:.2f} |")
    print("\n**Screening decision.** The historical d14 final-recipe panel has at most three catalog bases, "
          "and the separate committed-wrapper panel has two. Use promising signals to order paired SFT "
          "comparisons. Collect prospective base-control pairs with the same final recipe before adopting "
          "a proxy rejection threshold. Use the official three-seed scores for advancement decisions.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
