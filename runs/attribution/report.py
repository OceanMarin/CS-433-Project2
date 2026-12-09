"""Fit fixed-endpoint contrasts from catalog and named study cells."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from verify import CAP, SCOUT, SEEDS, read

OFFICIAL = dict(num_samples=1, temperature=0.0, top_k=50, max_new_tokens=512,
                math_aggregation="first", code_selection="first")
COUNTS = {"math/arithmetic": 200, "math/gsm8k_easy": 147,
          "code/python_math": 200, "code/mbpp_easy": 91}
BASELINE = "W2 / final SFT 75"
CONTROLS = tuple(f"W{number} / fresh control" for number in (21, 24, 29, 31))


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def suite_groups(repo):
    groups = {subset: [] for subset in COUNTS}
    for family in ("math", "code"):
        for row in records(repo / f"data/val/{family}_val.jsonl"):
            groups[f"{row['family']}/{row['subset']}"].append(str(row["id"]))
    for subset, ids in groups.items():
        if len(ids) != len(set(ids)) or len(ids) != COUNTS[subset]:
            raise ValueError(f"Wrong official ID count for {subset}")
        ids.sort()
    return groups


def load(summary, predictions, groups, catalog_flops=None, model=None):
    receipt = read(summary)
    if receipt["config"] != OFFICIAL or receipt["suite"] != "data/val":
        raise ValueError(f"Evaluator mismatch: {summary}")
    if model is not None and receipt["model"] != model:
        raise ValueError(f"Model mismatch: {summary}")
    budget = receipt["budget"]
    flops = budget["total_flops"]
    stage_sum = sum(budget[stage] for stage in ("pretrain_flops", "sft_flops", "rl_flops"))
    if not math.isfinite(flops) or flops <= 0 or not math.isclose(flops, stage_sum, rel_tol=1e-12):
        raise ValueError(f"Invalid ledger: {summary}")
    if catalog_flops is not None and not math.isclose(flops, catalog_flops, rel_tol=1e-12):
        raise ValueError(f"Catalog ledger mismatch: {summary}")
    items = {}
    for row in records(predictions):
        key = (f"{row['family']}/{row['subset']}", str(row["id"]))
        if key in items or type(row["correct"]) is not bool:
            raise ValueError(f"Invalid item {key} in {predictions}")
        items[key] = row["correct"]
    expected = {(subset, key) for subset, ids in groups.items() for key in ids}
    if items.keys() != expected:
        raise ValueError(f"Official item IDs differ: {predictions}")
    parts = tuple(np.array([items[subset, key] for key in ids], dtype=np.float64)
                  for subset, ids in groups.items())
    for subset, part in zip(groups, parts):
        stats = receipt["summary"]["subsets"][subset]
        if stats["n"] != len(part) or not math.isclose(stats["accuracy"], part.mean(), abs_tol=1e-12):
            raise ValueError(f"Subset summary mismatch: {summary}, {subset}")
    if not math.isclose(receipt["summary"]["final_score"], np.mean([p.mean() for p in parts]), abs_tol=1e-12):
        raise ValueError(f"Macro score mismatch: {summary}")
    return parts, flops


def load_cell(spec, catalog, repo, snapshot, groups):
    cell = {}
    if "catalog" in spec:
        base, recipe = spec["catalog"]
        for row in catalog:
            match = re.fullmatch(recipe, row["sft_recipe"])
            if row["base_id"] != base or not match or not row["predictions_path"]:
                continue
            seed = int(match["seed"])
            if seed not in SEEDS:
                continue
            if seed in cell:
                raise ValueError(f"Ambiguous catalog endpoint for {base}, {recipe}, seed {seed}")
            cell[seed] = load(repo / row["summary_path"], repo / row["predictions_path"], groups,
                              catalog_flops=float(row["training_flops"]))
    else:
        for seed in SEEDS:
            stem = snapshot / spec["stem"].format(seed=seed)
            summary, predictions = stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl")
            if summary.is_file() and predictions.is_file():
                model = spec.get("model", "").format(seed=seed)
                cell[seed] = load(summary, predictions, groups, model=model or None)
    return cell


def complete(cell):
    return all(seed in cell for seed in SEEDS)


def eligible(cell):
    return complete(cell) and all(flops <= CAP for _, flops in cell.values())


def score(cell):
    return 100 * np.mean([part.mean() for parts, _ in cell.values() for part in parts])


def intervals(terms, subset=None):
    if not all(complete(cell) for _, cell in terms):
        return None
    indices = range(len(COUNTS)) if subset is None else (list(COUNTS).index(subset),)
    # The linear contrast precedes resampling so all terms use the same seed and item draws.
    vectors = [sum(weight * np.stack([cell[seed][0][j] for seed in SEEDS])
                   for weight, cell in terms) for j in indices]
    seed_scores = 100 * np.mean([vector.mean(axis=1) for vector in vectors], axis=0)
    center = seed_scores.mean()
    half_width = 4.302652729696142 * seed_scores.std(ddof=1) / math.sqrt(len(SEEDS))
    rng = np.random.default_rng(433)
    draws = np.zeros(20_000)
    for vector in vectors:
        averaged = vector.mean(axis=0)
        n = len(averaged)
        draws += averaged[rng.integers(n, size=(len(draws), n))].mean(axis=1)
    return center, np.quantile(draws * (100 / len(vectors)), (0.025, 0.975)), (
        center - half_width, center + half_width)


def ci(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def header():
    print("| Contrast | Effect (pp) | Paired item 95% (pp) | Paired SFT seed 95% (pp) | W22 sensitivity (pp) |")
    print("|---|---:|---|---|---|")


def contrast(label, terms, base=False, subset=None):
    if any(flops > CAP for _, cell in terms for _, flops in cell.values()):
        print(f"| {label} | **{SCOUT}** | — | — | — |")
        return
    result = intervals(terms, subset)
    if result is None:
        print(f"| {label} | Pending | — | — | — |")
        return
    center, item, seed = result
    scenarios = "—"
    if base:
        scenarios = " / ".join(ci((center - margin, center + margin))
                                for margin in (1.96 * math.sqrt(2) * 2.39, 1.96 * math.sqrt(2) * 6.60))
    print(f"| {label} | {center:+.2f} | {ci(item)} | {ci(seed)} | {scenarios} |")


def render(cells, plan, snapshot):
    baseline = cells[BASELINE]
    print("# W32 attribution\n")
    print("Fixed endpoints use the equal-weight four-subset score and SFT seeds 1, 2 and 42.\n")
    print("## Ranked eligible fixed recipes\n")
    print("| Rank | Lineage | Mean | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Max FLOPs |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    ranked = sorted((name for name in plan["rank"] if eligible(cells[name])),
                    key=lambda name: score(cells[name]), reverse=True)
    for rank, name in enumerate(ranked, 1):
        cell = cells[name]
        subsets = [100 * np.mean([parts[j].mean() for parts, _ in cell.values()])
                   for j in range(len(COUNTS))]
        parts = " | ".join(f"{value:.2f}%" for value in subsets)
        print(f"| {rank} | {name} | {score(cell):.2f}% | {parts} | {max(v[1] for v in cell.values()):.12e} |")
    print()
    for name in plan["rank"]:
        if any(flops > CAP for _, flops in cells[name].values()):
            print(f"- {name} — **{SCOUT}**.")
        elif not complete(cells[name]):
            print(f"- {name} — pending {', '.join(str(seed) for seed in SEEDS if seed not in cells[name])}.")
    for path in sorted(snapshot.glob("*/*.rl.json")):
        ledger = read(path)
        terminal = ledger["checkpoints"][str(ledger["terminal_step"])]
        if terminal["flops"] > CAP:
            print(f"- {path.name.removesuffix('.rl.json')} terminal · **{SCOUT}**, "
                  f"{terminal['flops']:.12e} FLOPs.")

    print("\n## Waterfall from historical W2 at tail 75\n")
    if ranked and complete(baseline):
        target = ranked[0]
        print(f"**{score(baseline):.2f}% → {score(cells[target]):.2f}%** for {target}.\n")
        header()
        if target.startswith("W2 / "):
            contrast("Pretraining, same frozen W2 base", [(0, baseline)])
            for label, weights in plan["waterfall"].get(target, {}).items():
                contrast(label, [(weight, cells[name]) for name, weight in weights.items()])
            if target not in plan["waterfall"]:
                contrast("Post-training recipe", [(1, cells[target]), (-1, baseline)])
            contrast("Base × recipe interaction, same frozen base", [(0, baseline)])
        else:
            design = next(((entry, control, candidate) for entry in plan["factorials"]
                           for control, candidate in entry["recipes"].values()
                           if target in (control, candidate)), None)
            if design:
                entry, control, candidate = design
                c0, a0 = (cells[name] for name in entry["reference"])
                c1, a1 = cells[control], cells[candidate]
                if entry["reference"][0] != BASELINE:
                    contrast("Historical W2 → contemporaneous control", [(1, c0), (-1, baseline)], base=True)
                contrast("Post-training on control base", [(1, c1), (-1, c0)])
                if target == candidate:
                    contrast("Pretraining at reference recipe", [(1, a0), (-1, c0)], base=True)
                    contrast("Base × recipe interaction", [(1, a1), (-1, c1), (-1, a0), (1, c0)])
            else:
                control = next((right for _, left, right in plan["comparisons"]
                                if left == target and right == BASELINE), None)
                if control and target.endswith("final SFT 75"):
                    contrast("Base-lineage contrast at fixed SFT", [(1, cells[target]), (-1, baseline)], base=True)
                else:
                    print("| Contribution split | Pending matched cells | — | — | — |")
        contrast("Total", [(1, cells[target]), (-1, baseline)])

    print("\n## Fixed-base recipe comparisons\n")
    header()
    for label, left, right in plan["comparisons"]:
        contrast(label, [(1, cells[left]), (-1, cells[right])])

    for design in plan["factorials"]:
        print(f"\n## Factorial · {design['label']}\n")
        c0, a0 = (cells[name] for name in design["reference"])
        print("| Endpoint | Control mean | Candidate mean |")
        print("|---|---:|---:|")
        panels = {"Final SFT tail 75": design["reference"], **design["recipes"]}
        for label, names in panels.items():
            means = []
            for name in names:
                cell = cells[name]
                if any(flops > CAP for _, flops in cell.values()):
                    means.append(f"**{SCOUT}**")
                elif eligible(cell):
                    means.append(f"{score(cell):.2f}%")
                else:
                    means.append(f"Pending ({len(cell)}/{len(SEEDS)} seeds)")
            print(f"| {label} | {' | '.join(means)} |")
        print()
        header()
        if design["reference"][0] != BASELINE:
            contrast("Historical W2 → fresh control", [(1, c0), (-1, baseline)], base=True)
        contrast("Base effect at reference recipe", [(1, a0), (-1, c0)], base=True)
        for recipe, (control, candidate) in design["recipes"].items():
            c1, a1 = cells[control], cells[candidate]
            contrast(f"{recipe} · recipe effect on control", [(1, c1), (-1, c0)])
            contrast(f"{recipe} · recipe effect on candidate", [(1, a1), (-1, a0)])
            contrast(f"{recipe} · base effect at this recipe", [(1, a1), (-1, c1)], base=True)
            contrast(f"{recipe} · interaction", [(1, a1), (-1, c1), (-1, a0), (1, c0)])
            contrast(f"{recipe} · total change", [(1, a1), (-1, c0)], base=True)

    print("\n## W17 fresh-control sensitivity\n")
    print("Cross-study contrasts use the common seed trio. The pooled control weights each distinct rebuild equally.\n")
    header()
    available = [name for name in CONTROLS if eligible(cells[name])]
    for arm in ("W17 A", "W17 B"):
        cell = cells[f"{arm} / final SFT 75"]
        contrast(f"{arm} vs historical W2 · Arithmetic", [(1, cell), (-1, baseline)],
                 subset="math/arithmetic")
        for name in available:
            contrast(f"{arm} vs {name}", [(1, cell), (-1, cells[name])], base=True)
        if len(available) > 1:
            terms = [(1, cell)] + [(-1 / len(available), cells[name]) for name in available]
            contrast(f"{arm} vs pooled fresh control", terms)
    print()
    for name in CONTROLS:
        cell = cells[name]
        print(f"- {name} · {f'{score(cell):.2f}%' if eligible(cell) else 'pending eligible seed trio'}")
    if len(available) > 1:
        means = [score(cells[name]) for name in available]
        print(f"\nFresh controls span {min(means):.2f}–{max(means):.2f}% "
              f"with descriptive SD {np.std(means, ddof=1):.2f} pp.")
        for name in available:
            remaining = [cells[control] for control in available if control != name]
            print(f"- Pooled mean excluding {name}: {np.mean([score(cell) for cell in remaining]):.2f}%.")
    if not available:
        print("\nNo fresh-control estimate is available. See the [cell plan](RESULTS.md) for the control gates.")

    print("\n## Validation-selected endpoints\n")
    for label, names in plan["peaks"].items():
        if all(eligible(cells[name]) for name in names):
            best = max(names, key=lambda name: score(cells[name]))
            individual = max((100 * np.mean([p.mean() for p in parts]), seed, name)
                             for name in names for seed, (parts, _) in cells[name].items())
            print(f"- {label} · peak fixed-checkpoint mean {score(cells[best]):.2f}% ({best}). "
                  f"Peak individual {individual[0]:.2f}% (seed {individual[1]}, {individual[2]}).")

    print("\n## Uncertainty\n")
    print("Item intervals use 20,000 paired draws within subsets. Paired t intervals use three seed differences "
          "on the fixed suite and two degrees of freedom. Both condition on the trained bases. The base-sensitivity "
          "columns use ±1.96 × √2 × 2.39 pp (pretraining-seed pilot) and ±1.96 × √2 × 6.60 pp "
          "(cold rebuild plus execution), assuming independent base deviations. These are illustrative bands "
          "with one pilot contrast per SD and exclude conditional item and SFT uncertainty. A single pretraining "
          "pair leaves the population uncertainty of base and interaction effects unidentified. "
          "[W22 variance audit](../variance-audit/RESULTS.md)")


def gate(root, recipe, groups):
    means = {}
    for arm in ("control", "sl256", "stacked"):
        cell = {}
        for seed in SEEDS:
            tag = f"{arm}-s{seed}"
            if not (root / "results" / f"{tag}.done").is_file():
                raise SystemExit(f"Pending W28b gate: {tag}")
            stem = root / "results" / f"{tag}-75"
            cell[seed] = load(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                              groups, model=f"sft:{tag}:75")
        if not eligible(cell):
            raise SystemExit(f"W28b arm {arm} has an ineligible ledger")
        means[arm] = score(cell)
    best = max(("sl256", "stacked"), key=means.get)
    print("W28b tail 75 means:", ", ".join(f"{arm}={value:.2f}%" for arm, value in means.items()))
    if recipe != best or means[best] <= means["control"]:
        raise SystemExit(f"W28b gate did not select {recipe}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("markdown", "pair", "gate"))
    parser.add_argument("targets", nargs="*")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--snapshot", type=Path, default=Path(__file__).parent / "snapshot")
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("cells.json"))
    args = parser.parse_args()
    groups = suite_groups(args.repo)
    if args.command == "gate":
        gate(Path(args.targets[0]), args.targets[1], groups)
        return
    plan = read(args.plan)
    with (args.repo / "results/pretraining/runs.csv").open(encoding="utf-8", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    if args.command == "pair":
        left, right = (load_cell(plan["cells"][name], catalog, args.repo, args.snapshot, groups)
                       for name in args.targets)
        header()
        for subset in (None, *COUNTS):
            contrast(subset or "Official", [(1, left), (-1, right)], subset=subset)
        return
    cells = {name: load_cell(spec, catalog, args.repo, args.snapshot, groups)
             for name, spec in plan["cells"].items()}
    render(cells, plan, args.snapshot)


if __name__ == "__main__":
    main()
