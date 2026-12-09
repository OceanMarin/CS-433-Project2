"""Inventory archived validation runs and report matched variance and checkpoint contrasts."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import re

import numpy as np

SEEDS = (1, 2, 42)
TAILS = (50, 75, 100)
SUBSETS = ("arithmetic", "gsm8k_easy", "python_math", "mbpp_easy")
METRICS = ("Official", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")
W2 = "cs433-sft-final-d14-9796ab9"
CHECK = "cs433-pretrain-d14-check-e7eaaba"
COLD = "cs433-d14-cold-audit-ctx_8effedc19836"
REPEATS = "cs433-d14-sft-repeats-ctx_1d01d0e2772c"
W20 = "cs433-sft-tail-w20-24da165"
EXCLUDE = {".git", ".venv", "cache", "repo", "raw", "data", "task_data",
           "base_checkpoints", "chatsft_checkpoints", "chatsft", "chatrl_checkpoints",
           "tokenizer", "__pycache__", "torchinductor", "triton"}
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
CALL = re.compile(r"<\|python_start\|>((?:(?!<\|).)*)<\|python_end\|>", re.S)
RESULT = re.compile(CALL.pattern + r"<\|output_start\|>((?:(?!<\|).)*)<\|output_end\|>", re.S)
FORMAT = (("####", r"####\s*([^\n]*)"), ("answer is", r"answer is[:\s]*([^\n]*)"),
          ("boxed", r"\\boxed\{([^}]*)\}"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def suite_index(suite):
    ids = {subset: [] for subset in SUBSETS}
    for path in suite.glob("*_val.jsonl"):
        for item in read_jsonl(path):
            ids[item["subset"]].append(item["id"])
    if [len(ids[subset]) for subset in SUBSETS] != [200, 147, 200, 91]:
        raise ValueError("Unexpected suite size")
    return {subset: tuple(sorted(values)) for subset, values in ids.items()}


def load(path, ids):
    records = read_jsonl(path)
    mapped = {row["id"]: row for row in records}
    expected = {item for values in ids.values() for item in values}
    if len(mapped) != len(records) or set(mapped) != expected:
        raise ValueError(f"{len(mapped)} unique items, {len(records)} rows")
    for subset, item_ids in ids.items():
        if any(mapped[item]["subset"] != subset or type(mapped[item]["correct"]) is not bool
               for item in item_ids):
            raise ValueError(f"Unexpected subset or correctness field for {subset}")
    return mapped, [np.array([mapped[item]["correct"] for item in ids[subset]], dtype=float) for subset in SUBSETS]


def scores(arrays):
    means = [100 * values.mean(axis=-1) for values in arrays]
    return np.stack([np.mean(means, axis=0), *means], axis=-1)


def catalog(scratch, ids, path, local_repo, study_root, additional=None):
    candidates = set()
    roots = [*scratch.glob("cs433-*"), scratch / "results"]
    for root in roots:
        if root == study_root or not root.is_dir():
            continue
        for directory, dirs, names in os.walk(root):
            dirs[:] = [name for name in dirs if name not in EXCLUDE]
            for name in names:
                if name.endswith("predictions.jsonl"):
                    candidates.add(Path(directory) / name)
    if local_repo:
        with (local_repo / "results/pretraining/runs.csv").open(encoding="utf-8", newline="") as catalog_file:
            candidates.update(local_repo / row["predictions_path"] for row in csv.DictReader(catalog_file)
                              if row["predictions_path"])
    seen = set()
    groups = Counter()
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("path", "status", "file_sha256", "correctness_sha256", *METRICS))
        for candidate in sorted(candidates):
            try:
                _, arrays = load(candidate, ids)
            except (ValueError, KeyError, OSError, TypeError) as error:
                writer.writerow((candidate, str(error)))
                groups["incomplete or invalid"] += 1
                continue
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            correctness = hashlib.sha256(np.concatenate(arrays).astype("uint8").tobytes()).hexdigest()
            status = "duplicate bytes" if digest in seen else "full suite"
            writer.writerow((candidate, status, digest, correctness, *scores(arrays)))
            groups[status] += 1
            seen.add(digest)
        if additional:
            with additional.open(encoding="utf-8", newline="") as inputs:
                for candidate, status, *values in list(csv.reader(inputs, delimiter="\t"))[1:]:
                    if status in ("full suite", "duplicate bytes"):
                        digest = values[0]
                        status = "duplicate bytes" if digest in seen else "full suite"
                        seen.add(digest)
                        groups[status] += 1
                    else:
                        groups["incomplete or invalid"] += 1
                    writer.writerow((candidate, status, *values))
    return groups


def archive_sensitivity(inventory):
    """Summarize complete filename-matched panels beyond the controlled d14 comparisons."""
    tail_panels = {}
    seed_panels = {}
    pattern = re.compile(r"(.+)-s(1|2|42)-(50|75|100)\.predictions\.jsonl$")
    with inventory.open(encoding="utf-8", newline="") as stream:
        records = csv.DictReader(stream, delimiter="\t")
        for row in records:
            match = pattern.fullmatch(row["path"])
            if row["status"] not in ("full suite", "duplicate bytes") or not match:
                continue
            name, seed, tail = match.groups()
            value = (row["file_sha256"], [float(row[metric]) for metric in METRICS])
            tail_panels.setdefault((name, seed), {})[int(tail)] = value
            seed_panels.setdefault((name, tail), {})[int(seed)] = value

    rows = []
    for label, panels, grid in (
        ("Within one archived tail", tail_panels, TAILS),
        ("Within one archived arm at a fixed tail", seed_panels, SEEDS),
    ):
        distinct = {}
        for panel in panels.values():
            if set(panel) != set(grid):
                continue
            digest = tuple(panel[index][0] for index in grid)
            distinct[digest] = np.array([panel[index][1] for index in grid]).std(axis=0, ddof=1)
        if distinct:
            stats = np.array(list(distinct.values()))
            rows.append((label, len(stats), *numbers(np.sqrt(np.square(stats).mean(axis=0)))))
    if rows:
        table(("Filename-matched panels, RMS of sample SD (pp)", "Complete distinct panels", *METRICS), rows)
        print("These archive-wide panels use the same parent directory and filename arm. Distinct recipes "
              "and independent executions can contribute separate panels, so the pooled SD is descriptive. "
              "The provenance-controlled d14 estimates below use explicitly matched training lineages.\n")


def archived(scratch, cohort, seed, tail):
    stem = f"t-s{seed}-{tail}.predictions.jsonl"
    if cohort == "w2":
        return scratch / W2 / "results" / stem
    if cohort == "w20-control":
        return scratch / W20 / "results" / stem.replace("t-s", "c-s", 1)
    if cohort in ("s123", "fm40"):
        arm = "mixed-s123" if cohort == "s123" else cohort
        return scratch / CHECK / arm / "results" / stem
    if cohort == "cold":
        return scratch / COLD / f"cold-s{seed}" / "results" / stem
    if cohort == "committed":
        root = scratch / COLD / "w2-s1" if seed == 1 else scratch / REPEATS / f"B-s{seed}"
    else:
        root = scratch / REPEATS / cohort / "final"
    return root / "results" / stem


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(str(value) for value in row) + " |")
    print()


def numbers(values):
    return [f"{value:.2f}" for value in values]


def interval(deltas):
    rng = np.random.default_rng(2201)
    boot = [np.mean(values, axis=0)[rng.integers(len(values[0]), size=(20000, len(values[0])))]
            for values in deltas]
    item_ci = np.quantile(scores(boot)[:, 0], (0.025, 0.975))
    seed = scores(deltas)[:, 0]
    seed_ci = (seed.mean() + np.array([-1, 1]) * 4.302653 * seed.std(ddof=1) / math.sqrt(3)
               if len(seed) == 3 else None)
    return (f"[{item_ci[0]:+.2f}, {item_ci[1]:+.2f}]",
            f"[{seed_ci[0]:+.2f}, {seed_ci[1]:+.2f}]" if seed_ci is not None else "—")


def paired(a, b):
    deltas = [np.stack([left[i] - right[i] for left, right in zip(a, b, strict=True)])
              for i in range(4)]
    return [*numbers(scores(deltas).mean(axis=0)), *interval(deltas)]


def variance_report(paths, entries):
    def profile(cohort):
        return np.array([[scores(entries[cohort, seed, step][1]) for step in TAILS] for seed in SEEDS])

    cohorts = ["w2", "s123", "cold", "fm40", "committed", "w20-control"]
    profiles = {key: profile(key) for key in cohorts}
    print("## Matched validation variance\n")
    contrasts = (("s123", "w2"), ("cold", "w2"), ("cold", "committed"), ("cold", "s123"),
                 ("committed", "w2"), ("fm40", "w2"), ("w20-control", "w2"))
    table(("Contrast", "Tail", *METRICS, "Official item 95% CI", "Official SFT-seed 95% CI"), [
        (f"{a} − {b}", step, *paired([entries[a, seed, step][1] for seed in SEEDS],
                                     [entries[b, seed, step][1] for seed in SEEDS]))
        for a, b in contrasts for step in TAILS
    ])
    rows = []
    for a, b in contrasts[:2]:
        for ti, step in enumerate(TAILS):
            spread = np.stack((profiles[a][:, ti].mean(axis=0), profiles[b][:, ti].mean(axis=0)))
            rows.append((f"Between two base means ({a}, {b})", step, *numbers(spread.std(axis=0, ddof=1))))
    for cohort in cohorts:
        for ti, step in enumerate(TAILS):
            rows.append((f"SFT-seed SD within {cohort}", step,
                         *numbers(profiles[cohort][:, ti].std(axis=0, ddof=1))))
    for ti, step in enumerate(TAILS):
        repeats = np.stack([scores(entries[arm, 1, step][1]) for arm in ("A-s1-a", "A-s1-b")])
        rows.append(("Same-wrapper contemporaneous seed-1 repeat SD", step,
                     *numbers(repeats.std(axis=0, ddof=1))))
        expanded = np.concatenate([repeats, [scores(entries["w2", 1, step][1])]])
        rows.append(("Historical wrapper seed 1, including archive", step,
                     *numbers(expanded.std(axis=0, ddof=1))))
        difference = profiles["w20-control"][:, ti] - profiles["w2"][:, ti]
        rows.append(("Fixed-parent tail rerun RMS paired difference / sqrt(2)", step,
                     *numbers(np.sqrt(np.square(difference).mean(axis=0) / 2))))
    for cohort in cohorts:
        profile_values = profiles[cohort]
        rows.extend((
            (f"{cohort} within-trajectory tail SD (RMS)", "50–100",
             *numbers(np.sqrt(profile_values.var(axis=1, ddof=1).mean(axis=0)))),
            (f"{cohort} SD of tail means across seeds", "50–100",
             *numbers(profile_values.mean(axis=0).std(axis=0, ddof=1))),
            (f"{cohort} SFT-seed SD of the three-step score mean", "50–100",
             *numbers(profile_values.mean(axis=1).std(axis=0, ddof=1))),
        ))
    table(("Sample SD in pp", "Tail", *METRICS), rows)
    print("Variance in pp² is the square of the displayed SD. The two-base estimates have one degree of "
          "freedom. Cold includes the rebuild and SFT execution path. Within-base seed SD includes one "
          "execution per seed. The contemporary wrapper repeats identify same-seed run-to-run noise "
          "at seed 1 only. Tail SD treats the three fixed reporting steps as a sensitivity grid. "
          "Fixed-parent rerun magnitudes are distinct from full parent-plus-tail repeats. "
          "These statistics describe overlapping sources of variation and have no additive interpretation.\n")
    table(("Cohort", "Tail 100 − 75", *METRICS), [
        (cohort, "Mean paired step change", *numbers((profile_values[:, 2] - profile_values[:, 1]).mean(axis=0)))
        for cohort, profile_values in profiles.items()
    ])

    print("## Checkpoint selection from existing predictions\n")
    rows = []
    for cohort in ("w2", "s123", "cold"):
        profile_values = profiles[cohort]
        means = profile_values[:, :, 0].mean(axis=0)
        others = [profiles[x][:, :, 0] for x in ("w2", "s123", "cold") if x != cohort]
        loo = np.argmax(np.concatenate(others).mean(axis=0))
        rows.append((cohort, *numbers(means), TAILS[np.argmax(means)], f"{means.max():.2f}",
                     TAILS[loo], f"{means[loo]:.2f}", f"{profile_values[:, :, 0].max(axis=1).mean():.2f}"))
    table(("Cohort", "50", "75", "100", "Own peak step", "Own peak", "Other-base choice",
           "Held-out base score", "Mean per-seed peak"), rows)
    print("Other-base selection reuses the public item set, so it measures transfer across base lineages. "
          "The two peak columns use each reported cohort's own validation scores.\n")

    print("## Arithmetic calculator evidence from archived sidecars\n")
    rows = []
    for key in paths:
        sidecar = paths[key].with_name(paths[key].name.replace(".predictions.jsonl", ".calls.json"))
        if not sidecar.exists():
            continue
        calls = json.loads(sidecar.read_text())
        records = entries[key][0]
        items = [item for item in records if records[item]["subset"] == "arithmetic"]
        using = [item for item in items if calls[item]["calls"]]
        without = set(items) - set(using)
        rows.append((*key, f"{len(using)}/200", sum(calls[i]["calls"] for i in items),
                     sum(calls[i]["returned"] for i in items),
                     f"{sum(records[i]['correct'] for i in using)}/{len(using)}",
                     f"{sum(records[i]['correct'] for i in without)}/{len(without)}",
                     sum(records[i].get("tokens") == 512 for i in items),
                     sum(records[i].get("extracted") is None for i in items)))
    table(("Cohort", "SFT seed", "Tail", "Items with a call", "Calls", "Returns", "Correct with call",
           "Correct without call", "512 tokens", "No extracted number"), rows)


def format_route(raw):
    for label, pattern in FORMAT:
        for candidate in reversed(re.findall(pattern, raw, flags=re.I)):
            if NUMBER.search(candidate.replace(",", "").replace("$", "")):
                return label
    return "last number" if NUMBER.search(raw) else "none"


def arithmetic_trace(predictions, traces, references):
    summary = Counter()
    for item, raw in traces.items():
        record = predictions[item]
        route = format_route(raw)
        summary[f"route {route}"] += 1
        summary[f"correct {route}"] += record["correct"]
        returned = RESULT.findall(raw)
        summary["calls"] += len(CALL.findall(raw))
        summary["returned"] += len(returned)
        reference = float(references[item])
        returned_values = [float(match.group().replace(",", "")) for _, value in returned
                           if (match := NUMBER.search(value))]
        summary["called"] += bool(CALL.search(raw))
        summary["right numeric return but wrong answer"] += (not record["correct"] and
            any(abs(value - reference) <= 1e-6 * max(1.0, abs(reference)) for value in returned_values))
        summary["last numeric return right but answer wrong"] += (not record["correct"] and
            bool(returned_values) and
            abs(returned_values[-1] - reference) <= 1e-6 * max(1.0, abs(reference)))
    return summary


def gpu_report(root, entries, ids, suite):
    print("## GPU results\n")
    references = {item["id"]: item["answer"] for item in read_jsonl(suite / "math_val.jsonl")
                  if item["subset"] == "arithmetic"}
    rows, means, summary, flags = [], [], [], []
    for cohort in ("w2", "s123", "cold"):
        runs = {}
        for variant in ("avg", "rerun75"):
            for seed in SEEDS:
                stem = root / "results" / f"{cohort}-{variant}-s{seed}"
                paths = [stem.with_suffix(suffix) for suffix in (".predictions.jsonl", ".trace.json")]
                if not all(path.is_file() for path in paths):
                    continue
                records, values = load(paths[0], ids)
                archived_records, archived_values = entries[cohort, seed, 75]
                stats = arithmetic_trace(records, json.loads(paths[1].read_text()), references)
                flags.append((cohort, variant, seed, *(stats[key] for key in (
                    "called", "calls", "returned", "right numeric return but wrong answer",
                    "last numeric return right but answer wrong")),
                    *[f"{stats[f'correct {route}']}/{stats[f'route {route}']}"
                      for route in ("####", "answer is", "boxed", "last number", "none")]))
                changed = sum((records[item].get("output"), records[item].get("tokens")) !=
                              (archived_records[item].get("output"), archived_records[item].get("tokens"))
                              for item in records)
                rows.append((cohort, variant, seed, *numbers(scores(values)), changed))
                runs[variant, seed] = values
            if all((variant, seed) in runs for seed in SEEDS):
                means.append((cohort, variant, *numbers(np.mean(
                    [scores(runs[variant, seed]) for seed in SEEDS], axis=0))))
        if all((variant, seed) in runs for variant in ("avg", "rerun75") for seed in SEEDS):
            lhs = [runs["avg", seed] for seed in SEEDS]
            rhs = [runs["rerun75", seed] for seed in SEEDS]
            summary.append((cohort, *paired(lhs, rhs),
                            *numbers(np.array([scores(a) for a in lhs]).std(axis=0, ddof=1)),
                            *numbers(np.array([scores(a) for a in rhs]).std(axis=0, ddof=1))))
    if rows:
        table(("Cohort", "Variant", "Seed", *METRICS, "Output/token changes vs archive"), rows)
        if means:
            table(("Cohort", "Variant", *METRICS), means)
        table(("Cohort", "Variant", "Seed", "Call coverage", "Calls", "Returns", "Any reference return + wrong answer",
               "Last reference return + wrong answer", "####", "answer is", "boxed", "fallback", "none"), flags)
        print("Format columns are correct/total by extraction route. Reference-matching intermediate "
              "returns can be coincidental. Raw traces accompany the official predictions.\n")
    if summary:
        table(("Average minus rerun75", *METRICS, "Item CI", "Seed CI",
               *(f"Average SD {name}" for name in METRICS), *(f"Step 75 SD {name}" for name in METRICS)), summary)
    if not rows:
        print("Weight-average and same-checkpoint replay evaluations pending.\n")
    for mode in ("default", "deterministic", "torchrun-default", "torchrun-deterministic"):
        for letter in "ab":
            tag = f"probe-{mode}-{letter}"
            flag = [path.suffix for path in (root / "results").glob(tag + ".*")]
            print(f"- {tag} {', '.join(flag) if flag else 'pending'}")
        for step in (4, 8):
            checkpoints = [root / "nanochat/chatsft_checkpoints" / f"probe-{mode}-{label}" /
                           f"model_{step:06d}.pt" for label in "ab"]
            if all(path.is_file() for path in checkpoints) and all(
                (root / "results" / f"probe-{mode}-{label}.done").exists() for label in "ab"
            ):
                import torch

                a, b = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in checkpoints]
                equal = sum(torch.equal(a[key], b[key]) for key in a)
                print(f"  - Step {step} exact tensor agreement {equal}/{len(a)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--suite", type=Path, default=Path("data/val"))
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--local-repo", type=Path)
    parser.add_argument("--additional-inventory", type=Path)
    parser.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    scratch = args.root.parent
    ids = suite_index(args.suite)
    if args.inventory:
        roots = Path("/nonexistent") if args.catalog_only else scratch
        groups = catalog(roots, ids, args.inventory, args.local_repo, args.root, args.additional_inventory)
        print("## Archive inventory\n")
        for status, count in sorted(groups.items()):
            print(f"- {status}: {count}")
        print()
        archive_sensitivity(args.inventory)
    if args.catalog_only:
        return
    paths = {}
    for cohort in ("w2", "s123", "cold", "fm40", "committed", "w20-control", "A-s1-a", "A-s1-b", "A-s2"):
        seeds = (1,) if cohort in ("A-s1-a", "A-s1-b") else (2,) if cohort == "A-s2" else SEEDS
        paths.update({(cohort, seed, step): archived(scratch, cohort, seed, step)
                      for seed in seeds for step in TAILS})
    entries = {key: load(path, ids) for key, path in paths.items()}
    variance_report(paths, entries)
    if args.gpu:
        gpu_report(args.root, entries, ids, args.suite)


if __name__ == "__main__":
    main()
