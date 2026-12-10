"""Summarize the available-case predictor and failure audit."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import mean

from analyze import predictions, read

FEATURES = ("mean_relative_l2", "max_relative_l2", "mean_cosine_distance",
            "correct_disagree", "text_disagree", "ingredient_mean")


def feature_summary(rows, feature, cutoff):
    covered = [r for r in rows if r.get(feature)]
    failed = [float(r[feature]) for r in covered if float(r["python_math"]) < cutoff]
    other = [float(r[feature]) for r in covered if float(r["python_math"]) >= cutoff]
    if not failed or not other:
        return f"{len(covered)} | {len(failed)} | — | — | —"
    # Score large distance/disagreement and low ingredient accuracy as risk.
    direction = -1 if feature == "ingredient_mean" else 1
    auc = mean(1.0 if direction * a > direction * b else 0.5 if a == b else 0.0
               for a in failed for b in other)
    return (f"{len(covered)} | {len(failed)} | {min(failed):.5g}–{max(failed):.5g} | "
            f"{min(other):.5g}–{max(other):.5g} | {auc:.3f}")


def report(directory):
    with (directory / "signals.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    print("# Python Math collapse audit\n")
    print(f"{len(rows)} scored checkpoints with declared ingredients; "
          f"{sum(int(row['ingredients']) >= 2 for row in rows)} direct averages.\n")
    print("| Panel | Direct averages | <40% | <55% | All ingredient predictions | Weight samples |")
    print("|---|---:|---:|---:|---:|---:|")
    rows = [r for r in rows if int(r["ingredients"]) >= 2]
    for family in dict.fromkeys(r["study"] for r in rows):
        panel = [r for r in rows if r["study"] == family]
        print(f"| {family} | {len(panel)} | {sum(float(r['python_math']) < 40 for r in panel)} | "
              f"{sum(float(r['python_math']) < 55 for r in panel)} | "
              f"{sum(bool(r.get('ingredient_mean')) for r in panel)} | "
              f"{sum(bool(r.get('mean_relative_l2')) for r in panel)} |")
    print("\n| Panel | Failure cutoff | Signal | Covered | Failures | Failure range | Other range | Risk AUC |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    groups = [
        ("All direct averages", rows),
        ("Scouting W34", [r for r in rows if r["soup"].startswith("scouting-w34")]),
        ("Scouting W42", [r for r in rows if r["soup"].startswith("scouting-w42")]),
        ("W51 s123 split2", [r for r in rows if r["soup"].startswith("w51-s123-split2")]),
    ]
    for label, panel in groups:
        for cutoff in (40, 55):
            for feature in FEATURES:
                summary = feature_summary(panel, feature, cutoff)
                print(f"| {label} | {cutoff} | {feature} | {summary} |")
    if rows and rows[0].get("heldout_python_math"):
        print("\n## Post-average 24-item syntax canary\n")
        print("The predictor counts compile errors on 24 hash-ordered prompts. "
              "The labels use correctness on the other 176 official items.\n")
        for cutoff in (40, 55):
            canary = [{**row, "python_math": row["heldout_python_math"]} for row in rows]
            hits = Counter((int(row["canary_syntax"]) >= 6, float(row["python_math"]) < cutoff)
                           for row in canary)
            print(f"- Held-out score below {cutoff}%: AUC {feature_summary(canary, 'canary_syntax', cutoff).split(' | ')[-1]}, "
                  f"at least six compile errors gives {hits[True,True]} true positives, "
                  f"{hits[True,False]} false positives, {hits[False,True]} false negatives "
                  f"and {hits[False,False]} true negatives.")

    print("\n## Severe collapse cases (<40%)\n")
    print("| Soup | Study | Python Math | Ingredient mean | L2 (%) | Correctness disagreement (%) |")
    print("|---|---|---:|---:|---:|---:|")
    for row in sorted(rows, key=lambda r: float(r["python_math"])):
        if float(row["python_math"]) < 40:
            # These historical candidates all retain their original budget status.
            tag = row["soup"]
            if "SCOUTING" in row["status"]:
                tag += " (SCOUTING ONLY, not submittable)"
            print(f"| {tag} | {row['study']} | {row['python_math']} | {row.get('ingredient_mean') or '—'} | "
                  f"{row.get('mean_relative_l2') or '—'} | {row.get('correct_disagree') or '—'} |")
    print("\n## Item-by-item audit summaries")
    for case, data in read(directory / "autopsy.json").items():
        status = " (SCOUTING ONLY, not submittable)" if "/scouting-" in case else ""
        print(f"\n**{case}{status}**")
        for name, values in data.items():
            print(f"- {name} — " + ", ".join(f"{key} {count}" for key, count in values.items()))

    for tag in ("r05-left75", "r05-right75"):
        path = directory / f"{tag}.predictions.jsonl"
        if path.is_file():
            rows = predictions(path)
            result = read(directory / f"{tag}.json")
            print(f"\n{tag}: overall {result['summary']['final_score']:.2%}, "
                  f"Python Math {mean(row['correct'] for row in rows.values()):.2%}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report(parser.parse_args().output)
