"""Analyze and render weight-interpolation curves from official evaluation receipts."""

from __future__ import annotations

import json
from math import isclose, sqrt
from pathlib import Path
import sys

import numpy as np


SUBSETS = (
    ("math/arithmetic", 200, "Arithmetic"),
    ("math/gsm8k_easy", 147, "GSM8K Easy"),
    ("code/python_math", 200, "Python Math"),
    ("code/mbpp_easy", 91, "MBPP Easy"),
)
CAP = 3 * 10**18


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def wtag(w: float) -> str:
    return f"w{round(w * 100):03d}"


def load_evaluation(stem: Path, expected_flops: int, config: dict, index: list) -> tuple[np.ndarray, ...]:
    report = read_json(stem.with_suffix(".json"))
    assert report["suite"] == "data/val", f"{stem}: suite={report['suite']}"
    assert report["config"] == config, f"{stem}: config mismatch"
    budget = report["budget"]
    assert budget["data_flops"] == 0 and budget["rl_flops"] == 0
    assert budget["within_budget"] is True and budget["total_flops"] <= CAP
    assert isclose(budget["total_flops"], expected_flops, rel_tol=0, abs_tol=1024), (
        f"{stem}: flops mismatch {budget['total_flops']} vs {expected_flops}"
    )

    rows = [json.loads(line) for line in stem.with_suffix(".predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == report["summary"]["num_problems"] == sum(n for _, n, _ in SUBSETS)
    scores = {}
    for row in rows:
        key = (f"{row['family']}/{row['subset']}", row["id"])
        assert isinstance(row["correct"], bool)
        assert key not in scores
        scores[key] = float(row["correct"])

    if not index:
        for subset_key, n, _ in SUBSETS:
            group = sorted(k for k in scores if k[0] == subset_key)
            assert len(group) == n
            index.append(group)
    assert set(scores) == {k for g in index for k in g}

    arrays = tuple(np.array([scores[k] for k in g], dtype=float) for g in index)
    means = [float(a.mean()) for a in arrays]
    for (subset_key, _, _), m in zip(SUBSETS, means):
        assert isclose(report["summary"]["subsets"][subset_key]["accuracy"], m, abs_tol=1e-12)
    assert isclose(report["summary"]["final_score"], float(np.mean(means)), abs_tol=1e-12)
    return arrays


def item_bootstrap_ci(deltas: tuple[np.ndarray, ...], seed: int = 433, n_boot: int = 20_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    subset_boots = []
    for arr in deltas:
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        subset_boots.append(arr[idx].mean(axis=1))
    overall_boot = np.mean(subset_boots, axis=0)
    lo, hi = np.percentile(overall_boot, [2.5, 97.5])
    return float(lo), float(hi)


def stratified_se(deltas: tuple[np.ndarray, ...]) -> float:
    var_sum = 0.0
    for arr in deltas:
        var_sum += float(arr.var(ddof=1)) / len(arr)
    return sqrt(var_sum) / len(deltas)


def overall_and_subsets(arrays: tuple[np.ndarray, ...]) -> tuple[float, list[float]]:
    sub = [float(a.mean()) for a in arrays]
    return float(np.mean(sub)), sub


def analyze(root: Path, out_json: Path | None = None) -> dict:
    plan = read_json(root / "plan.json")
    weights = [float(w) for w in plan["weights"]]
    config = plan["eval_config"]
    results_dir = root / "results"
    index: list = []

    soup_results = []
    for soup in plan["soups"]:
        soup_id = soup["soup_id"]
        curves = {}
        raw = {}
        for pt in soup["points"]:
            w = float(pt["w"])
            wt = pt["wtag"]
            stem = results_dir / f"{soup_id}__{wt}"
            arrs = load_evaluation(stem, int(pt["expected_flops"]), config, index)
            ovr, subs = overall_and_subsets(arrs)
            raw[w] = arrs
            curves[w] = {
                "overall": ovr,
                "subsets": {label: val for (_, _, label), val in zip(SUBSETS, subs)},
                "source": pt["source"],
            }

        mid = curves[0.5]["overall"]
        best_score = max(curves[w]["overall"] for w in weights)
        peak_ws = [w for w in weights if isclose(curves[w]["overall"], best_score, abs_tol=1e-12)]
        # Report closest-to-0.5 or lowest w consistently if exact tie, and record all peak_ws
        peak_w = min(peak_ws, key=lambda x: (abs(x - 0.5), x))
        deltas = tuple(raw[peak_w][i] - raw[0.5][i] for i in range(len(SUBSETS)))
        ci_lo, ci_hi = item_bootstrap_ci(deltas) if peak_w != 0.5 else (0.0, 0.0)
        se = stratified_se(deltas) if peak_w != 0.5 else 0.0
        diff_pp = (best_score - mid) * 100.0
        within_noise = (peak_w == 0.5) or (ci_lo <= 0.0 <= ci_hi)

        end_mean = 0.5 * (curves[0.0]["overall"] + curves[1.0]["overall"])
        end_max = max(curves[0.0]["overall"], curves[1.0]["overall"])

        soup_results.append({
            "soup_id": soup_id,
            "recipe": soup["recipe"],
            "recipe_key": soup["recipe_key"],
            "replicate": soup["replicate"],
            "curves": {str(w): curves[w] for w in weights},
            "peak_w": peak_w,
            "peak_ws": peak_ws,
            "peak_overall": best_score,
            "mid_overall": mid,
            "peak_minus_mid_pp": diff_pp,
            "paired_se_pp": se * 100.0,
            "item_ci95_pp": [ci_lo * 100.0, ci_hi * 100.0],
            "mid_within_noise_of_peak": within_noise,
            "mid_minus_end_mean_pp": (mid - end_mean) * 100.0,
            "mid_minus_end_max_pp": (mid - end_max) * 100.0,
        })

    # Per-recipe aggregates
    recipes = []
    seen_keys = []
    for s in soup_results:
        if s["recipe_key"] not in seen_keys:
            seen_keys.append(s["recipe_key"])

    for rkey in seen_keys:
        reps = [s for s in soup_results if s["recipe_key"] == rkey]
        recipe_name = reps[0]["recipe"]
        n_rep = len(reps)
        mean_curve = {}
        for w in weights:
            ws = str(w)
            ovrs = [r["curves"][ws]["overall"] for r in reps]
            mean_curve[ws] = {
                "overall_mean": float(np.mean(ovrs)),
                "overall_sd": float(np.std(ovrs, ddof=1)) if n_rep > 1 else 0.0,
                "subsets": {
                    label: float(np.mean([r["curves"][ws]["subsets"][label] for r in reps]))
                    for _, _, label in SUBSETS
                },
            }
        # Flag any non-0.5 w beating w=0.5 by >= 1.0 pp in >= 2 replicates
        flags = []
        beat_counts = {}
        for w in weights:
            if w == 0.5:
                continue
            ws = str(w)
            beats = [
                (r["soup_id"], (r["curves"][ws]["overall"] - r["curves"]["0.5"]["overall"]) * 100.0)
                for r in reps
                if (r["curves"][ws]["overall"] - r["curves"]["0.5"]["overall"]) * 100.0 >= 1.0 - 1e-9
            ]
            beat_counts[ws] = {"count": len(beats), "of": n_rep, "hits": beats}
            if len(beats) >= 2:
                flags.append({"w": w, "count": len(beats), "of": n_rep, "hits": beats})

        best_mean_w = max(weights, key=lambda w: mean_curve[str(w)]["overall_mean"])
        recipes.append({
            "recipe_key": rkey,
            "recipe": recipe_name,
            "n_replicates": n_rep,
            "mean_curve": mean_curve,
            "peak_mean_w": best_mean_w,
            "peak_mean_overall": mean_curve[str(best_mean_w)]["overall_mean"],
            "mid_mean_overall": mean_curve["0.5"]["overall_mean"],
            "beat_counts_1pp": beat_counts,
            "flagged_non_mid": flags,
            "mean_mid_minus_end_mean_pp": float(np.mean([r["mid_minus_end_mean_pp"] for r in reps])),
            "mean_mid_minus_end_max_pp": float(np.mean([r["mid_minus_end_max_pp"] for r in reps])),
        })

    summary = {"weights": weights, "soups": soup_results, "recipes": recipes}
    if out_json is not None:
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def format_markdown(summary: dict) -> str:
    weights = summary["weights"]
    lines = []

    lines.append("## Per-Recipe Average Curves (%)\n")
    hdr = "| Recipe (n) | Metric | " + " | ".join(f"w={w:g}" for w in weights) + " | Peak mean w | >=1pp beats vs w=0.5 |"
    sep = "|---|---|" + "|".join("---:" for _ in weights) + "|---:|---|"
    lines.extend([hdr, sep])
    for rec in summary["recipes"]:
        n = rec["n_replicates"]
        flags_str = ", ".join(f"w={f['w']:g} ({f['count']}/{f['of']})" for f in rec["flagged_non_mid"]) or "None"
        ov_vals = " | ".join(f"{rec['mean_curve'][str(w)]['overall_mean']*100:.2f} ± {rec['mean_curve'][str(w)]['overall_sd']*100:.2f}" for w in weights)
        lines.append(f"| **{rec['recipe']}** ({n}) | **Overall** | {ov_vals} | w={rec['peak_mean_w']:g} ({rec['peak_mean_overall']*100:.2f}%) | {flags_str} |")
        for _, _, label in SUBSETS:
            sub_vals = " | ".join(f"{rec['mean_curve'][str(w)]['subsets'][label]*100:.2f}" for w in weights)
            lines.append(f"| {rec['recipe']} ({n}) | {label} | {sub_vals} | — | — |")

    lines.append("\n## Per-Soup Curves & Peak vs w=0.5 Noise Check (%)\n")
    hdr2 = "| Soup | " + " | ".join(f"w={w:g}" for w in weights) + " | Peak w | Peak - w=0.5 (pp) | 95% Item CI (pp) | Within noise? |"
    sep2 = "|---|" + "|".join("---:" for _ in weights) + "|---:|---:|---:|---|"
    lines.extend([hdr2, sep2])
    for s in summary["soups"]:
        vals = " | ".join(f"{s['curves'][str(w)]['overall']*100:.2f}" for w in weights)
        ci = f"[{s['item_ci95_pp'][0]:+.2f}, {s['item_ci95_pp'][1]:+.2f}]"
        noise = "Yes (peak is 0.5)" if s["peak_w"] == 0.5 else ("Yes" if s["mid_within_noise_of_peak"] else "No")
        lines.append(
            f"| {s['soup_id']} | {vals} | w={s['peak_w']:g} ({s['peak_overall']*100:.2f}) | {s['peak_minus_mid_pp']:+.2f} (SE {s['paired_se_pp']:.2f}) | {ci} | {noise} |"
        )

    lines.append("\n## Per-Soup Subset Details (%)\n")
    for s in summary["soups"]:
        lines.append(f"### {s['soup_id']}\n")
        h = "| Subset | " + " | ".join(f"w={w:g}" for w in weights) + " |"
        sp = "|---|" + "|".join("---:" for _ in weights) + "|"
        lines.extend([h, sp])
        ov = " | ".join(f"{s['curves'][str(w)]['overall']*100:.2f}" for w in weights)
        lines.append(f"| **Overall** | {ov} |")
        for _, _, label in SUBSETS:
            row = " | ".join(f"{s['curves'][str(w)]['subsets'][label]*100:.2f}" for w in weights)
            lines.append(f"| {label} | {row} |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: report.py <kuma_root> [out_json]")
    root = Path(sys.argv[1])
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "summary.json"
    summary = analyze(root, out_json)
    print(format_markdown(summary))


if __name__ == "__main__":
    main()
