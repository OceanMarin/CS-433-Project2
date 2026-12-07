"""Report official scores and paired, subset-stratified validation uncertainty."""

import json
import math
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def predictions(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    keyed = {(row["family"], row["subset"], row["id"]): int(row["correct"]) for row in rows}
    assert len(rows) == len(keyed) == 638
    return keyed


def paired_interval(treatment, reference, rng, draws):
    assert treatment.keys() == reference.keys()
    groups = {}
    for family, subset, item in sorted(treatment):
        key = (family, subset, item)
        groups.setdefault((family, subset), []).append(treatment[key] - reference[key])
    assert sorted(map(len, groups.values())) == [91, 147, 200, 200]
    samples = np.zeros(draws)
    delta = 0.0
    for values in groups.values():
        differences = np.asarray(values)
        n = len(differences)
        # Multinomial counts are equivalent to resampling paired item differences with replacement.
        counts = rng.multinomial(n, [(differences == d).mean() for d in (-1, 0, 1)], size=draws)
        samples += (counts[:, 2] - counts[:, 0]) / (4 * n)
        delta += differences.mean() / 4
    return {"delta": delta, "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def main(root):
    control = "control"
    arms = (control, "50-30-20", "20-40-40")
    phases = ("base", "sft")
    draws, seed = 20_000, 42
    rng = np.random.default_rng(seed)
    results = {}
    rows = {}
    for arm in arms:
        base = read(root / arm / "base.metadata.json")
        bpb = read(root / arm / "fineweb-bpb.json")
        if arm == control:
            assert math.isclose(bpb["fineweb_heldout_bpb"], base["val_bpb"], rel_tol=0, abs_tol=0.001)
        stream_tokens = base["dataloader_state_dict"]["tokens"]
        assert all(math.isfinite(bpb[k]) for k in ("fineweb_heldout_bpb", "training_mixture_heldout_bpb"))
        results[arm] = {
            "mixture_target": base["mixture"],
            "rank0_prefetched_prepack_tokens": stream_tokens,
            "rank0_prefetched_prepack_token_share": {k: v / sum(stream_tokens.values()) for k, v in stream_tokens.items()},
            "rank0_source_states": base["dataloader_state_dict"]["sources"],
            "bpb": bpb,
        }
        for phase in phases:
            evaluation = read(root / arm / f"{phase}.evaluation.json")
            assert evaluation["summary"]["num_problems"] == 638
            rows[arm, phase] = predictions(root / arm / f"{phase}.predictions.jsonl")
            results[arm][phase] = {"summary": evaluation["summary"], "budget": evaluation["budget"]}

    comparisons = {}
    for phase in phases:
        for left, right in ((arms[1], control), (arms[2], control), (arms[2], arms[1])):
            comparison = paired_interval(rows[left, phase], rows[right, phase], rng, draws)
            observed = (results[left][phase]["summary"]["final_score"] -
                        results[right][phase]["summary"]["final_score"])
            assert math.isclose(comparison["delta"], observed, rel_tol=0, abs_tol=1e-12)
            comparisons[f"{phase}: {left} - {right}"] = comparison
    for arm in arms:
        comparisons[f"{arm}: sft - base"] = paired_interval(rows[arm, "sft"], rows[arm, "base"], rng, draws)

    report = {"bootstrap": {"draws": draws, "seed": seed, "method": "paired resampling within each official subset"},
              "arms": results, "comparisons": comparisons}
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for arm, result in results.items():
        print(arm, *(f"{phase} {result[phase]['summary']['final_score']:.6%}" for phase in phases),
              f"FineWeb BPB {result['bpb']['fineweb_heldout_bpb']:.8f}")
    for comparison, values in comparisons.items():
        lo, hi = values["ci95"]
        print(f"{comparison}: {values['delta'] * 100:+.3f} pp, 95% CI [{lo * 100:+.3f}, {hi * 100:+.3f}]")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
