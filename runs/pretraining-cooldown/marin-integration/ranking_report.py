"""Join the old diagnostics and Marin outcomes by official validation item."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from verify import prediction_rows, read, write


LABELS = {"cd25": "20/40/40, cooldown 0.25", "fw60fm40-lr001": "60/40/0, pretrain matrix LR 0.01",
          "fw60fm40-lr002": "60/40/0, pretrain matrix LR 0.02", "fineweb": "FineWeb",
          "pre2394": "FineWeb pre2394 replay"}
SCRATCH = Path("/scratch/bche")
OLD = {
    "cd25": SCRATCH / "cs433-pretraining-cooldown-a5c7c4a/runner/20-40-40",
    "fw60fm40-lr001": SCRATCH / "cs433-pretraining-matrix-lr-a5c7c4a/lr-001",
    "fw60fm40-lr002": SCRATCH / "cs433-pretraining-factorial-a5c7c4a/60-40-0",
    "fineweb": SCRATCH / "cs433-pretraining-mixture-a5c7c4a/runner/control",
}


def paired(left, right, rng):
    assert left.keys() == right.keys()
    groups = {}
    for key in sorted(left):
        groups.setdefault(key[:2], []).append(int(left[key]["correct"]) - int(right[key]["correct"]))
    assert sorted(map(len, groups.values())) == [91, 147, 200, 200]
    draws = np.zeros(20_000)
    observed = 0.0
    for group in groups.values():
        values = np.asarray(group)
        counts = rng.multinomial(len(values), [(values == value).mean() for value in (-1, 0, 1)], size=len(draws))
        draws += (counts[:, 2] - counts[:, 0]) / (4 * len(values))
        observed += values.mean() / 4
    return {"delta_pp": float(100 * observed), "interval_pp": (100 * np.quantile(draws, [0.025, 0.975])).tolist()}


def interval_text(result):
    low, high = result["interval_pp"]
    return f"{result['delta_pp']:+.3f} [{low:+.3f}, {high:+.3f}]"


def report(root):
    ranking = root / "ranking"
    groups = {arm: (ranking if arm in ("fw60fm40-lr001", "fw60fm40-lr002", "fineweb") else root)
              for arm in LABELS}
    records = {arm: read(base / f"{arm}.verified.json") for arm, base in groups.items()}
    predictions = {arm: prediction_rows(base / f"nanochat/results/{arm}_outputs.jsonl") for arm, base in groups.items()}
    old = {arm: read(path / "sft.evaluation.json")["summary"]["final_score"] for arm, path in OLD.items()}
    scores = {arm: record["evaluation"]["summary"]["final_score"] for arm, record in records.items()}
    assert len({record["actual_steps"] for record in records.values()}) == 1
    rng = np.random.default_rng(42)
    change = {arm: paired(predictions[arm], prediction_rows(path / "sft.predictions.jsonl"), rng)
              for arm, path in OLD.items()}
    order = sorted(LABELS, key=scores.get, reverse=True)
    pairs = {f"{left} - {right}": paired(predictions[left], predictions[right], rng)
             for left, right in combinations(order, 2)}
    policy = (ranking / "lr001-policy").read_text().strip()
    jobs = {"cd25": "5226975_0", "pre2394": "5226975_1",
            "fw60fm40-lr001": f"{(ranking / 'lr001-job-id').read_text().strip()}_0",
            "fw60fm40-lr002": f"{(ranking / 'standard-job-id').read_text().strip()}_1",
            "fineweb": f"{(ranking / 'standard-job-id').read_text().strip()}_2"}
    lines = ["# Frozen-base ranking under Marin SFT", "",
             "| Base | Old fixed-147 score | Marin SFT score | Change in pp [paired 95% interval] | SFT updates | SFT FLOPs | Total FLOPs | Slurm |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm in order:
        ledger = records[arm]["metadata"]["compute_ledger"]
        old_score = f"{old[arm]:.4%}" if arm in old else "—"
        difference = interval_text(change[arm]) if arm in change else "—"
        lines.append(f"| {LABELS[arm]} | {old_score} | {scores[arm]:.4%} | {difference} | {records[arm]['actual_steps']} | "
                     f"{ledger['stages'][-1]['flops']:.16g} | {ledger['train_flops']:.16g} | `{jobs[arm]}` |")
    lines += ["", "Every new evaluation covers the same 638 public items. The four 2,457-update bases have equal pretraining FLOPs. "
              "The pre2394 replay is listed for recipe context. The old fixed-147 scores used the earlier SFT data and optimizer policy.", ""]
    if policy == "pin":
        lines += ["The 0.01 pretrained arm passes `--matrix-lr 0.02` explicitly so its effective Marin SFT matrix rate matches the other arms. "
                  "The other runs reach 0.02 through the recipe's inheritance rule.", ""]
    else:
        lines += ["The 0.01 pretrained arm inherits a 0.01 matrix LR in SFT. The other arms inherit 0.02. "
                  "The ranking measures the frozen bases under the recipe's inheritance rule.", ""]
    optimizer = read(ranking / "optimizer-evidence.json")
    muon = [group for group in optimizer["groups"] if group["kind"] == "muon"]
    multipliers = ", ".join(f"{group['shape_multiplier']:g}" for group in muon)
    lines += [f"The saved optimizer snapshots match across arms. The four Muon groups have initial LR {muon[0]['initial_lr']:g} "
              f"after the unchanged `init-lr-frac=0.8`, with shape multipliers {multipliers}. "
              "The evidence file records the AdamW groups, inherited arguments and final group settings.", ""]
    lines += ["## Pairwise differences between Marin runs", "", "| Comparison | Score difference in pp [paired 95% interval] |", "|---|---:|"]
    lines += [f"| {name} | {interval_text(value)} |" for name, value in pairs.items()]
    lines += ["", "The 20,000 paired resamples use the four official subsets with equal weight and condition on the saved checkpoints.", "",
              "## `analyze.py` results", ""]
    for arm in order:
        table = (groups[arm] / f"{arm}.analysis.txt").read_text(encoding="utf-8").split("\n\n", 1)[0]
        lines += [f"### {LABELS[arm]}", "", "```text", table, "```", ""]
    (ranking / "RANKING.md").write_text("\n".join(lines), encoding="utf-8")
    write(ranking / "ranking.json", {"scores": scores, "old_scores": old, "change": change, "pairs": pairs, "jobs": jobs})


if __name__ == "__main__":
    report(Path(sys.argv[1]))
