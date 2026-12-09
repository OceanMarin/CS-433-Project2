"""Verify matched SFT-only evaluations from the saved W34 stacked and control checkpoints."""

from pathlib import Path
import sys

from combo_reference import compare, evaluation, read, run_stats
from report import CAP, PARENT_STEP, SEEDS, TAIL_MIX, checkpoint, verified_parent


def endpoints(root, plan, arm, seed):
    parent_tag, tail_tag = f"{arm}-parent-s{seed}", f"{arm}-s{seed}"
    directory = root / "nanochat/chatsft_checkpoints"
    for tag, step in ((parent_tag, PARENT_STEP), (tail_tag, 25)):
        assert (directory / tag / f"model_{step:06}.pt").stat().st_size > 0
    parent = verified_parent(root, plan, arm, seed)["compute_ledger"]
    tail = checkpoint(root, plan, tail_tag, 25, TAIL_MIX, 150, 192, 32, 512,
                      parent, f"sft:{parent_tag}:{PARENT_STEP}", "tail", tail_stop=25)["compute_ledger"]
    assert int(tail["train_flops"]) == plan["start_flops"] <= CAP
    return {"parent": (f"sft:{parent_tag}:{PARENT_STEP}", parent), "tail25": (f"sft:{tail_tag}:25", tail)}


def markdown(root, plan):
    results = Path(__file__).resolve().parent / "results"
    groups = {}
    print("# W34 saved stacked and control SFT-only evaluations\n")
    print("| Arm | Seed | Endpoint | Official | Ledger FLOPs |")
    print("|---|---:|---|---:|---:|")
    for arm in ("control", "stacked"):
        for seed in SEEDS:
            if not (results / f"{arm}-s{seed}.done").is_file():
                continue
            for label, (model, ledger) in endpoints(root, plan, arm, seed).items():
                stem = results / f"{arm}-s{seed}-{label}"
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    plan["eval_config"], ledger["train_flops"])
                receipt = result[0]
                assert receipt["model"] == model and receipt["suite"] == "data/val"
                assert receipt["budget"]["rl_flops"] == receipt["budget"]["data_flops"] == 0
                groups.setdefault((arm, label), []).append(result)
                print(f"| {arm} | {seed} | {label} | {receipt['summary']['final_score']:.2%} | "
                      f"{ledger['train_flops']:.0f} |")

    print("\n| Contrast | Candidate mean | Control mean | Δ (pp) | Item 95% CI | SFT seed 95% CI |")
    print("|---|---:|---:|---:|---|---|")
    for label in ("parent", "tail25"):
        left = groups.get(("stacked", label), [])
        right = groups.get(("control", label), [])
        if len(left) != len(SEEDS) or len(right) != len(SEEDS):
            continue
        effect = compare(left, right)
        intervals = [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in (effect["item_ci_pp"], effect["seed_ci_pp"])]
        print(f"| Stacked vs control {label} | {run_stats(left)['mean_pct']:.2f}% | "
              f"{run_stats(right)['mean_pct']:.2f}% | {effect['mean_pp']:+.2f} | " + " | ".join(intervals) + " |")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plan = read(root / "preflight.json")
    if len(sys.argv) == 2:
        markdown(root, plan)
    else:
        command, arm, seed = sys.argv[2:]
        assert command == "start"
        for label, (_, ledger) in endpoints(root, plan, arm, int(seed)).items():
            print(f"{arm}-s{seed} {label}: {ledger['train_flops']:.0f} FLOPs")
