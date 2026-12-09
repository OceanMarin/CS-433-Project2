"""Collect verified W25b evaluations and optional catalog copies."""

from pathlib import Path
import shutil
import sys

from combo_reference import SEEDS, compare, read, run_stats
from study import ARMS, LABELS, selection, verify_run, verify_start
from verify import CAP, SCOUT, verified_evaluation

BASE = "d14-20-40-40-s42"


def catalog_copy(catalog, stem, meta, recipe, seed, step):
    if catalog is None:
        return
    prefix = catalog / f"{BASE}_w25b-{recipe}-s{seed}-t{step}"
    for path, suffix in ((stem.with_suffix(".json"), ".json"),
                         (stem.with_suffix(".predictions.jsonl"), "_outputs.jsonl"),
                         (meta, "-meta.json")):
        target = prefix.with_name(prefix.name + suffix)
        if target.exists():
            assert target.read_bytes() == path.read_bytes(), target
        else:
            shutil.copyfile(path, target)


def main(root, archived, catalog=None):
    plan = read(root / "preflight.json")
    if catalog:
        catalog.mkdir(parents=True, exist_ok=True)
    print("# W25b large-dose RL\n")
    print("```text\n" + (root / "job-receipts.psv").read_text().strip() + "\n```\n")
    print("| Arm | Seed | Readout | Step | Math tokens | Code tokens | Full ledger FLOPs | Official |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    starts, runs, archive = {}, {}, []
    budget = []
    for seed in SEEDS:
        tag = f"t-s{seed}"
        meta = read(archived / f"nanochat/chatsft_checkpoints/{tag}/meta_000075.json")
        archive.append(verified_evaluation(archived / f"results/{tag}-75", f"sft:{tag}:75",
                                           meta["compute_ledger"]))
    for arm, (group, _, _, _) in ARMS.items():
        for seed in SEEDS:
            tag = f"{arm}-s{seed}"
            if not (root / f"results/{tag}.complete").exists():
                continue
            start = verify_start(root, group, seed, plan)
            tail_tag = f"{group}-tail-s{seed}"
            start_stem = root / f"results/{group}-s{seed}-start"
            start_run = verified_evaluation(start_stem, f"sft:{tail_tag}:25", start["compute_ledger"])
            starts[group, seed] = start_run
            catalog_copy(catalog, start_stem,
                         root / f"nanochat/chatsft_checkpoints/{tail_tag}/meta_000025.json",
                         f"{group}-start", seed, 25)
            rows = verify_run(root, arm, seed, plan, start)
            for step, ledger in rows.items():
                budget.append((arm, seed, step, ledger["train_flops"]))
            chosen = selection(rows, plan["plans"][arm])
            for label, step in chosen.items():
                ledger = rows[step]
                stage = ledger["stages"][-1]
                stem = root / f"results/{tag}-{label}"
                result = verified_evaluation(stem, f"rl:{tag}:{step}", ledger)
                assert result[0]["budget"]["total_flops"] == ledger["train_flops"]
                runs[arm, label, seed] = result
                catalog_copy(catalog, stem, root / f"nanochat/chatrl_checkpoints/{tag}/meta_{step:06d}.json",
                             arm, seed, step)
                score = 100 * result[0]["summary"]["final_score"]
                print(f"| {arm} | {seed} | {label} | {step} | {stage['math_tokens']:.0f} | "
                      f"{stage['code_tokens']:.0f} | {ledger['train_flops']:.0f} | {score:.2f}% |")
    if budget:
        largest = max((flops for *_, flops in budget if flops <= CAP), default=0)
        print(f"\nAudited {len(budget)} saved RL ledgers. Largest eligible ledger: {largest:.0f} FLOPs.")
    for arm, seed, step, total in budget:
        if total > CAP:
            print(f"\n**{SCOUT}.** {arm}, seed {seed}, step {step}, {total:.0f} FLOPs.")
    print("\n## Paired endpoints\n")
    print("| Arm | Readout | Reference | Official mean | Seed scores | Δ (pp) | Item 95% CI | Seed 95% CI |")
    print("|---|---|---|---:|---|---:|---|---|")
    for arm, (group, _, _, _) in ARMS.items():
        for label in ("final", *LABELS[:-1]):
            lhs = [runs.get((arm, label, s)) for s in SEEDS]
            if not all(lhs):
                print(f"| {arm} | {label} | — | Pending ({sum(x is not None for x in lhs)}/3) | — | — | — | — |")
                continue
            controls = {"Historical tail 75": archive, "Own no-RL start": [starts[group, s] for s in SEEDS]}
            if arm != "control":
                controls = {"Contemporaneous 5M (matched fraction)": [runs.get(("control", label, s)) for s in SEEDS],
                            **controls}
            stats = run_stats(lhs)
            scores = " / ".join(f"{score:.2f}%" for score in stats["seed_scores_pct"])
            for control, rhs in controls.items():
                if all(rhs):
                    d = compare(lhs, rhs)
                    item, seeds = (", ".join(f"{v:+.2f}" for v in d[key])
                                   for key in ("item_ci_pp", "seed_ci_pp"))
                    print(f"| {arm} | {label} | {control} | {stats['mean_pct']:.2f}% | {scores} | "
                          f"{d['mean_pp']:+.2f} | [{item}] | [{seeds}] |")
    print("\n## Validation-selected peaks\n")
    for arm in ARMS:
        groups = {label: [runs.get((arm, label, s)) for s in SEEDS] for label in LABELS}
        if all(all(runs_at_label) for runs_at_label in groups.values()):
            label, values = max(groups.items(), key=lambda x: run_stats(x[1])["mean_pct"])
            print(f"- {arm}: {run_stats(values)['mean_pct']:.2f}% at {label}.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
