"""Verify W28b tail-25 lineages and report W25b matched RL contrasts."""

import json
from pathlib import Path
import sys

from combo_reference import SEEDS, compare, read, run_stats
from nanochat.datapipe import fingerprints
from report import catalog_copy
from study import PLANNED_COST, planned_cost, verify_run
from verify import CAP, INTERMEDIATE_STEPS, SCOUT, verified_evaluation

ARMS = {"control": (2220, 192, 32, 512), "stacked": (1416, 256, 24, 384)}


def tail_dir(w28b, tag):
    return w28b / "nanochat/chatsft_checkpoints" / tag


def check_start(w28b, arm, seed, baseline):
    tag = f"{arm}-s{seed}"
    parent_tag = f"{arm}-parent-s{seed}"
    assert (w28b / f"results/{tag}.tail25-ready").exists()
    assert (tail_dir(w28b, tag) / "model_000025.pt").stat().st_size > 0
    tail = read(tail_dir(w28b, tag) / "meta_000025.json")
    parent = read(tail_dir(w28b, parent_tag) / "meta_001416.json")
    assert tail["model_config"] == parent["model_config"] == baseline["base"]
    ledger = tail["compute_ledger"]
    pre, par, end = ledger["stages"]
    assert pre == baseline["base_stage"]
    assert parent["compute_ledger"]["stages"] == ledger["stages"][:2]
    assert par["parent"] == "base:d14:4737" and par["model_tag"] == parent_tag
    assert end["parent"] == f"sft:{parent_tag}:1416" and end["model_tag"] == tag
    for stage, step, mix, sources in (
            (par, 1416, "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1", "sft_sources"),
            (end, 25, "gsm8k:16,mbpp:8,tinygsm:0.125", "tail_sources")):
        assert stage["stage"] == "sft" and stage["step"] == step and stage["mixture"] == mix
        assert stage["data"] == {"sft": baseline[sources]}
        assert stage["tokens"] == step * 98_304 and stage["flops"] == step * baseline["update_flops"]
    for meta, expected, lr in ((parent, ARMS[arm], 0.8), (tail, (150, 192, 32, 512), 0.4)):
        cfg = meta["user_config"]
        assert tuple(cfg[key] for key in ("num_iterations", "max_seq_len", "device_batch_size", "batch_size")) == expected
        assert cfg["init_lr_frac"] == lr and cfg["load_optimizer"] == 0
        assert cfg["warmdown_ratio"] == 0.5
    assert ledger["train_flops"] == pre["flops"] + par["flops"] + end["flops"] <= CAP
    return tail


def dose_plan(start, arm):
    flops = int(start["compute_ledger"]["train_flops"])
    headroom = CAP - flops
    # Same envelope as W25b Part 1, against the actual frozen input ledger.
    code = min(5_000_000, (headroom - planned_cost(0, 1) + 1_600_000_000) // 1_600_000_000)
    assert code > 0 and planned_cost(0, code) <= headroom
    interval = max(1, round(25 * code / 5_000_000))
    return dict(group=arm, math=0, code=code, interval=interval, start_flops=flops,
                headroom_flops=headroom, nominal_total=flops+code*PLANNED_COST,
                planning_total=flops+planned_cost(0, code))


def checkpoint_selection(ledgers, spec):
    terminal = max(ledgers)
    end = ledgers[terminal]["stages"][-1]
    assert end["math_tokens"] == 0 and end["code_tokens"] >= spec["code"]
    steps = INTERMEDIATE_STEPS if spec["code"] == 5_000_000 else (spec["interval"], 2 * spec["interval"])
    readouts = [(f"step-{step}", step) for step in steps if step < terminal] + [("final", terminal)]
    return {label: step for label, step in readouts if ledgers[step]["train_flops"] <= CAP}


def get_run(root, w28b, baseline, arm, seed):
    tag = f"{arm}-s{seed}"
    start = check_start(w28b, arm, seed, baseline)
    spec = dose_plan(start, arm)
    assert read(root / f"results/{tag}.plan.json") == spec
    alias = root / f"nanochat/chatsft_checkpoints/{arm}-tail-s{seed}/meta_000025.json"
    assert read(alias) == start
    ledgers = verify_run(root, arm, seed, {**baseline, "plans": {arm: spec}}, start)
    return start, spec, ledgers


def collect(root, w28b, baseline, archived, catalog=None):
    if catalog:
        catalog.mkdir(parents=True, exist_ok=True)
    print("# W25b Part 2 stacked-parent RL\n")
    for name in ("job-map.tsv", "job-receipts.psv"):
        print("```text\n" + (root / name).read_text().strip() + "\n```\n")
    print("| Arm | Seed | Readout | Step | Actual code tokens | Total FLOPs | Official |")
    print("|---|---:|---|---:|---:|---:|---:|")
    results = {}
    references = []
    audited, scouting = [], []
    for seed in SEEDS:
        old_tag = f"t-s{seed}"
        old = read(archived / f"nanochat/chatsft_checkpoints/{old_tag}/meta_000075.json")
        references.append(verified_evaluation(archived / f"results/{old_tag}-75", f"sft:{old_tag}:75",
                                              old["compute_ledger"]))
        for arm in ARMS:
            tag = f"{arm}-s{seed}"
            if not (root / f"results/{tag}.complete").exists():
                continue
            start, spec, ledgers = get_run(root, w28b, baseline, arm, seed)
            audited.extend(ledger["train_flops"] for ledger in ledgers.values())
            scouting.extend((tag, step, ledger["train_flops"]) for step, ledger in ledgers.items()
                            if ledger["train_flops"] > CAP)
            start_ledger = start["compute_ledger"]
            cases = [("start", 25, start_ledger, f"sft:{arm}-tail-s{seed}:25",
                      tail_dir(w28b, tag) / "meta_000025.json", 0)]
            for label, step in checkpoint_selection(ledgers, spec).items():
                ledger = ledgers[step]
                cases.append((label, step, ledger, f"rl:{tag}:{step}",
                              root / f"nanochat/chatrl_checkpoints/{tag}/meta_{step:06d}.json",
                              int(ledger["stages"][-1]["code_tokens"])))
            for label, step, ledger, model, meta, tokens in cases:
                stem = root / f"results/{tag}-{label}"
                result = verified_evaluation(stem, model, ledger)
                assert result[0]["budget"]["total_flops"] == ledger["train_flops"]
                results[arm, label, seed] = result
                recipe = f"w28b-{arm}-{'start' if label == 'start' else 'code-rl'}"
                catalog_copy(catalog, stem, meta, recipe, seed, step)
                print(f"| {arm} | {seed} | {label} | {step} | {tokens} | {ledger['train_flops']:.0f} | "
                      f"{100 * result[0]['summary']['final_score']:.2f}% |")
    print(f"\nAudited {len(audited)} saved RL ledgers.")
    for tag, step, flops in scouting:
        print(f"\n**{SCOUT}.** {tag}, step {step}, {flops:.0f} FLOPs.")
    print("\n## Paired comparisons\n")
    print("| Arm | Readout | Reference | Mean | Seed scores | Difference | Item 95% CI | Seed 95% CI |")
    print("|---|---|---|---:|---|---:|---|---|")
    labels = ("final", "start", *sorted({label for _, label, _ in results} - {"start", "final"}))
    for arm in ARMS:
        for label in labels:
            left = [results.get((arm, label, seed)) for seed in SEEDS]
            if not all(left):
                print(f"| {arm} | {label} | — | Pending ({sum(x is not None for x in left)}/3) | — | — | — | — |")
                continue
            comparisons = {"Historical tail 75": references}
            if label != "start":
                comparisons["Own tail-25 start"] = [results.get((arm, "start", seed)) for seed in SEEDS]
            if arm == "stacked":
                comparisons["W28b control, same readout"] = [results.get(("control", label, seed)) for seed in SEEDS]
            stats = run_stats(left)
            scores = " / ".join(f"{v:.2f}%" for v in stats["seed_scores_pct"])
            for name, right in comparisons.items():
                if all(right):
                    d = compare(left, right)
                    item, seeds = (", ".join(f"{v:+.2f}" for v in d[key]) for key in ("item_ci_pp", "seed_ci_pp"))
                    print(f"| {arm} | {label} | {name} | {stats['mean_pct']:.2f}% | {scores} | "
                          f"{d['mean_pp']:+.2f} pp | [{item}] | [{seeds}] |")


if __name__ == "__main__":
    action, root_path, w28b_path, part1_path, *args = sys.argv[1:]
    root, w28b, part1 = map(Path, (root_path, w28b_path, part1_path))
    baseline = read(part1 / "preflight.json")
    if action == "preflight":
        assert fingerprints(("tinygsm", "mbpp"), "rl") == {key: baseline["rl_sources"][key]
                                                              for key in ("tinygsm", "mbpp")}
        for seed in SEEDS:
            for arm in ARMS:
                if (w28b / f"results/{arm}-s{seed}.tail25-ready").exists():
                    print(arm, seed, dose_plan(check_start(w28b, arm, seed, baseline), arm))
                else:
                    print(arm, seed, "Awaiting ready marker; runtime will check the ledger.")
    elif action == "collect":
        collect(root, w28b, baseline, *map(Path, args))
    else:
        arm, seed = args[0], int(args[1])
        if action == "plan":
            print(json.dumps(dose_plan(check_start(w28b, arm, seed, baseline), arm), indent=2))
        elif action == "params":
            spec = read(root / f"results/{arm}-s{seed}.plan.json")
            print(spec["code"], spec["interval"])
        elif action == "select":
            _, spec, ledgers = get_run(root, w28b, baseline, arm, seed)
            for step, ledger in ledgers.items():
                if ledger["train_flops"] > CAP:
                    print(f"{SCOUT}: {arm}, seed {seed}, step {step}, "
                          f"{ledger['train_flops']:.0f} FLOPs", file=sys.stderr)
            for label, step in checkpoint_selection(ledgers, spec).items():
                print(label, step)
        else:
            raise SystemExit(f"Unknown action: {action}")
