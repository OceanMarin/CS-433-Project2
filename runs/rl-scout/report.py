"""Verify official evaluations and render the paired RL scouting report."""

import json
import math
from pathlib import Path
import subprocess
import sys

from combo_reference import SEEDS, SUBSETS, compare, read, run_stats
from nanochat.rl import COST_PER_TOKEN, SOURCES
from scripts.evaluate import OFFICIAL_CONFIG
from scripts.plan_budget import build_model


ARMS = {"a": (20_000_000, 0), "b": (0, 20_000_000),
        "c": (20_000_000, 20_000_000), "d": (60_000_000, 60_000_000)}
DOSES = ("~25%", "~50%", "~75%", "Final")
LABEL = "SCOUTING ONLY"
BUDGET = 3e18


def evaluation(stem, model, ledger):
    receipt = read(stem.with_suffix(".json"))
    assert receipt["model"] == model and receipt["config"] == OFFICIAL_CONFIG
    assert receipt["suite"] == "data/val" and receipt["summary"]["num_problems"] == 638
    assert math.isclose(receipt["budget"]["total_flops"], ledger["train_flops"], rel_tol=1e-14)
    rows = [json.loads(s) for s in stem.with_suffix(".predictions.jsonl").read_text().splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 638
    assert not any(row["over_allowance"] for row in rows)
    groups = {}
    for subset, n in SUBSETS.items():
        items = {r["id"]: int(r["correct"]) for r in rows if f'{r["family"]}/{r["subset"]}' == subset}
        accuracy = sum(items.values()) / n
        reported = receipt["summary"]["subsets"][subset]
        assert len(items) == n == reported["n"] and accuracy == reported["accuracy"]
        groups[subset] = items
    assert math.isclose(receipt["summary"]["final_score"],
                        sum(s["accuracy"] for s in receipt["summary"]["subsets"].values()) / 4)
    calls = read(stem.with_suffix(".calls.json"))
    arithmetic = [calls[key] for key in groups["math/arithmetic"]]
    assert calls.keys() == groups["math/arithmetic"].keys() | groups["math/gsm8k_easy"].keys()
    call_cols = (
        sum(x["calls"] for x in arithmetic),
        sum(x["calls"] > 0 for x in arithmetic),
        sum(x["returned"] for x in arithmetic),
    )
    return (receipt, groups), call_cols


def score_cells(result):
    summary = result[0]["summary"]
    return " | ".join(f"{100 * x:.2f}%" for x in
                      [summary["final_score"], *(summary["subsets"][k]["accuracy"] for k in SUBSETS)])


def stage(meta, source, step):
    ledger = meta["compute_ledger"]
    before = source["compute_ledger"]
    rl_stage = ledger["stages"][-1]
    assert ledger["stages"][:-1] == before["stages"] and meta["model_config"] == source["model_config"]
    assert rl_stage["stage"] == "rl" and rl_stage["step"] == step
    assert math.isclose(ledger["train_flops"], before["train_flops"] + rl_stage["flops"], rel_tol=1e-14)
    assert ledger["train_flops"] > BUDGET
    return ledger, rl_stage


def budget_rows(root, baseline, costs):
    ledger = baseline["compute_ledger"]
    pre, *sft = ledger["stages"]
    assert pre["step"] == 4737 and len(sft) == 2
    model = build_model({"depth": 14})
    assert vars(model.config) == baseline["model_config"]
    per_token = model.estimate_flops()
    positions = pre["tokens"] // pre["step"]
    sft_updates = sum(s["step"] for s in sft)
    sft_positions = sft[0]["tokens"] // sft[0]["step"]
    assert all(s["tokens"] == s["step"] * sft_positions for s in sft)
    assert positions == 524_288 and sft_positions == 98_304
    assert math.isclose(pre["flops"], per_token * pre["tokens"], rel_tol=1e-14)
    sft_flops = sum(s["flops"] for s in sft)
    assert math.isclose(sft_flops, sft_updates * sft_positions * per_token, rel_tol=1e-14)
    print(f"The d14 budget planner uses {per_token:,} FLOPs per training position and "
          f"{COST_PER_TOKEN * per_token:,.1f} estimated FLOPs per RL token. "
          f"Each of the {pre['step']:,} historical pretraining steps cost "
          f"{positions * per_token:,} FLOPs. The two SFT stages total {sft_updates:,} updates "
          f"at {sft_positions:,} positions per update. The planner's `--sft-batch-size 96` "
          "expresses that position count at its 1,024-token context length. "
          "The measured column uses the largest final RL ledger cost across the three seeds.")
    print("\n| Scope | Arm | Math tokens | Code tokens | Planned C_RL | Planned steps cut | "
          "Planned steps remaining | Largest measured C_RL | Steps cut at measured cost |\n"
          "|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm, (math_tokens, code_tokens) in ARMS.items():
        command = [sys.executable, "-m", "scripts.plan_budget", "--depth", "14", "--sft-steps",
                   str(sft_updates), "--sft-batch-size", "96", "--fill",
                   "--rl-math-tokens", str(math_tokens), "--rl-code-tokens", str(code_tokens)]
        receipt = subprocess.check_output(command, text=True)
        (root / "results" / f"plan-{arm}.txt").write_text(receipt)
        cli_line, = [s for s in receipt.splitlines() if "scripts.base_train" in s]
        cli_steps = int(cli_line.split("--num-iterations ", 1)[1].split()[0])
        assert "--batch-size 512" in cli_line
        estimate = (math_tokens + code_tokens) * COST_PER_TOKEN * per_token
        step_cost = positions * per_token
        assert cli_steps == math.floor((BUDGET - sft_flops - estimate) / step_cost)
        largest = max(costs[arm]) if len(costs[arm]) == len(SEEDS) else None
        measured_cols = "Pending | Pending"
        if largest is not None:
            measured = math.floor((BUDGET - sft_flops - largest) / step_cost)
            measured_cols = f"{largest:.6e} | {pre['step'] - measured}"
        print(f"| {LABEL} | {arm} | {math_tokens:,} | {code_tokens:,} | {estimate:.6e} | "
              f"{pre['step'] - cli_steps} | {cli_steps} | {measured_cols} |")


def generate(root, historical):
    print("# W14 d14 RL scouting\n")
    print("**SCOUTING ONLY.** All evaluated RL checkpoints exceed the strict 3e18 training FLOP cap. "
          "These checkpoints are ineligible for team submission.\n")
    prep_id = (root / "prep-job-id").read_text().strip()
    run_id = (root / "train-job-id").read_text().strip()
    finished = sorted(p.stem for p in (root / "results").glob("*.steps"))
    print(f"Kuma data-preparation job `{prep_id}` runs the fixed `scripts.prepare_data --rl`. "
          f"The L40S array `{run_id}` assigns each combination of arms a–d and SFT seeds 1, 2 and 42 "
          f"one job, with arms varying fastest. Verified evaluation set receipts available "
          f"for {len(finished)}/12 combinations. Starting lineage compute was "
          "2.997140529630413e18 FLOPs per seed.\n")
    jobs = {}
    for line in (root / "job-receipts.psv").read_text().splitlines():
        job, _, state, exit_code, elapsed, node = line.split("|")
        jobs[job] = (state, exit_code, elapsed, node)
    assert jobs[prep_id][:2] == ("COMPLETED", "0:0")
    print("| Scope | Task | Arm | SFT seed | Slurm state | Exit code | Elapsed | Node |\n"
          "|---|---|---|---:|---|---|---|---|")
    for seed_index, seed in enumerate(SEEDS):
        for arm_index, arm in enumerate(ARMS):
            job = f"{run_id}_{seed_index * len(ARMS) + arm_index}"
            state, exit_code, elapsed, node = jobs.get(job, ("PENDING", "—", "—", "—"))
            print(f"| {LABEL} | {job} | {arm} | {seed} | {state} | {exit_code} | {elapsed} | {node} |")
    print()
    manifests = {
        name: read(root / f"nanochat/data/rl/{name}/manifest.json")
        for name in ("gsm8k", "tinygsm", "mbpp")
    }
    counts = ", ".join(f"{name} {m['counts']['train']:,}" for name, m in manifests.items())
    print(f"The fixed preparation pipeline produced these training rows after filtering and decontamination: "
          f"{counts}. Checkpoint ledgers are checked against those manifest fingerprints. "
          "The released validation suite is reserved for official evaluation and the fixed preparation "
          "pipeline's contamination check.\n")
    print(f"Per-item predictions and calculator diagnostics are in `{root}/results`. "
          f"Saved RL checkpoint ledgers are in `{root}/arms/*/nanochat/chatrl_checkpoints`. "
          "The evaluator is `scripts.evaluate` with the unchanged official solver configuration. "
          "The same diagnostics wrapper counts calculator spans in the official evaluator's "
          "generated sequences for both SFT and RL.\n")
    print("## Official full-suite scores and calculator calls\n")
    print("Scores use the official solver on all 638 items. Arithmetic counts give total completed "
          "calculator call spans, number of items with at least one call out of 200, and returned "
          "calculator output spans. Per-token cost divides the checkpoint's full RL ledger cost by "
          "actual math plus code tokens, including prompts.\n")
    print("| Scope | Arm | SFT seed | Stage | Step | Score | Arithmetic | GSM8K Easy | Python Math | "
          "MBPP Easy | Calls | Items with calls | Returned | Math tokens | Code tokens | C_RL | FLOPs / RL token |\n"
          "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    starts, parents, start_call_items, call_items = [], {}, [], {}
    for seed in SEEDS:
        tag = f"t-s{seed}"
        parents[seed] = read(root / f"nanochat/chatsft_checkpoints/{tag}/meta_000075.json")
        ledger = parents[seed]["compute_ledger"]
        historical_result = historical / f"results/{tag}-75"
        result, (calls, items, returns) = evaluation(historical_result, f"sft:{tag}:75", ledger)
        starts.append(result)
        start_call_items.append(items)
        print(f"| Reference | SFT | {seed} | Start | 75 | {score_cells(result)} | "
              f"{calls} | {items} | {returns} | 0 | 0 | 0 | — |")
    groups, costs, ratios = {}, {}, {}
    per_token = build_model({"depth": 14}).estimate_flops()
    for arm, (math_tokens, code_tokens) in ARMS.items():
        sources = (SOURCES["math"] if math_tokens else []) + (SOURCES["code"] if code_tokens else [])
        fingerprints = {name: manifests[name]["fingerprint"] for name in sources}
        groups[arm] = {dose: [] for dose in DOSES}
        call_items[arm] = {dose: [] for dose in DOSES}
        costs[arm] = []
        for seed in SEEDS:
            tag = f"t-s{seed}"
            step_file = root / f"results/{arm}-s{seed}.steps"
            if not step_file.exists():
                continue
            steps = [int(s) for s in step_file.read_text().split()]
            assert len(steps) == len(set(steps)) == 4 and steps == sorted(steps)
            for dose, step in zip(DOSES, steps, strict=True):
                meta = read(root / f"arms/{arm}/nanochat/chatrl_checkpoints/{tag}/meta_{step:06}.json")
                ledger, entry = stage(meta, parents[seed], step)
                assert entry["parent"] == f"sft:{tag}:75"
                assert entry["data"]["rl"] == fingerprints
                stem = root / f"results/{arm}-s{seed}-{step}"
                result, (calls, items, returns) = evaluation(stem, f"rl:{tag}:{step}", ledger)
                m, c, flops = int(entry["math_tokens"]), int(entry["code_tokens"]), entry["flops"]
                assert result[0]["budget"]["rl_flops"] == flops
                assert (math_tokens > 0 or m == 0) and (code_tokens > 0 or c == 0)
                if dose == "Final":
                    assert m >= math_tokens and c >= code_tokens
                    costs[arm].append(flops)
                groups[arm][dose].append(result)
                call_items[arm][dose].append(items)
                ratios.setdefault(arm, []).append(flops / (m + c) / per_token)
                print(f"| {LABEL} | {arm} | {seed} | {dose} | {step} | {score_cells(result)} | "
                      f"{calls} | {items} | {returns} | {m:,} | {c:,} | {flops:.6e} | {flops / (m+c):.6e} |")

    print("\n## Paired differences against the three starting checkpoints\n")
    print("The 95% item intervals use the Final SFT method's 20,000 stratified resamples, "
          "with shared sampled IDs across seeds and equal weight per subset. The 95% seed intervals "
          "use paired t intervals with two degrees of freedom. The intermediate estimates describe "
          "matched approximate budget fractions across seeds. Differences are in percentage points.\n")
    print("| Scope | Arm | Stage | Mean score | Seed 1 | Seed 2 | Seed 42 | Mean Δ | Item 95% CI | Seed 95% CI |\n"
          "|---|---|---|---:|---:|---:|---:|---:|---|---|")
    for arm, by_dose in groups.items():
        for dose, runs in by_dose.items():
            if len(runs) < len(SEEDS):
                print(f"| {LABEL} | {arm} | {dose} | Pending ({len(runs)}/3) | — | — | — | — | — | — |")
                continue
            result = compare(runs, starts)
            stats = run_stats(runs)
            deltas = " | ".join(f"{x:+.2f}" for x in result["seed_deltas_pp"])
            item = ", ".join(f"{x:+.2f}" for x in result["item_ci_pp"])
            seed_ci = ", ".join(f"{x:+.2f}" for x in result["seed_ci_pp"])
            print(f"| {LABEL} | {arm} | {dose} | {stats['mean_pct']:.2f}% | {deltas} | "
                  f"{result['mean_pp']:+.2f} | [{item}] | [{seed_ci}] |")

    print("\n### Mean subset differences\n")
    print("Each cell is the three-seed mean subset accuracy difference against the matched starting "
          "checkpoint, in percentage points. The last column is the three-seed mean change in the "
          "number of Arithmetic items with at least one calculator call.\n")
    print("| Scope | Arm | Stage | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ items with calls |\n"
          "|---|---|---|---:|---:|---:|---:|---:|")
    for arm, by_dose in groups.items():
        for dose, runs in by_dose.items():
            if len(runs) < len(SEEDS):
                continue
            cells = []
            for subset in SUBSETS:
                diffs = [100 * (r["summary"]["subsets"][subset]["accuracy"] - s["summary"]["subsets"][subset]["accuracy"])
                         for (r, _), (s, _) in zip(runs, starts, strict=True)]
                cells.append(f"{sum(diffs) / len(diffs):+.2f}")
            call_diff = sum(a - b for a, b in zip(call_items[arm][dose], start_call_items, strict=True)) / len(SEEDS)
            print(f"| {LABEL} | {arm} | {dose} | {' | '.join(cells)} | {call_diff:+.1f} |")

    print("\n## RL cost per token at d14\n")
    print(f"`estimate_flops()` for d14 is {per_token:,} FLOPs per training token, so the planner's "
          f"`COST_PER_TOKEN = {COST_PER_TOKEN}` predicts {COST_PER_TOKEN * per_token:.4e} FLOPs per RL token. "
          "The table divides each evaluated checkpoint's ledger C_RL by its actual RL tokens and by "
          "`estimate_flops()`.\n")
    print("| Scope | Arm | Checkpoints | Measured C_RL / (RL tokens × estimate_flops) | FLOPs / RL token |\n"
          "|---|---|---:|---|---|")
    for arm, values in ratios.items():
        lo, hi = min(values), max(values)
        print(f"| {LABEL} | {arm} | {len(values)} | {lo:.4f}–{hi:.4f} | "
              f"{lo * per_token:.4e}–{hi * per_token:.4e} |")

    print("\n## Pretraining reduction for a strict-budget rebuild\n")
    budget_rows(root, parents[SEEDS[0]], costs)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
