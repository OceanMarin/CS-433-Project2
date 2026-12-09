"""Assemble official W18 results and test the predeclared replication gate."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_verify import BUDGET, FINAL, PARENT, PARENT_CAP, STEPS, TAIL, W2_BASE, verify_sft
from combo_reference import SUBSETS, evaluation, read, run_stats
from verify import CHECK, PROXY_SOURCES, base


PRIMARY_SEEDS = (1, 2, 42)
EXTRA_SEEDS = (3, 4)
SEEDS = PRIMARY_SEEDS + EXTRA_SEEDS
TAILS = (50, 75, 100)
ENDPOINTS = {"Tail 75 (primary)": (75,), "Tail 50": (50,), "Tail 100": (100,)}
W17_CONTROL = Path("/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e/d14")
LABELS = ("Official", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")
ERROR_CLASSES = ("Pass", "Syntax", "Runtime", "Logic", "Cap", "Name", "Signature", "Format")


def measured_runs(plan, config, bases, name):
    rows = {}
    for seed, out in zip(SEEDS, bases):
        parent_name = f"double-s{seed}"
        tail_name = f"t-s{seed}"
        checkpoints = out / "nanochat/chatsft_checkpoints"
        base_meta = read((W2_BASE / "meta_004737.json") if name == "d14" else (out / "base.json"))
        parent_meta = read(checkpoints / parent_name / f"meta_{PARENT_CAP:06}.json")
        parent_ledger = verify_sft(parent_meta, base_meta["compute_ledger"], plan, PARENT, plan["sft"],
                                   f"base:{name}:{STEPS}", 2220, PARENT_CAP, 0.8)
        assert parent_meta["step"] == PARENT_CAP
        for tail in TAILS:
            suffix = checkpoints / tail_name / f"meta_{tail:06}.json"
            meta = read(suffix)
            assert meta["step"] == tail
            ledger = verify_sft(meta, parent_ledger, plan, TAIL, plan["tail_data"],
                                f"sft:{parent_name}:{PARENT_CAP}", 150, 100, 0.4)
            args = meta["user_config"]
            assert [args[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            stem = out / "results" / f"{tail_name}-{tail}"
            receipt, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                         config, ledger["train_flops"])
            assert receipt["model"] == f"sft:{tail_name}:{tail}"
            assert receipt["budget"]["data_flops"] == 0 and receipt["budget"]["rl_flops"] == 0
            assert receipt["budget"]["pretrain_flops"] == plan["pretrain_flops"]
            assert abs(receipt["budget"]["sft_flops"] - (PARENT_CAP + tail) * plan["sft_flops_per_update"]) < 1024
            calls = read(stem.with_suffix(".calls.json"))
            arithmetic = groups["math/arithmetic"]
            assert calls.keys() == arithmetic.keys() | groups["math/gsm8k_easy"].keys()
            counts = [calls[key]["calls"] for key in arithmetic]
            rows[seed, tail] = (receipt, groups, sum(count > 0 for count in counts), sum(counts))
    return rows


def paired(left, right, tails, selected_seeds=SEEDS):
    rng = np.random.default_rng(43318)
    bootstrap_by_subset = []
    seed_by_subset = []
    for subset, size in SUBSETS.items():
        keys = sorted(left[selected_seeds[0], tails[0]][1][subset])
        assert len(keys) == size
        changes = []
        for seed in selected_seeds:
            for tail in tails:
                lhs, rhs = (arm[seed, tail][1][subset] for arm in (left, right))
                assert lhs.keys() == rhs.keys() == set(keys)
                changes.append([lhs[key] - rhs[key] for key in keys])
        values = np.asarray(changes).reshape(len(selected_seeds), len(tails), size)
        seed_by_subset.append(100 * values.mean(axis=(1, 2)))
        pooled = values.sum(axis=(0, 1))
        support = np.arange(-len(changes), len(changes) + 1)
        probabilities = [(pooled == count).mean() for count in support]
        bootstrap = rng.multinomial(size, probabilities, size=20_000) @ support
        bootstrap_by_subset.append(100 * bootstrap / (len(changes) * size))
    bootstrap_by_subset = np.asarray(bootstrap_by_subset)
    seed_by_subset = np.asarray(seed_by_subset)
    item_draws = np.vstack((bootstrap_by_subset.mean(axis=0), bootstrap_by_subset))
    per_seed = np.vstack((seed_by_subset.mean(axis=0), seed_by_subset))
    effects = []
    t_critical = {3: 4.302652729696142, 5: 2.7764451051977987}[len(selected_seeds)]
    for label, draws, seeds in zip(LABELS, item_draws, per_seed):
        center = seeds.mean()
        radius = t_critical * seeds.std(ddof=1) / np.sqrt(len(selected_seeds))
        effects.append((label, center, np.quantile(draws, [0.025, 0.975]), (center - radius, center + radius)))
    return effects


def mbpp_breakdown(root, datasets):
    diagnostics = read(root / "mbpp-errors.json")
    print()
    print("## MBPP Easy error classes")
    print()
    print("Counts pool seed-item trials. W16's official-program recheck labels syntax and compile "
          "errors, non-interface runtime exceptions or timeouts, and failed assertions as distinct "
          "classes. The recheck verifies every pass/fail verdict against the official receipt.")
    print()
    print("| Arm | Endpoint | Trials | Pass | Syntax/compile | Runtime | Logic | "
          "Likely incomplete at cap | Entry point | Signature | Format |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, values in datasets.items():
        for endpoint, seeds, tails in (("Tail 75 (primary)", PRIMARY_SEEDS, (75,)),
                                       ("All tails and seeds", SEEDS, TAILS)):
            totals = {label: 0 for label in ERROR_CLASSES}
            for seed in seeds:
                for tail in tails:
                    entry = diagnostics[f"{arm}/t-s{seed}-{tail}.predictions.jsonl"]
                    assert sum(entry.values()) == 91
                    assert entry.get("Pass", 0) == sum(values[seed, tail][1]["code/mbpp_easy"].values())
                    for label, count in entry.items():
                        totals["Runtime" if label == "Timeout" else label] += count
            cells = " | ".join(str(totals[label]) for label in ERROR_CLASSES)
            print(f"| {arm} | {endpoint} | {sum(totals.values()):,} | {cells} |")


def detailed_report(root, datasets, plan):
    capacity = read(root / "selection/capacity.json")
    selection = read(root / "selection/selection.json")
    print("# W18 MBPP-style CodeParrot selection")
    print()
    w2_mean = np.mean([datasets["W2"][seed, 75][0]["summary"]["final_score"] for seed in PRIMARY_SEEDS])
    print(f"**Both selected-CodeParrot arms scored below the historical W2 lineage at tail 75.** "
          f"The historical W2 mean was **{w2_mean:.2%}** over SFT seeds 1, 2 and 42.")
    for name, results in datasets.items():
        if name == "W2":
            continue
        mean = np.mean([results[seed, 75][0]["summary"]["final_score"] for seed in PRIMARY_SEEDS])
        _, delta, item, seed = paired(results, datasets["W2"], (75,), PRIMARY_SEEDS)[0]
        print(f"**{name} scored {mean:.2%} ({delta:+.2f} pp)**, with paired item 95% CI "
              f"[{item[0]:+.2f}, {item[1]:+.2f}] pp and paired SFT-seed 95% CI [{seed[0]:+.2f}, {seed[1]:+.2f}] pp.")
    print()
    print("W18, like W17, compares against the historical W2 pretraining lineage only. W22 measured "
          "W2-recipe rebuild gaps of 6.9 to 9.3 pp below historical W2 at tail 75. The W18 gaps therefore "
          "combine potential selection effects with base-lineage and execution variation. The contemporaneous "
          "20/40/40 controls of W21, W24, W29 and W31 will provide the fair reference. "
          "[W22 variance audit](../variance-audit/RESULTS.md)")
    print()
    print("Both arms use the original d14 architecture, 4,737 pretraining updates, warmdown 0.25, "
          "20% FineWeb and 40% FineMath. A uses a 40% selected CodeParrot share. B uses 20% selected "
          "CodeParrot and 20% CodeParrot with overlap and held-out exclusions. All weights are nominal "
          "token shares measured by the data loader before packing. Both CodeParrot builds use the same "
          "eight catalog shards as W2 and the standard course pipeline.")
    print()
    maximum = max(receipt["budget"]["total_flops"] for arm in datasets.values() for receipt, *_ in arm.values())
    assert maximum <= BUDGET
    print(f"Scratch root `{root}`. Pretraining uses {plan['pretrain_flops']:.16g} FLOPs. "
          f"The parent and tail follow the historical W10b runner. All {sum(len(arm) for arm in datasets.values())} "
          f"evaluation ledgers passed the strict {BUDGET:.1e} limit. The measured maximum was {maximum:.16g} FLOPs.")
    print()
    for path in sorted(root.glob("*job-id*")):
        print(f"- {path.name} `{path.read_text().strip()}`")
    print("- W2 seeds 3 and 4 supplied by W17 Kuma job `5234981`.")
    print("- Jed corpus build `42609903` followed a spill-file audit that found two rows changed by stale buffered "
          "reads across shards. The successful build supplied the eight registered shards as one stream through "
          "the existing course pipeline. Jed job `42614355` first audited the W2 predictions.")
    print("\n[Scheduler receipts](evidence/scheduler.psv) · [Selection receipt](evidence/selection.json) · "
          "[Corpus audit](evidence/capacity.json) · [Compute preflight](evidence/preflight.json)")
    print()
    print("## Final-corpus audit")
    print()
    print(f"The CPU scan covered {selection['counts']['raw_rows']:,} raw rows. It flagged "
          f"{selection['counts']['overlapping_rows']:,} rows sharing a 13-gram, including "
          f"{selection['counts']['overlapping_rows_at_threshold']:,} above the selection threshold.")
    print()
    print("| Reference | Items | Distinct 13-grams | Raw matching rows |")
    print("|---|---:|---:|---:|")
    for suite, count in selection["references"].items():
        print(f"| {suite} | {count['items']:,} | {count['unique_13grams']:,} | "
              f"{selection['overlap_rows_by_suite'][suite]:,} |")
    print()
    print("Matching rows can appear in more than one reference column. Both final corpus splits were "
          "checked against the exclusion digests and the course-normalized held-out identities, "
          "with zero matches. The course validation filter "
          "also ran with its unchanged short-question fallback.")
    print()
    print("| CodeParrot source | Split | Documents | BPE tokens | BPE tokens with BOS | Sum with per-document cap at 1,025 |")
    print("|---|---|---:|---:|---:|---:|")
    for source, entry in capacity.items():
        for split, volume in entry["splits"].items():
            print(f"| {source} | {split} | {volume['documents']:,} | {volume['bpe_tokens']:,} | "
                  f"{volume['bpe_tokens_with_bos']:,} | {volume['capped_positions_at_1025']:,} |")
    print()
    print("The selector retained entire source documents. The 20 lowest training-document SHA-256 "
          "digests identify the samples, with score, line count, token count and an excerpt "
          "in [samples.json](evidence/samples.json).")
    print()
    print("| Arm | CodeParrot stream | Final epoch cursor | Prepacking BPE tokens with BOS |")
    print("|---|---|---:|---:|")
    for name in datasets:
        metadata = (W2_BASE / "meta_004737.json") if name == "W2" else (root / name / "base.json")
        data_state = read(metadata)["dataloader_state_dict"]
        for source, state in data_state["sources"].items():
            if source.startswith("codeparrot"):
                print(f"| {name} | {source} | {state['epoch']} | {data_state['tokens'][source]:,} |")
    print()
    print("Epoch counters start at one and advance when a source wraps. The cursors and token totals "
          "come from the rank-0 saved dataloader state and include prefetch. Packed training positions "
          "include the effects of cropping. The selected files retain a much larger fraction of "
          "their tokens under the per-document cap, so the same nominal CodeParrot weight can "
          "produce a different effective share of packed training positions.")
    print()
    print("## Official validation")
    print()
    print("| Arm | Endpoint | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
          "Arithmetic items using calculator / 200 | Total arithmetic calculator calls |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, results in datasets.items():
        for endpoint, tails in ENDPOINTS.items():
            rows = [results[seed, tail] for seed in PRIMARY_SEEDS for tail in tails]
            scores = run_stats([(receipt, groups) for receipt, groups, _, _ in rows])
            metrics = " | ".join(f"{value:.2f}%" for value in (scores["mean_pct"], *scores["means"].values()))
            means = np.asarray([row[2:] for row in rows]).mean(axis=0)
            print(f"| {name} | {endpoint} | {metrics} | {means[0]:.2f} | {means[1]:.2f} |")
    print()
    print("### Validation-selected peaks over the measured tails")
    print()
    print("| Arm | Best tail by three-seed mean | Mean official | Best individual primary-cohort evaluation |")
    print("|---|---:|---:|---|")
    for name, results in datasets.items():
        means = {tail: np.mean([results[seed, tail][0]["summary"]["final_score"] for seed in PRIMARY_SEEDS])
                 for tail in TAILS}
        best = max(means, key=means.__getitem__)
        score, seed, tail = max((results[seed, tail][0]["summary"]["final_score"], seed, tail)
                                for seed in PRIMARY_SEEDS for tail in TAILS)
        print(f"| {name} | {best} | {means[best]:.2%} | {score:.2%} (seed {seed}, tail {tail}) |")
    for title, seeds in (("Individual evaluations for seeds 1, 2 and 42", PRIMARY_SEEDS),
                         ("Additional SFT seeds 3 and 4", EXTRA_SEEDS)):
        print(f"\n### {title}\n")
        print("| Arm | SFT seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
              "Arithmetic items using calculator | Calls | Total FLOPs |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, results in datasets.items():
            for (seed, tail), (receipt, _, called, total) in results.items():
                if seed not in seeds:
                    continue
                stats = receipt["summary"]
                rates = [stats["final_score"], *(stats["subsets"][key]["accuracy"] for key in SUBSETS)]
                metrics = " | ".join(f"{100 * value:.2f}%" for value in rates)
                print(f"| {name} | {seed} | {tail} | {metrics} | {called} | {total} | "
                      f"{receipt['budget']['total_flops']:.16g} |")
    print()
    print("## Paired effects against W2")
    print()
    print("The item interval uses 20,000 stratified paired draws with each resampled ID shared across "
          "all seed pairs. The SFT-seed interval uses the three paired per-seed changes and "
          "a t interval with two degrees of freedom. Both intervals condition on the base checkpoints.")
    print()
    print("| Arm | Endpoint | Metric | Δ (pp) | Item 95% CI (pp) | SFT-seed 95% CI (pp) |")
    print("|---|---|---|---:|---|---|")
    for name, results in datasets.items():
        if name == "W2":
            continue
        for endpoint, tails in ENDPOINTS.items():
            effects = paired(results, datasets["W2"], tails, PRIMARY_SEEDS)
            for label, change, item, seed in effects:
                print(f"| {name} | {endpoint} | {label} | {change:+.2f} | "
                      f"[{item[0]:+.2f}, {item[1]:+.2f}] | [{seed[0]:+.2f}, {seed[1]:+.2f}] |")
    print()
    if {"A-s42", "B-s42"} <= datasets.keys():
        _, delta, item, seed = paired(datasets["B-s42"], datasets["A-s42"], (75,), PRIMARY_SEEDS)[0]
        print(f"Within W18, B minus A at tail 75 was {delta:+.2f} pp (paired item 95% CI "
              f"[{item[0]:+.2f}, {item[1]:+.2f}], paired SFT-seed 95% CI [{seed[0]:+.2f}, {seed[1]:+.2f}]).\n")
    print("### Original five-seed, three-tail replication gate\n")
    print("The launch gate required at least +3 pp over historical W2 and a positive lower item-interval bound. "
          "This sensitivity endpoint pools 15 evaluations per arm and retains the original gate definition.\n")
    print("| Arm | Mean official | Δ vs historical W2 (pp) | Item 95% CI (pp) | SFT-seed 95% CI (pp) | Gate |")
    print("|---|---:|---:|---|---|---|")
    for name, results in datasets.items():
        mean = np.mean([receipt["summary"]["final_score"] for receipt, *_ in results.values()])
        if name == "W2":
            print(f"| {name} | {mean:.2%} | — | — | — | — |")
            continue
        _, change, item, seed = paired(results, datasets["W2"], TAILS)[0]
        gate = "Met" if change >= 3 and item[0] > 0 else "Below threshold"
        print(f"| {name} | {mean:.2%} | {change:+.2f} | [{item[0]:+.2f}, {item[1]:+.2f}] | "
              f"[{seed[0]:+.2f}, {seed[1]:+.2f}] | {gate} |")
    print()
    print("## Common held-out base BPB")
    print()
    print("| Arm | FineWeb | FineMath | CodeParrot |")
    print("|---|---:|---:|---:|")
    signatures = {}
    for name in datasets:
        out = CHECK / "w2-d14" if name == "W2" else root / name
        receipt = read(out / "bpb.json")
        assert receipt["positions_per_source"] == 10_485_760
        domains = []
        for source in PROXY_SOURCES:
            row = receipt["sources"][source]
            assert row["fingerprint"] == plan["pretrain"][source]
            signature = (row["ordered_token_digests_by_rank"], row["bytes_by_global_batch"])
            assert signatures.setdefault(source, signature) == signature
            domains.append(f"{row['bpb']:.6f}")
        print(f"| {name} | " + " | ".join(domains) + " |")
    if (root / "mbpp-errors.json").is_file():
        mbpp_breakdown(root, datasets)
        print("\n[MBPP error receipt](evidence/mbpp-errors.json)\n")
    else:
        print("\n## MBPP Easy error classes\n")
        print("The Jed diagnostic for W18 error classes is pending. Official MBPP Easy pass rates "
              "appear in the validation tables. [Jed diagnostic receipt](evidence/jed-errors.psv) · "
              "[Historical W2 error audit](evidence/w2-mbpp-errors.json)\n")
    print(f"## Reproduction\n\n```bash\nssh kuma 'bash {root}/runner/collect.sh'\n```\n"
          "\nThe study README records how to rebuild the Jed diagnostic receipt.")


def main(root, control, arms, gate):
    plan = read(root / "preflight.json")
    config = read(FINAL / "results/t-s1-100.json")["config"]
    datasets = {"W2": measured_runs(plan, config, (FINAL,) * 3 + (control,) * 2, "d14")}
    for arm in arms:
        checkpoint = base(root, arm)
        assert checkpoint == read(root / arm / "base.json")
        assert checkpoint["compute_ledger"]["train_flops"] <= BUDGET
        datasets[arm] = measured_runs(plan, config, (root / arm,) * len(SEEDS), arm)
    if gate:
        decision = {}
        for arm in arms:
            _, mean, item_ci, seed_ci = paired(datasets[arm], datasets["W2"], TAILS)[0]
            decision[arm] = {"effect_pp": mean, "item_ci_pp": item_ci.tolist(), "seed_ci_pp": list(seed_ci),
                             "promising": bool(mean >= 3 and item_ci[0] > 0)}
        print(json.dumps(decision, indent=2))
    else:
        detailed_report(root, datasets, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--control", type=Path, default=W17_CONTROL)
    parser.add_argument("--arms", nargs="+", default=["A-s42", "B-s42"])
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    main(args.root, args.control, args.arms, args.gate)
