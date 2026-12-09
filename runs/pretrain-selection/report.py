"""Verify paired official predictions and render the W10 evidence report."""

from pathlib import Path
import sys

from verify import ARMS, COMBO, SEEDS, read, tail


PROXIES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
STEPS = (75, 100)


def collect(root, shared):
    sys.path.insert(0, str(shared))
    from combo_reference import SUBSETS, compare, evaluation, run_stats

    plan = read(root / "preflight.json")
    capacity = read(root / "capacity.json")
    selection = read(root / "selection/selection.json")
    references = {}
    w2_runs = {}
    runs = {}
    job = (root / "sft-job-id").read_text().strip()
    scores = []
    baseline_bpb = read(root / "fineweb-reference-bpb.json")
    proxies = {"FineWeb-only reference": baseline_bpb}
    for arm in ARMS:
        proxies[arm] = read(root / arm / "bpb.json")
    w2_proxy = root.parent / "cs433-pretrain-mixture-full-b151a71/w2-d12/bpb.json"
    if w2_proxy.is_file():
        proxies["W2 unfiltered 20/40/40 d12"] = read(w2_proxy)
    for label, receipt in proxies.items():
        assert receipt["positions_per_source"] == baseline_bpb["positions_per_source"]
        for source in PROXIES:
            row = receipt["sources"][source]
            assert row["fingerprint"] == plan["pretrain"][source]
            assert row["ordered_token_digests_by_rank"] == baseline_bpb["sources"][source]["ordered_token_digests_by_rank"], label

    for step in STEPS:
        references[step] = []
        for seed in SEEDS:
            baseline = COMBO / f"results/B-s{seed}-{step}"
            control = read(baseline.with_suffix(".json"))
            references[step].append(evaluation(baseline.with_suffix(".json"), baseline.with_suffix(".predictions.jsonl"),
                                               control["config"], control["budget"]["total_flops"]))
        for arm in ARMS:
            runs[arm, step] = []
            for seed, (reference, _) in zip(SEEDS, references[step]):
                ledger = tail(root, arm, str(seed), str(step))
                stem = root / arm / f"results/B-s{seed}-{step}"
                result, items = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                           reference["config"], ledger["train_flops"])
                assert result["model"] == f"sft:B-s{seed}:{step}"
                assert result["budget"]["data_flops"] == capacity[arm]["data_flops"]
                assert result["budget"]["rl_flops"] == 0.0
                runs[arm, step].append((result, items))
                scores.append((arm, step, seed, result, items, ledger))

    w2_result = root.parent / "cs433-base-selection-9796ab9/d12/results"
    if (w2_result / "verified.json").is_file():
        verified = read(w2_result / "verified.json")
        for step in STEPS:
            w2_runs[step] = []
            for seed, (reference, _) in zip(SEEDS, references[step]):
                label = f"B-s{seed}-{step}"
                stem = w2_result / label
                row = verified["rows"][label]
                assert row["parent_step"] == 1742
                base_stage = row["ledger"]["stages"][0]
                assert base_stage["data"]["pretrain"] == {source: plan["pretrain"][source] for source in PROXIES}
                assert base_stage["mixture"] == {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
                w2_runs[step].append(evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                               reference["config"], row["ledger"]["train_flops"]))

    subsets = tuple(SUBSETS)
    print("# W10 FineWeb selection at full pretraining budget\n")
    winner, winner_step = max(runs, key=lambda key: run_stats(runs[key])["mean_pct"])
    winning = runs[winner, winner_step]
    winning_stats = run_stats(winning)
    against_fineweb = compare(winning, references[winner_step])
    print(f"**The {winner} arm reached {winning_stats['mean_pct']:.2f}% mean official validation at tail update "
          f"{winner_step}**, {against_fineweb['mean_pp']:+.2f} percentage points versus the FineWeb-only reference. "
          f"The three lineages each spent {winning[0][0]['budget']['total_flops']:.16g} training FLOPs. "
          "The detailed tables show both tail checkpoints for all seeds.\n")
    print(f"Jed preparation `{(root / 'prep-job-id').read_text().strip()}`, Kuma pretraining "
          f"`{(root / 'train-job-id').read_text().strip()}` and Combo B `{job}`. Both arms use 6,977 d12 updates, "
          "20% selected FineWeb, 40% W2 FineMath and 40% W2 CodeParrot. Both rank the same ten candidate shards "
          "and select the top quarter of unique eligible documents. The loader's consumed source positions depend on packing.\n")
    print("The rule scores English confidence, length, math and code markers and excessive digit and symbol density. "
          "The hashed unigram/bigram logistic scorer starts at zero and trains on 16,000 FineWeb negatives and "
          "8,000 positives each from FineMath and CodeParrot. All labeled samples come from the first already-built "
          "training Parquet in their respective source. Three seeded SGD epochs use only these catalog texts. "
          "Both scorers rank whole documents and break ties by SHA-256. The course pipeline builds the selected sources.\n")
    print("## Selection and decontamination\n")
    print("| Arm | Raw rows | Selected unique docs | Exact duplicates removed | Course decontamination removals | Train docs | Held-out docs | BPE train tokens with BOS | Capacity capped at 1,025 | Data FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        info = capacity[arm]
        counts = info["counts"]
        print(f"| {arm} | {counts['raw']:,} | {selection['unique_kept_per_arm']:,} | {counts['duplicates']:,} | "
              f"{counts['contaminated']:,} | {counts['train']:,} | {counts['val']:,} | {info['bpe_tokens_with_bos']:,} | "
              f"{info['capped_positions_at_1025']:,} | {info['data_flops']:.8g} |")
    print(f"\nThe selected sets overlap by {selection['selected_overlap_docs']:,} unique documents. The shared "
          f"held-out identity check rejected {sum(item['protected'] for item in selection['inputs']):,} raw rows before scoring. "
          "An exact scan found zero protected identities in either selected training source. The model-based count "
          f"includes {selection['fit']['fit_flops_estimate']:,} estimated fit FLOPs and "
          f"{selection['scoring_flops_estimate']:,} estimated sparse scoring FLOPs.\n")

    print("## Held-out base loss\n")
    print("| Base | FineWeb BPB | FineMath BPB | CodeParrot BPB |")
    print("|---|---:|---:|---:|")
    for name, receipt in proxies.items():
        print(f"| {name} | " + " | ".join(f"{receipt['sources'][domain]['bpb']:.6f}" for domain in PROXIES) + " |")
    print(f"\nAll rows use {baseline_bpb['positions_per_source']:,} identically ordered packed positions per source. "
          "Final source counts below are from rank zero before packing.\n")
    print("| Arm | Source | Tokens before packing | Final loader epoch |")
    print("|---|---|---:|---:|")
    for arm in ARMS:
        state = read(root / arm / "base.json")["dataloader_state_dict"]
        for source, tokens in state["tokens"].items():
            print(f"| {arm} | {source} | {tokens:,} | {state['sources'][source]['epoch']} |")

    print("\n## Official validation and training ledger\n")
    print("| Arm | Tail update | Seed | Kuma task | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, step, seed, result, items, ledger in scores:
        task = f"{job}_{ARMS.index(arm) * 3 + SEEDS.index(seed)}"
        counts = " | ".join(f"{sum(items[k].values())}/{len(items[k])}" for k in subsets)
        cost = result["budget"]
        print(f"| {arm} | {step} | {seed} | `{task}` | {100 * result['summary']['final_score']:.4f}% | {counts} | "
              f"{cost['pretrain_flops']:.15g} | {cost['sft_flops']:.15g} | {ledger['train_flops']:.15g} |")
    print("\nThe ledgers contain zero RL FLOPs. The fixed Combo B recipe uses a 1,742-update double-pass parent with "
          "a 2,220-update schedule and a 100-update tail with a 150-update schedule.\n")
    print("| Arm | Tail update | Mean official | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for step in STEPS:
        bundles = {"FineWeb-only reference": references[step], **{a: runs[a, step] for a in ARMS}}
        if step in w2_runs:
            bundles["W2 unfiltered 20/40/40 d12"] = w2_runs[step]
        for arm, bundle in bundles.items():
            row = run_stats(bundle)
            means = " | ".join(f"{row['means'][key]:.2f}%" for key in subsets)
            print(f"| {arm} | {step} | {row['mean_pct']:.2f}% | {row['seed_sd_pp']:.2f} | {means} |")

    print("\n## Paired score differences\n")
    print("| Comparison | Tail update | Mean (pp) | Seed differences (pp) | Item 95% CI (pp) | SFT seed 95% CI (pp) |")
    print("|---|---:|---:|---|---|---|")
    for step in STEPS:
        contrasts = [(f"{a} vs FineWeb-only reference", runs[a, step], references[step]) for a in ARMS]
        contrasts.append(("model vs rule", runs["model", step], runs["rule", step]))
        if step in w2_runs:
            contrasts.extend((f"{a} vs W2 unfiltered", runs[a, step], w2_runs[step]) for a in ARMS)
        for label, left, right in contrasts:
            stats = compare(left, right)
            seeds = ", ".join(f"{v:+.2f}" for v in stats["seed_deltas_pp"])
            item = ", ".join(f"{v:+.2f}" for v in stats["item_ci_pp"])
            seed_ci = ", ".join(f"{v:+.2f}" for v in stats["seed_ci_pp"])
            print(f"| {label} | {step} | {stats['mean_pp']:+.2f} | {seeds} | [{item}] | [{seed_ci}] |")
    print("\nThe item intervals are paired across matching validation IDs and stratified by subset. The seed intervals "
          "pair three SFT seeds with fixed bases and validation items. There is one pretraining seed per arm. "
          "The FineWeb-only reference also differs in mixture and warmdown. The two W10 arms share these settings. "
          "Comparing selected FineWeb to W2's unfiltered d12 arm also changes the number of candidate source shards.\n")
    if w2_runs:
        print("W2's Combo B wrapper leaves the original parent training order in place at seed 42. W10 follows "
              "the shuffle used by the archived FineWeb-only Combo B parent at that seed. W2 deltas include this "
              "seed-42 SFT order difference.\n")
    if (root / "scheduler.psv").exists():
        print("[Scheduler receipts](evidence/scheduler.psv) · [Selection receipt](evidence/selection/selection.json) · "
              "[Corpus capacity](evidence/capacity.json) · [Compute and provenance](evidence/preflight.json)")


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
