"""Render verified W12 scores and paired differences on the official validation suite."""

from pathlib import Path
import sys

from verify import ARMS, BUDGET, COMBO, SEEDS, base, read, tail


W10 = Path("/scratch/bche/cs433-pretrain-selection-b151a71")
W2_RESULTS = W10.parent / "cs433-base-selection-9796ab9/d12/results"
W2_BPB = W10.parent / "cs433-pretrain-mixture-full-b151a71/w2-d12/bpb.json"
PROXIES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
STEPS = (75, 100)
REFERENCES = {"W10 full rule": W10 / "rule/results", "W2 unfiltered 20/40/40": W2_RESULTS,
              "FineWeb-only reference": COMBO / "results"}


def corpus_table(root):
    selection = read(root / "selection/selection.json")
    capacity = read(root / "capacity.json")
    print(f"The same {len(selection['inputs'])} locked FineWeb shards provided {selection['unique_eligible']:,} unique "
          f"eligible documents. Each arm selected {selection['unique_kept_per_arm']:,} documents. The selector replayed "
          f"the full rule's original membership SHA-256 before producing the ablations. Random uses PCG64 seed "
          f"{selection['random_seed']} and sampling without replacement. The three arms each report zero data FLOPs.\n")
    print("Arithmetic expressions allow spaces or tabs around the operator and equals sign. The operator set is `+ - * / x`. "
          "The digit fraction is the per-document share of ASCII digits among Unicode characters, averaged over documents. "
          "Both metrics describe entire selected documents before course decontamination and splitting.\n")
    print("| Selection | Arithmetic documents | Arithmetic share | Mean digit fraction | W10 overlap | W10 overlap share |")
    print("|---|---:|---:|---:|---:|---:|")
    for arm, row in {**selection["arms"], "W10 full rule": selection["w10_rule"]}.items():
        print(f"| {arm} | {row['arithmetic_docs']:,} | {row['arithmetic_fraction']:.3%} | "
              f"{row['mean_digit_fraction']:.3%} | {row['w10_rule_overlap_docs']:,} | {row['w10_rule_overlap_fraction']:.3%} |")
    print("\n| Arm | Train docs | Held-out docs | Course duplicates removed | Course decontamination removals | BPE train tokens with BOS |")
    print("|---|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        counts = capacity[arm]["counts"]
        assert capacity[arm]["protected_matches"] == 0
        print(f"| {arm} | {counts['train']:,} | {counts['val']:,} | {counts['duplicates']:,} | "
              f"{counts['contaminated']:,} | {capacity[arm]['bpe_tokens_with_bos']:,} |")
    threshold = selection["arms"]["markers"]["threshold"]
    print(f"\nThe marker-only threshold was {threshold:g}. The selector uses digest order at tied scores. "
          "An exact identity scan found zero shared BPB holdout documents in each training source.")


def proxy_table(root):
    baseline = read(W10 / "fineweb-reference-bpb.json")
    receipts = {arm: read(root / arm / "bpb.json") for arm in ARMS}
    receipts.update({"W10 full rule": read(W10 / "rule/bpb.json"), "W2 unfiltered 20/40/40": read(W2_BPB),
                     "FineWeb-only reference": baseline})
    print(f"\n## Matched held-out base loss\n\nEach BPB uses {baseline['positions_per_source']:,} packed positions. "
          "The source fingerprints and ordered token digests match across all models.\n")
    print("| Base | FineWeb BPB | FineMath BPB | CodeParrot BPB |\n|---|---:|---:|---:|")
    for arm, receipt in receipts.items():
        assert receipt["positions_per_source"] == baseline["positions_per_source"]
        for source in PROXIES:
            for field in ("fingerprint", "ordered_token_digests_by_rank"):
                assert receipt["sources"][source][field] == baseline["sources"][source][field], (arm, source, field)
        print(f"| {arm} | " + " | ".join(f"{receipt['sources'][source]['bpb']:.6f}" for source in PROXIES) + " |")


def official_tables(root):
    sys.path.insert(0, str(root / "shared"))
    from combo_reference import SUBSETS, compare, evaluation, run_stats

    job = (root / "sft-job-id").read_text().strip()
    expected_config = read(COMBO / "results/B-s1-100.json")["config"]
    runs = {}
    print("\n## Official validation and training ledger\n")
    print("| Arm | Tail update | Seed | Kuma task | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for step in STEPS:
        for arm, directory in {**{arm: root / arm / "results" for arm in ARMS}, **REFERENCES}.items():
            bundle = runs[arm, step] = []
            for seed in SEEDS:
                stem = directory / f"B-s{seed}-{step}"
                receipt = read(stem.with_suffix(".json"))
                total = receipt["budget"]["total_flops"]
                if arm in ARMS:
                    ledger = tail(root, arm, str(seed), step)
                    total = ledger["train_flops"]
                result, items = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"), expected_config, total)
                bundle.append((result, items))
                if arm in ARMS:
                    task = f"{job}_{ARMS.index(arm) * len(SEEDS) + SEEDS.index(seed)}"
                    log = (root / f"logs/sft-{task}.log").read_text()
                    assert f"Training mixture seed {seed};" in log and f"SFT seed: {seed};" in log
                    assert result["model"] == f"sft:B-s{seed}:{step}"
                    cost = result["budget"]
                    assert cost["rl_flops"] == cost["data_flops"] == 0
                    subset_counts = " | ".join(f"{sum(items[key].values())}/{SUBSETS[key]}" for key in SUBSETS)
                    print(f"| {arm} | {step} | {seed} | `{task}` | {result['summary']['final_score']:.4%} | "
                          f"{subset_counts} | {cost['pretrain_flops']:.15g} | {cost['sft_flops']:.15g} | {total:.15g} |")
    print("\n| Selection | Tail update | Mean official | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for (arm, step), bundle in runs.items():
        stats = run_stats(bundle)
        means = " | ".join(f"{stats['means'][key]:.2f}%" for key in SUBSETS)
        print(f"| {arm} | {step} | {stats['mean_pct']:.2f}% | {stats['seed_sd_pp']:.2f} | {means} |")

    print("\n## Validation-selected peaks\n")
    print("| Selection | Best measured tail by three-seed mean | Mean official | Best individual evaluation |")
    print("|---|---:|---:|---|")
    for arm in (*ARMS, *REFERENCES):
        best_step = max(STEPS, key=lambda step: run_stats(runs[arm, step])["mean_pct"])
        best_mean = run_stats(runs[arm, best_step])["mean_pct"]
        score, seed, step = max((receipt["summary"]["final_score"], seed, step)
                                for step in STEPS for seed, (receipt, _) in zip(SEEDS, runs[arm, step]))
        print(f"| {arm} | {best_step} | {best_mean:.2f}% | {score:.2%} (seed {seed}, tail {step}) |")

    print("\n## Paired score differences\n")
    print("| Comparison | Tail update | Mean (pp) | Seed differences (pp) | Item 95% CI (pp) | SFT seed 95% CI (pp) |")
    print("|---|---:|---:|---|---|---|")
    contrasts = [(arm, ref) for arm in ARMS for ref in REFERENCES]
    contrasts += [("markers", "random"), ("quality", "random"), ("markers", "quality"), ("W10 full rule", "random")]
    for step in STEPS:
        for arm, ref in contrasts:
            row = compare(runs[arm, step], runs[ref, step])
            formatted = {field: ", ".join(f"{value:+.2f}" for value in row[field])
                         for field in ("seed_deltas_pp", "item_ci_pp", "seed_ci_pp")}
            print(f"| {arm} vs {ref} | {step} | {row['mean_pp']:+.2f} | {formatted['seed_deltas_pp']} | "
                  f"[{formatted['item_ci_pp']}] | [{formatted['seed_ci_pp']}] |")
    print("\nItem intervals resample matching validation IDs within each subset. Seed intervals pair the three SFT seeds "
          "with fixed bases and validation items. Each selection has one pretraining seed. W2 originally used four "
          "FineWeb shards and its Combo B wrapper used a different parent training order for SFT seed 42. The FineWeb-only "
          "reference differs in mixture and warmdown. The W12 arms and W10 full rule share the candidate pool, "
          "mixture weights, warmdown and SFT wrapper.")


def main(root):
    for arm in ARMS:
        checkpoint = base(root, arm)
        assert checkpoint == read(root / arm / "base.json")
        assert checkpoint["compute_ledger"]["train_flops"] <= BUDGET
    print("# W12 FineWeb selection ablation\n")
    groups = {**{arm: root / arm / "results" for arm in ARMS}, "W10 full rule": REFERENCES["W10 full rule"]}
    scores = {}
    for arm, directory in groups.items():
        for step in STEPS:
            scores[arm, step] = sum(read(directory / f"B-s{seed}-{step}.json")["summary"]["final_score"]
                                    for seed in SEEDS) / len(SEEDS)
    print(f"**The seeded random quarter led both ablations at the primary tail-75 endpoint.** "
          f"The official means over SFT seeds 1, 2 and 42 were **{scores['random', 75]:.2%}** for random, "
          f"**{scores['quality', 75]:.2%}** for quality only and **{scores['markers', 75]:.2%}** for markers only. "
          f"The archived W10 full rule on the same candidate pool scored **{scores['W10 full rule', 75]:.2%}**. "
          "Both ablations trailed random on each seed. Both paired item and seed intervals exclude zero for those contrasts, "
          "and both intervals include zero for W10 versus random.\n")
    print(f"At tail 100, the means were {scores['random', 100]:.2%} for random, "
          f"{scores['quality', 100]:.2%} for quality only, {scores['markers', 100]:.2%} for markers only "
          f"and {scores['W10 full rule', 100]:.2%} for the full rule. The full-rule comparison changes direction "
          "between the two measured tails. Each arm has one pretrained base and these are all three SFT seeds.\n")
    prep, train, sft = ((root / f"{stage}-job-id").read_text().strip() for stage in ("prep", "train", "sft"))
    print(f"Jed corpus `{prep}`, Kuma pretraining `{train}`, Kuma Combo B `{sft}`. All arms run 6,977 d12 updates "
          "at 524,288 positions per update, warmdown 0.25 and a 20/40/40 selected FineWeb/FineMath/CodeParrot mixture. "
          "Combo B uses the W10 double-pass parent and tail wrapper with seeds 1, 2 and 42.\n")
    print(f"Scratch root `{root}`. All 18 new evaluated lineages passed the strict 3e18 FLOP ledger check.\n")
    print("## FineWeb selection and corpus audit\n")
    corpus_table(root)
    proxy_table(root)
    official_tables(root)
    print("\n[Scheduler receipts](evidence/scheduler.psv) · [Jed receipt](evidence/jed.psv) · "
          "[Selection receipt](evidence/selection/selection.json) · [Compute and provenance](evidence/preflight.json)")
    print(f"\n## Reproduction\n\n```bash\nssh kuma 'bash {root}/runner/collect.sh'\n```\n"
          f"\nThe collector writes `{root}/RESULTS.md` and `compact-evidence.tar.gz`.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
