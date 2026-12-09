"""Verify the four matched d14 lineages and report paired selection effects."""

import argparse
from pathlib import Path

import numpy as np

from check_verify import FINAL, PARENT, PARENT_CAP, STEPS, TAIL, W2_BASE, verify_sft
from combo_reference import SEEDS, SUBSETS, evaluation, read, run_stats
from verify import ARMS, CHECK, SELECTED, SELECTION_FINGERPRINT


TAIL_STEPS = (50, 75, 100)
INIT_SEEDS = ("42", "123")
PROXY_SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")


def results(out, base_meta, tag, plan, config):
    checkpoints = out / "nanochat/chatsft_checkpoints"
    by_step = {step: [] for step in TAIL_STEPS}
    for seed in SEEDS:
        parent_name = f"double-s{seed}"
        parent = read(checkpoints / parent_name / f"meta_{PARENT_CAP:06}.json")
        assert parent["step"] == PARENT_CAP
        ledger = verify_sft(parent, base_meta["compute_ledger"], plan, PARENT, plan["sft"],
                            f"base:{tag}:{STEPS}", 2220, PARENT_CAP, 0.8)
        for step in TAIL_STEPS:
            tail_name = f"t-s{seed}"
            meta = read(checkpoints / tail_name / f"meta_{step:06}.json")
            assert meta["step"] == step
            tail = verify_sft(meta, ledger, plan, TAIL, plan["tail_data"],
                              f"sft:{parent_name}:{PARENT_CAP}", 150, 100, 0.4)
            rates = meta["user_config"]
            assert [rates[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            stem = out / "results" / f"{tail_name}-{step}"
            receipt, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                         config, tail["train_flops"])
            assert receipt["model"] == f"sft:{tail_name}:{step}"
            for key, stage_name in (("pretrain_flops", "base_train"), ("sft_flops", "sft"), ("rl_flops", "rl")):
                assert receipt["budget"][key] == sum(stage["flops"] for stage in tail["stages"] if stage["stage"] == stage_name)
            assert receipt["budget"]["data_flops"] == 0
            by_step[step].append((receipt, groups))
    return by_step


def paired(arms):
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    seed_effect = np.zeros((len(arms), len(SEEDS)))
    subset_effect = []
    pairs = seed_effect.size
    support = np.arange(-pairs, pairs + 1)
    for subset, size in SUBSETS.items():
        ids = sorted(arms[0][0][0][1][subset])
        assert len(ids) == size
        values = []
        for left, right in arms:
            assert len(left) == len(right) == len(SEEDS)
            for (_, a), (_, b) in zip(left, right):
                assert a[subset].keys() == b[subset].keys() == set(ids)
                values.append([a[subset][key] - b[subset][key] for key in ids])
        values = np.array(values).reshape(*seed_effect.shape, size)
        seed_effect += 25 * values.mean(axis=-1)
        subset_effect.append(100 * values.mean())
        totals = values.sum(axis=(0, 1))
        weights = [(totals == count).mean() for count in support]
        draws += 25 * (rng.multinomial(size, weights, size=len(draws)) @ support) / (pairs * size)
    return seed_effect, np.quantile(draws, [0.025, 0.975]), subset_effect


def interval(values, critical):
    center = values.mean()
    distance = critical * values.std(ddof=1) / np.sqrt(len(values))
    return (center - distance, center + distance)


def formatted_interval(values):
    return f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def report(root, refs_only):
    plan = read(root / "preflight.json")
    config = read(FINAL / "results/t-s1-100.json")["config"]
    reference_out = {"42": FINAL, "123": CHECK / "mixed-s123"}
    reference_base = {"42": read(W2_BASE / "meta_004737.json"), "123": read(reference_out["123"] / "base.json")}
    controls = {}
    for seed, base in reference_base.items():
        assert base["compute_ledger"]["stages"][0]["data"]["pretrain"] == plan["pretrain"]
        assert base["compute_ledger"]["stages"][0]["mixture"] == dict(zip(PROXY_SOURCES, (0.2, 0.4, 0.4)))
        assert base["user_config"].get("init_seed", 42) == int(seed)
        controls[seed] = results(reference_out[seed], base, {"42": "d14", "123": "mixed-s123"}[seed], plan, config)
    if refs_only:
        for seed in INIT_SEEDS:
            for step in TAIL_STEPS:
                print(seed, step, run_stats(controls[seed][step])["mean_pct"])
        return

    selected = {seed: results(root / arm, read(root / arm / "base.json"), arm, plan, config) for arm, seed in ARMS.items()}
    print("# W10b Rule-selected FineWeb at d14\n")
    print(f"Kuma pretraining array `{(root / 'train-job-id').read_text().strip()}` and SFT array "
          f"`{(root / 'sft-job-id').read_text().strip()}` completed two initialization seeds and all six SFT seeds. "
          "Pretraining uses 4,737 updates of 524,288 positions, warmdown 0.25 and the original 20/40/40 mixture "
          "with the FineWeb source replaced by the exact W10 rule build. SFT uses a 1,416-update double-pass parent "
          "and the `gsm8k:16,mbpp:8,tinygsm:0.125` tail with initial LR fraction 0.4.\n")
    print("| Tail update | Rule mean | Matched unfiltered mean | Difference (pp) |")
    print("|---|---:|---:|---:|")
    for step in TAIL_STEPS:
        left = run_stats([run for seed in INIT_SEEDS for run in selected[seed][step]])["mean_pct"]
        right = run_stats([run for seed in INIT_SEEDS for run in controls[seed][step]])["mean_pct"]
        print(f"| {step} | {left:.2f}% | {right:.2f}% | {left - right:+.2f} |")

    print("\n## Official scores by initialization and SFT seed\n")
    print("| Source | Init seed | Tail update | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, dataset in (("Rule", selected), ("Unfiltered", controls)):
        for seed, checkpoints in dataset.items():
            for step, runs in checkpoints.items():
                for sft_seed, (receipt, _) in zip((*SEEDS, "Mean"), (*runs, (None, None))):
                    if receipt is None:
                        stat = run_stats(runs)
                        score, subsets = stat["mean_pct"], stat["means"]
                        budget = runs[0][0]["budget"]
                    else:
                        summary = receipt["summary"]
                        score = 100 * summary["final_score"]
                        subsets = {key: 100 * val["accuracy"] for key, val in summary["subsets"].items()}
                        budget = receipt["budget"]
                    accuracies = " | ".join(f"{subsets[key]:.2f}%" for key in SUBSETS)
                    flops = " | ".join(f"{budget[key]:.16g}" for key in ("pretrain_flops", "sft_flops", "total_flops"))
                    print(f"| {label} | {seed} | {step} | {sft_seed} | {score:.4f}% | {accuracies} | {flops} |")

    print("\n## Paired rule-minus-unfiltered effects\n")
    print("The stratified item bootstrap uses 20,000 draws and shares resampled IDs across all paired checkpoints. "
          "The SFT-seed interval pairs the three SFT seeds, averaging both initialization pairs within each SFT seed "
          "for the pooled row. The initialization-seed interval treats the two initialization pairs as the units "
          "and uses a paired t interval with one degree of freedom. All effects are in percentage points.\n")
    print("| Init seeds | Tail update | Effect | Item 95% CI | SFT-seed 95% CI | Init-seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |")
    print("|---|---:|---:|---|---|---|---:|---:|---:|---:|")
    for step in TAIL_STEPS:
        for label, seeds in [(seed, (seed,)) for seed in INIT_SEEDS] + [("Both", INIT_SEEDS)]:
            changes, item_ci, subsets = paired([(selected[seed][step], controls[seed][step]) for seed in seeds])
            sft_ci = formatted_interval(interval(changes.mean(axis=0), 4.302652729696142))
            init_ci = formatted_interval(interval(changes.mean(axis=1), 12.706204736432095)) if len(seeds) == 2 else "—"
            deltas = " | ".join(f"{value:+.2f}" for value in subsets)
            print(f"| {label} | {step} | {changes.mean():+.2f} | {formatted_interval(item_ci)} | {sft_ci} | {init_ci} | {deltas} |")
    print("\nThe W10 candidate pool spans ten catalog shards. The unfiltered reference spans four. The comparison "
          "estimates the impact of deploying the existing rule-selected source with its broader candidate coverage.\n")

    print("## Matched held-out pretraining loss\n")
    print("Each domain uses 10,485,760 ordered positions. Ordered input and target digests and per-batch byte counts match across the four bases.\n")
    print("| Source | Init seed | FineWeb BPB | FineMath BPB | CodeParrot BPB |")
    print("|---|---:|---:|---:|---:|")
    proxies = {("Unfiltered", "42"): CHECK / "w2-d14/bpb.json", ("Unfiltered", "123"): CHECK / "mixed-s123/bpb.json",
               **{("Rule", seed): root / arm / "bpb.json" for arm, seed in ARMS.items()}}
    signatures = {}
    for (label, seed), path in proxies.items():
        receipt = read(path)
        assert receipt["positions_per_source"] == 10_485_760 and receipt["step"] == STEPS
        rows = [receipt["sources"][name] for name in PROXY_SOURCES]
        for source, row in zip(PROXY_SOURCES, rows):
            assert row["fingerprint"] == plan["pretrain"][source]
            signature = (row["ordered_token_digests_by_rank"], row["bytes_by_global_batch"])
            assert signatures.setdefault(source, signature) == signature
        print(f"| {label} | {seed} | " + " | ".join(f'{row["bpb"]:.6f}' for row in rows) + " |")

    audit = read(root / "audit/contamination.json")
    replay = read(root / "audit/rule-replay.json")
    assert audit["fingerprint"] == plan["selected"][SELECTED] == SELECTION_FINGERPRINT
    assert audit["validation_items"] == 638 and audit["suite_sha256"] == plan["validation"]
    print("\n## Reproducibility and validation overlap\n")
    print(f"The catalog replay reproduced all {replay['selected']:,} membership keys. "
          f"SHA-256 of the sorted binary key file was `{replay['membership_sha256']}`. "
          "The audit matched the new file byte-for-byte against the original W10 key file. [Rebuild command](REPRODUCE.md)\n")
    print("| Selected corpus split | Documents scanned | Documents sharing a 13-gram with any validation prompt |")
    print("|---|---:|---:|")
    for split, counts in audit["splits"].items():
        print(f"| {split} | {counts['documents_scanned']:,} | {counts['matching_documents']:,} |")
    eligible = sum(audit["items_with_13_words_by_subset"].values())
    print(f"\nThe audit indexed {audit['unique_validation_13grams']:,} distinct 13-grams from 638 validation items, "
          f"of which {eligible} had at least 13 words under the course normalization. "
          f"The recorded course preprocessing removed {audit['course_removed']:,} documents. "
          "[Audit and scheduler receipts](evidence/)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    report(args.root, args.references_only)
