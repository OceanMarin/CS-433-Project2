"""Validate W17 official receipts and compute paired item and SFT-seed intervals."""

from pathlib import Path
import sys

import numpy as np

from check_verify import FINAL, PARENT, PARENT_CAP, STEPS, TAIL, W2_BASE, read, verify_sft
from combo_reference import SUBSETS, evaluation


SEEDS = (1, 2, 42, 3, 4)
TAILS = (50, 75, 100)
PROXY = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
W2_BPB = Path("/scratch/bche/cs433-pretrain-d14-check-e7eaaba/w2-d14/bpb.json")


def pool_table(root):
    selection = read(root / "selection/selection.json")
    audit = read(root / "selection/audit.json")
    positive = selection["unique_positive_pre_pipeline"]["union"]
    print(f"The {len(selection['inputs'])}-shard candidate pool contains {positive['documents']:,} distinct "
          f"arithmetic-positive documents with {positive['bpe_tokens']:,} BPE tokens before the course pipeline. "
          f"The independent audit indexed {audit['validation_13grams']:,} normalized 13-grams from the "
          f"{audit['validation_items']}-item validation suite.\n")
    print("| Selected source | Train documents | BPE tokens | Positive-document BPE tokens | Train/val 13-gram matches |")
    print("|---|---:|---:|---:|---:|")
    for name, source in audit["sources"].items():
        train, val = (source["splits"][split] for split in ("train", "val"))
        values = [f'{train[key]:,}' for key in ("documents", "bpe_tokens", "positive_bpe_tokens")]
        matches = f'{train.get("overlap_documents", 0)}/{val.get("overlap_documents", 0)}'
        print("| " + " | ".join([name, *values, matches]) + " |")

    print("\nShares below use the entire selected training split. Pattern categories can overlap.\n")
    print("| Selected source | Pattern | Documents | BPE tokens in matching documents |")
    print("|---|---|---:|---:|")
    categories = {
        "verbalized_operation": "Operation cue next to a verified equation",
        "signed_result": "Explicit signed result",
        "negative_subtraction": "Subtraction with a negative result",
        "parenthesized_multistep": "Verified parenthesized multi-step expression",
        "worked": "Worked-solution cue",
        "price": "Price cue",
        "sum_table": "Verified sum table",
    }
    for name, source in audit["sources"].items():
        train = source["splits"]["train"]
        for category, label in categories.items():
            documents = train.get(f"documents_{category}", 0) / train["documents"]
            tokens = train.get(f"bpe_tokens_{category}", 0) / train["bpe_tokens"]
            print(f"| {name} | {label} | {documents:.2%} | {tokens:.2%} |")


def load(root, arm, seeds=SEEDS):
    plan = read(root / "preflight.json")
    config = read(FINAL / "results/t-s1-100.json")["config"]
    tag = "d14" if arm == "W2" else arm
    out = root / tag
    base_path = W2_BASE / "meta_004737.json" if arm == "W2" else out / "base.json"
    base = read(base_path)["compute_ledger"]
    results = {}
    for seed in seeds:
        run = FINAL if arm == "W2" and seed in (1, 2, 42) else out
        checkpoints = run / "nanochat/chatsft_checkpoints"
        parent_name = f"double-s{seed}"
        parent = read(checkpoints / parent_name / f"meta_{PARENT_CAP:06}.json")
        assert parent["step"] == PARENT_CAP
        parent_ledger = verify_sft(parent, base, plan, PARENT, plan["sft"], f"base:{tag}:{STEPS}",
                                   2220, PARENT_CAP, 0.8)
        for tail in TAILS:
            name = f"t-s{seed}"
            meta = read(checkpoints / name / f"meta_{tail:06}.json")
            assert meta["step"] == tail
            ledger = verify_sft(meta, parent_ledger, plan, TAIL, plan["tail_data"],
                                f"sft:{parent_name}:{PARENT_CAP}", 150, 100, 0.4)
            rates = meta["user_config"]
            assert [rates[k] for k in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            stem = run / "results" / f"{name}-{tail}"
            result, items = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                       config, ledger["train_flops"])
            assert result["model"] == f"sft:{name}:{tail}"
            assert result["budget"]["data_flops"] == 0
            arithmetic = items["math/arithmetic"]
            observed_calls = read(stem.with_suffix(".calls.json"))
            assert arithmetic.keys() <= observed_calls.keys()
            calls = {item: observed_calls[item] for item in arithmetic}
            counts = {
                "items_with_calls": sum(row["calls"] > 0 for row in calls.values()),
                "calls": sum(row["calls"] for row in calls.values()),
                "returned": sum(row["returned"] for row in calls.values()),
                "correct_with_calls": sum(arithmetic[item] for item, row in calls.items() if row["calls"] > 0),
                "correct_without_calls": sum(arithmetic[item] for item, row in calls.items() if row["calls"] == 0),
            }
            results[seed, tail] = (result["summary"], items, counts)
    return results


def means(results, tails):
    summaries = [summary for (_, tail), (summary, _, _) in results.items() if tail in tails]
    return [100 * np.mean([summary["final_score"] for summary in summaries]),
            *(100 * np.mean([summary["subsets"][name]["accuracy"] for summary in summaries]) for name in SUBSETS)]


def paired(left, right, tails):
    """Use the same item bootstrap draws across all pairs. Average tails within each seed."""
    rng = np.random.default_rng(43317)
    metrics = {}
    overall_draws = np.zeros(20_000)
    overall_seed_change = np.zeros(len(SEEDS))
    for subset, size in SUBSETS.items():
        ids = sorted(right[SEEDS[0], tails[0]][1][subset])
        assert len(ids) == size
        delta = np.empty((len(SEEDS), len(tails), size))
        for i, seed in enumerate(SEEDS):
            for j, tail in enumerate(tails):
                a, b = (side[seed, tail][1][subset] for side in (left, right))
                assert a.keys() == b.keys() == set(ids)
                delta[i, j] = [int(a[item]) - int(b[item]) for item in ids]
        seed_change = 100 * delta.mean(axis=(1, 2))
        per_item = delta.mean(axis=(0, 1))
        draws = 100 * per_item[rng.integers(size, size=(len(overall_draws), size))].mean(axis=1)
        metrics[subset] = paired_intervals(seed_change, draws)
        # The official suite weights its two families equally and each has two subsets.
        overall_seed_change += seed_change / len(SUBSETS)
        overall_draws += draws / len(SUBSETS)
    return {"Official": paired_intervals(overall_seed_change, overall_draws), **metrics}


def paired_intervals(seed_change, draws):
    effect = seed_change.mean()
    margin = 2.7764451051977987 * seed_change.std(ddof=1) / np.sqrt(len(SEEDS))
    return effect, np.quantile(draws, (0.025, 0.975)), (effect - margin, effect + margin)


def table(results):
    print("| Base | SFT seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Items with calls / 200 | Calls | Returns | Correct with calls | Correct without calls |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, dataset in results.items():
        for (seed, tail), (summary, _, calls) in dataset.items():
            metrics = [summary["final_score"], *(summary["subsets"][name]["accuracy"] for name in SUBSETS)]
            print("| " + " | ".join((arm, str(seed), str(tail), *(f"{value * 100:.2f}%" for value in metrics),
                                    *map(str, calls.values()))) + " |")


def bpb(root, arms):
    print("\n## Common held-out bits per byte\n")
    print("Each source uses 10,485,760 positions. The ordered token digests and byte counts must agree with W2.\n")
    print("| Base | FineWeb | FineMath | CodeParrot | Final loader epochs |")
    print("|---|---:|---:|---:|---|")
    reference = read(W2_BPB)
    for arm in ("W2", *arms):
        receipt = reference if arm == "W2" else read(root / arm / "bpb.json")
        assert receipt["positions_per_source"] == reference["positions_per_source"] == 10_485_760
        assert receipt["step"] == reference["step"] == STEPS
        values = []
        for source in PROXY:
            row, expected = receipt["sources"][source], reference["sources"][source]
            for field in ("fingerprint", "bytes_by_global_batch", "ordered_token_digests_by_rank"):
                assert row[field] == expected[field]
            values.append(f'{row["bpb"]:.6f}')
        base = W2_BASE / "meta_004737.json" if arm == "W2" else root / arm / "base.json"
        epochs = read(base)["dataloader_state_dict"]["sources"]
        print("| " + " | ".join((arm, *values, ", ".join(f'{name}={state["epoch"]}' for name, state in epochs.items()))) + " |")


def report(root, arms):
    results = {arm: load(root, arm) for arm in ("W2", *arms)}
    print("## Matched evaluation\n")
    print("The primary endpoint is the mean of all 15 checkpoints. The tail-75 endpoint averages five SFT seeds.\n")
    print("| Base | Endpoint | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for arm, dataset in results.items():
        for label, tails in (("Primary", TAILS), ("Tail 75", (75,))):
            print("| " + " | ".join((arm, label, *(f"{value:.2f}%" for value in means(dataset, tails)))) + " |")
    print("\n## Paired changes in percentage points\n")
    print("The item interval uses 20,000 stratified bootstrap draws over paired validation items. "
          "The SFT-seed interval is a paired t interval over five seed-level differences. "
          "Each primary seed-level difference averages the three tails.\n")
    print("| Base vs W2 | Endpoint | Metric | Change | Item 95% CI | SFT seed 95% CI | Gate |")
    print("|---|---|---|---:|---|---|---|")
    for arm in arms:
        for label, tails in (("Primary", TAILS), ("Tail 75", (75,))):
            changes = paired(results[arm], results["W2"], tails)
            assert np.isclose(changes["Official"][0], means(results[arm], tails)[0] - means(results["W2"], tails)[0])
            for metric, (delta, item_ci, seed_ci) in changes.items():
                gate = "—"
                if metric == "Official" and tails == TAILS:
                    gate = "Pass" if delta >= 3 and item_ci[0] > 0 else "Below criterion"
                intervals = [f"[{low:+.2f}, {high:+.2f}]" for low, high in (item_ci, seed_ci)]
                print("| " + " | ".join((arm, label, metric, f"{delta:+.2f}", *intervals, gate)) + " |")
    bpb(root, arms)
    print("\n## Checkpoint and calculator receipts\n")
    print("The evaluator uses its frozen solver. Calculator usage is observational and depends on the model's generated answer.\n")
    print("| Base | Endpoint | Mean items with calls / 200 | Mean calls | Mean correct without calls |")
    print("|---|---|---:|---:|---:|")
    for arm, dataset in results.items():
        for label, tails in (("Primary", TAILS), ("Tail 75", (75,))):
            counts = [calls for (_, tail), (_, _, calls) in dataset.items() if tail in tails]
            values = [np.mean([row[column] for row in counts])
                      for column in ("items_with_calls", "calls", "correct_without_calls")]
            print("| " + " | ".join((arm, label, *(f"{value:.2f}" for value in values))) + " |")
    print()
    table(results)


if __name__ == "__main__":
    root, *arms = sys.argv[1:]
    if arms == ["new-w2"]:
        table({"W2": load(Path(root), "W2", (3, 4))})
    elif arms == ["pool"]:
        pool_table(Path(root))
    else:
        report(Path(root), arms)
