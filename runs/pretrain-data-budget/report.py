"""Collect W24 results using the verified W2 SFT evaluation and pairing routines."""

from pathlib import Path
import sys

from check_verify import FINAL, STEPS
from combo_reference import SEEDS, SUBSETS, compare, read, run_stats
from reference_report import accuracy_row, load_arm, reference
from verify import ARMS, MIXTURES, W2_SOURCES

TAILS = (50, 75, 100)


def exposure(path):
    audit = read(path)
    rows = str(audit["final_trained_rows_per_rank"])
    states = [rank[rows] for rank in audit["rank_replay"]]
    print("## W2 token audit\n")
    print("| Source | Documents | BPE+BOS pool | 1,025 cap | Fetched BPE+BOS | Fetch epochs | "
          "Packed targets | Packed share | Targets from repeat-epoch docs | Final epochs by rank |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name in W2_SOURCES:
        pool = audit["capacity"][name]
        entries = [state[name] for state in states]
        fetched = sum(e["fetched_with_bos"] for e in entries)
        packed = sum(e["packed_targets"] for e in entries)
        repeated = sum(e["targets_from_repeat_epochs"] for e in entries)
        epochs = ", ".join(str(e["epoch"]) for e in entries)
        share = 100 * packed / (int(rows) * len(states) * 1024)
        tokens = pool["bpe_with_bos"]
        print(f"| {name} | {pool['documents']:,} | {tokens:,} | {pool['capped_with_bos']:,} | "
              f"{fetched:,} | {fetched / tokens:.4f} | {packed:,} | {share:.2f}% | {repeated:,} | {epochs} |")


def bpb(root):
    historical = read(root / "shared/w2-bpb.json")
    print("\n## Common held-out BPB\n")
    print("| Base | FineWeb | FineMath | CodeParrot |")
    print("|---|---:|---:|---:|")
    for arm in ("W2 historical", *ARMS):
        path = root / arm / "bpb.json"
        if arm != "W2 historical" and not path.is_file():
            print(f"| {arm} | Pending | Pending | Pending |")
            continue
        receipt = historical if arm == "W2 historical" else read(path)
        assert receipt["step"] == STEPS and receipt["positions_per_source"] == 10_485_760
        values = []
        for source in W2_SOURCES:
            entry = receipt["sources"][source]
            base = historical["sources"][source]
            for key in ("fingerprint", "bytes_by_global_batch", "ordered_token_digests_by_rank"):
                assert entry[key] == base[key]
            values.append(f"{entry['bpb']:.6f}")
        print(f"| {arm} | " + " | ".join(values) + " |")


def cursors(root):
    print("\n## New base rank-zero fetch cursors\n")
    print("| Arm | Source | Fetched BPE+BOS | Capacity BPE+BOS | Fetch epochs | Epoch |")
    print("|---|---|---:|---:|---:|---:|")
    audit = root / "audit/w2.json"
    for arm in ARMS:
        path = root / arm / "base.json"
        if not path.is_file():
            continue
        state = read(path)["dataloader_state_dict"]
        for name in MIXTURES[arm]:
            if name in W2_SOURCES:
                if not audit.is_file():
                    continue
                capacity = read(audit)["capacity"][name]["rank_capacity"][0]
            else:
                capacity = read(root / "selection" / f"{name}.json")["capacity"]["rank_capacity"][0]
            fetched = state["tokens"][name]
            epoch = state["sources"][name]["epoch"]
            print(f"| {arm} | {name} | {fetched:,} | {capacity:,} | {fetched / capacity:.4f} | {epoch} |")


def official(results):
    print("\n## Official validation and compute ledgers\n")
    print("| Arm | Tail | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretraining FLOPs | SFT FLOPs | Total FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, by_step in results.items():
        for step, runs in by_step.items():
            for seed, (receipt, _) in zip(SEEDS, runs):
                summary = receipt["summary"]
                accuracy_row(arm, step, seed, 100 * summary["final_score"],
                             {key: 100 * row["accuracy"] for key, row in summary["subsets"].items()},
                             receipt["budget"])
            stats = run_stats(runs)
            accuracy_row(arm, step, "Mean", stats["mean_pct"], stats["means"], runs[0][0]["budget"])
    print("\n### Validation-selected peaks\n")
    for arm, by_step in results.items():
        step = max(TAILS, key=lambda tail: run_stats(by_step[tail])["mean_pct"])
        peak, seed, tail = max((100 * run[0]["summary"]["final_score"], seed, tail)
                               for tail in TAILS for seed, run in zip(SEEDS, by_step[tail]))
        print(f"- {arm} reached a peak three-seed mean of {run_stats(by_step[step])['mean_pct']:.2f}% "
              f"at tail {step}. Its best individual checkpoint scored {peak:.2f}% "
              f"at tail {tail}, SFT seed {seed}.")


def paired(results):
    print("\n## Paired official changes in percentage points\n")
    print("Item intervals use paired stratified bootstrap draws. Seed intervals are paired t "
          "intervals over SFT seeds 1, 2 and 42, conditional on the trained bases.\n")
    print("| Contrast | Tail | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |")
    print("|---|---:|---:|---|---|---:|---:|---:|---:|")
    candidates = [arm for arm in ARMS if arm != "control"]
    pairs = [(arm, "W2 historical") for arm in ARMS] + [(arm, "control") for arm in candidates]
    for left, right in pairs:
        if left not in results or right not in results:
            continue
        for step in TAILS:
            lhs, rhs = results[left][step], results[right][step]
            change = compare(lhs, rhs)
            intervals = [f"[{a:+.2f}, {b:+.2f}]" for a, b in (change["item_ci_pp"], change["seed_ci_pp"])]
            lmean, rmean = run_stats(lhs)["means"], run_stats(rhs)["means"]
            sizes = [f"{lmean[key] - rmean[key]:+.2f}" for key in SUBSETS]
            print("| " + " | ".join([f"{left} − {right}", str(step), f"{change['mean_pp']:+.2f}", *intervals, *sizes]) + " |")


def main(root):
    audit = root / "audit/w2.json"
    if audit.is_file():
        exposure(audit)
    bpb(root)
    cursors(root)
    config = read(FINAL / "results/t-s1-100.json")["config"]
    results = {"W2 historical": reference(config)}
    for arm in ARMS:
        missing = [str(seed) for seed in SEEDS if not (root / arm / "results" / f"completed-{seed}").is_file()]
        if missing:
            print(f"\n- {arm} SFT pending for seeds " + ", ".join(missing) + ".")
        else:
            results[arm] = load_arm(root, arm, config)
    official(results)
    paired(results)
    for arm in ("quality", "fresh"):
        if arm in results and "control" in results:
            delta = compare(results[arm][75], results["control"][75])["mean_pp"]
            status = "meets" if delta >= 5 else "falls below"
            print(f"\n{arm.title()} {status} the +5 pp tail-75 screen threshold ({delta:+.2f} pp). "
                  "Interpret the common BPB differences alongside that screen. One pretraining pair "
                  "cannot establish a reproducible gain.")


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        exposure(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]))
