"""Render W29's fixed-input BPB and paired official validation comparisons."""

from pathlib import Path
import sys

from combo_reference import SEEDS, SUBSETS, compare, evaluation, read, run_stats
from verify import FINAL, TAIL, parent, verify_sft


ARMS = ("control", "document", "packing")
STEPS = (50, 75, 100)


def load_arm(root, arm, config):
    expected = read(root / "preflight.json")
    out = root / arm
    by_step = {step: [] for step in STEPS}
    for seed in SEEDS:
        parent_step, parent_ledger = parent(root, arm, str(seed))
        tag = f"t-s{seed}"
        for step in STEPS:
            meta = read(out / f"nanochat/chatsft_checkpoints/{tag}/meta_{step:06}.json")
            assert meta["step"] == step
            ledger = verify_sft(meta, parent_ledger, expected, TAIL, expected["tail_data"],
                                f"sft:double-s{seed}:{parent_step}", 150, 100, 0.4)
            rates = meta["user_config"]
            assert [rates[key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            stem = out / "results" / f"{tag}-{step}"
            result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                config, ledger["train_flops"])
            receipt = result[0]
            assert receipt["model"] == f"sft:{tag}:{step}"
            for stage, field in (("base_train", "pretrain_flops"), ("sft", "sft_flops"), ("rl", "rl_flops")):
                assert receipt["budget"][field] == sum(s["flops"] for s in ledger["stages"] if s["stage"] == stage)
            by_step[step].append(result)
    return by_step


def bpb_table(root):
    pilot = root / "pilot/bpb.json"
    if pilot.is_file():
        receipt = read(pilot)
        print(f'Pilot masked mixture BPB moved from {receipt["initial_bpb"]:.6f} to '
              f'{receipt["final_bpb"]:.6f} over {receipt["updates"]} updates.\n')
    else:
        print("Pilot BPB pending.\n")
    sources = tuple(read(root / "preflight.json")["pretrain"])
    print("## Fixed held-out BPB with standard attention\n")
    print("| Arm | FineWeb | FineMath | CodeParrot |")
    print("|---|---:|---:|---:|")
    identities = {}
    for arm in ARMS:
        path = root / arm / "bpb.json"
        if not path.is_file():
            print(f"| {arm} | Pending | Pending | Pending |")
            continue
        receipt = read(path)
        assert receipt["step"] == 4737 and receipt["positions_per_source"] == 10_485_760
        values = []
        for source in sources:
            value = receipt["sources"][source]
            identity = (value["fingerprint"], value["bytes_by_global_batch"], value["ordered_token_digests_by_rank"])
            assert identities.setdefault(source, identity) == identity
            values.append(f'{value["bpb"]:.6f}')
        print("| " + " | ".join([arm, *values]) + " |")
    print()


def main(root):
    bpb_table(root)
    if not all((root / arm / "results" / f"completed-{seed}").is_file() for arm in ARMS for seed in SEEDS):
        print("Official validation is pending for at least one matched SFT seed.")
        return
    config = read(FINAL / "results/t-s1-100.json")["config"]
    results = {arm: load_arm(root, arm, config) for arm in ARMS}
    print("## Official validation and compute ledgers\n")
    print("| Arm | Tail | Seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Training FLOPs |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for arm, checkpoints in results.items():
        for step, runs in checkpoints.items():
            for seed, (receipt, _) in zip(SEEDS, runs):
                summary = receipt["summary"]
                scores = [100 * summary["final_score"], *(100 * summary["subsets"][key]["accuracy"] for key in SUBSETS)]
                print("| " + " | ".join([arm, str(step), str(seed), *(f"{x:.2f}%" for x in scores),
                                       f'{receipt["budget"]["total_flops"]:.12e}']) + " |")
            stats = run_stats(runs)
            scores = [stats["mean_pct"], *(stats["means"][key] for key in SUBSETS)]
            print("| " + " | ".join([arm, str(step), "Mean", *(f"{x:.2f}%" for x in scores),
                                   f'{runs[0][0]["budget"]["total_flops"]:.12e}']) + " |")
    print("\n## Paired candidate minus control differences in percentage points\n")
    print("The item interval resamples matched IDs within subsets. The seed interval pairs the three SFT seeds "
          "and conditions on one pretrained base per arm.\n")
    print("| Candidate | Tail | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |")
    print("|---|---:|---:|---|---|---:|---:|---:|---:|")
    for arm in ("document", "packing"):
        for step in STEPS:
            left, right = results[arm][step], results["control"][step]
            change = compare(left, right)
            intervals = [f"[{low:+.2f}, {high:+.2f}]" for low, high in (change["item_ci_pp"], change["seed_ci_pp"])]
            lhs, rhs = run_stats(left)["means"], run_stats(right)["means"]
            print("| " + " | ".join([arm, str(step), f'{change["mean_pp"]:+.2f}', *intervals,
                                   *(f"{lhs[key] - rhs[key]:+.2f}" for key in SUBSETS)]) + " |")
    print("\n## Validation-selected peaks\n")
    for arm, checkpoints in results.items():
        best_mean = max(STEPS, key=lambda step: run_stats(checkpoints[step])["mean_pct"])
        mean_pct = run_stats(checkpoints[best_mean])["mean_pct"]
        score, step, seed = max((receipt["summary"]["final_score"], step, seed)
                                for step, runs in checkpoints.items()
                                for seed, (receipt, _) in zip(SEEDS, runs))
        print(f"- {arm}: best selected mean {mean_pct:.2f}% at tail {best_mean}. "
              f"Best single checkpoint {100 * score:.2f}% at tail {step}, seed {seed}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
