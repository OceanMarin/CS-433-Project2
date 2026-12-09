"""Render verified checkpoint metrics and paired validation comparisons."""

from pathlib import Path
import sys

from combo_reference import SEEDS, SUBSETS, compare, evaluation, read, run_stats
from schedule_train import LANES
from verify import BUDGET, FINAL, STEPS, TAIL, base, check_allocation, initialization, parent, verify_sft


ARMS = {"control": "20/40/40 control", "math60": "0/60/40"}
HISTORICAL_BPB = Path("/scratch/bche/cs433-pretrain-d14-check-e7eaaba/w2-d14/bpb.json")
TAIL_STEPS = (50, 75, 100)


def prediction(stem, config, ledger):
    assert ledger["train_flops"] <= BUDGET
    result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                        config, ledger["train_flops"])
    for key, stage_name in (("pretrain_flops", "base_train"), ("sft_flops", "sft"), ("rl_flops", "rl")):
        stage_total = sum(stage["flops"] for stage in ledger["stages"] if stage["stage"] == stage_name)
        assert result[0]["budget"][key] == stage_total
    return result


def load_arm(root, arm, config):
    expected = read(root / "preflight.json")
    out = root / arm
    final_base = base(root, arm)
    assert final_base == read(out / "base.json")
    base_dir = out / "nanochat/base_checkpoints" / arm
    for metadata in base_dir.glob("meta_*.json"):
        ledger = read(metadata)["compute_ledger"]
        assert ledger["train_flops"] == sum(stage["flops"] for stage in ledger["stages"]) <= BUDGET
    by_step = {step: [] for step in TAIL_STEPS}
    for seed in SEEDS:
        parent_step, parent_ledger = parent(root, arm, str(seed))
        tail = f"t-s{seed}"
        for step in (25, *TAIL_STEPS):
            directory = out / "nanochat/chatsft_checkpoints" / tail
            meta = read(directory / f"meta_{step:06}.json")
            assert meta["step"] == step
            ledger = verify_sft(meta, parent_ledger, expected, TAIL, expected["tail_data"],
                                f"sft:double-s{seed}:{parent_step}", 150, 100, 0.4)
            rates = meta["user_config"]
            assert [rates[key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            if step not in TAIL_STEPS:
                continue
            result = prediction(out / "results" / f"{tail}-{step}", config, ledger)
            assert result[0]["model"] == f"sft:{tail}:{step}"
            by_step[step].append(result)
    return by_step


def reference(config):
    results = {step: [] for step in TAIL_STEPS}
    for seed in SEEDS:
        tag = f"t-s{seed}"
        for step in TAIL_STEPS:
            meta = read(FINAL / f"nanochat/chatsft_checkpoints/{tag}/meta_{step:06}.json")
            assert meta["user_config"]["init_lr_frac"] == 0.4 and meta["step"] == step
            result = prediction(FINAL / "results" / f"{tag}-{step}", config, meta["compute_ledger"])
            assert result[0]["model"] == f"sft:{tag}:{step}"
            results[step].append(result)
    return results


def bpb_table(root):
    sources = tuple(read(root / "preflight.json")["pretrain"])
    identity = {}
    print("## Held-out pretraining BPB\n")
    print("Each cell uses the same 10,485,760 ordered token positions within its source. SHA-256 verifies the order. "
          "The loader can cycle through the 2,000 held-out documents, so the position count includes replays.\n")
    print("| FineWeb/FineMath/CodeParrot | FineWeb BPB | FineMath BPB | CodeParrot BPB |")
    print("|---|---:|---:|---:|")
    for mixture, path in [("W2 historical", HISTORICAL_BPB),
                          *((label, root / arm / "bpb.json") for arm, label in ARMS.items())]:
        if not path.exists():
            print(f"| {mixture} | Pending | Pending | Pending |")
            continue
        receipt = read(path)
        assert receipt["positions_per_source"] == 10_485_760 and receipt["step"] == STEPS
        scores = receipt["sources"]
        for source in sources:
            values = scores[source]
            sample = (values["fingerprint"], values["bytes_by_global_batch"], values["ordered_token_digests_by_rank"])
            assert identity.setdefault(source, sample) == sample
        print(f"| {mixture} | " + " | ".join(f'{scores[source]["bpb"]:.6f}' for source in sources) + " |")


def training_cursors(root):
    print("## Warmdown fetched-token shares\n")
    print("The same packing buffer continues across the boundary. These counters measure source fetches.\n")
    print("| Arm | FineWeb | FineMath | CodeParrot |")
    print("|---|---:|---:|---:|")
    boundaries = None
    for arm, label in ARMS.items():
        if not (root / arm / "base.json").exists():
            print(f"| {label} | Pending | Pending | Pending |")
            continue
        current = [read(root / arm / f"boundary-rank{rank}.json") for rank in range(LANES)]
        if boundaries is None:
            boundaries = current
        assert current == boundaries, f"Warmdown boundary diverged for {arm}"
        shares = check_allocation(root, arm)
        print("| " + " | ".join([label, *(f"{100*share:.3f}%" for share in shares.values())]) + " |")


def accuracy_row(mixture, step, seed, score, subsets, budget):
    accuracies = " | ".join(f"{subsets[key]:.2f}%" for key in SUBSETS)
    print(f"| {mixture} | {step} | {seed} | {score:.2f}% | {accuracies} | "
          f'{budget["pretrain_flops"]:.12e} | {budget["sft_flops"]:.12e} | {budget["total_flops"]:.12e} |')


def main(root):
    if all((root / arm / "base.json").is_file() for arm in ARMS):
        assert initialization(root, "control") == initialization(root, "math60")
    config = read(FINAL / "results/t-s1-100.json")["config"]
    results = {arm: load_arm(root, arm, config) for arm in ARMS
               if all((root / arm / "results" / f"completed-{seed}").exists() for seed in SEEDS)}
    results["w2-d14"] = reference(config)
    labels = {**ARMS, "w2-d14": "W2 historical"}
    print("## Official validation and compute ledgers\n")
    print("The suite has 638 items. It weights the four subset accuracies equally. RL and data-selection FLOPs are zero.\n")
    print("| FineWeb/FineMath/CodeParrot | Tail step | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, checkpoints in results.items():
        for step, runs in checkpoints.items():
            for seed, (receipt, _) in zip(SEEDS, runs):
                summary = receipt["summary"]
                accuracy_row(labels[arm], step, seed, 100 * summary["final_score"],
                             {key: 100 * subset["accuracy"] for key, subset in summary["subsets"].items()},
                             receipt["budget"])
            stats = run_stats(runs)
            accuracy_row(labels[arm], step, "Mean", stats["mean_pct"], stats["means"], runs[0][0]["budget"])
    for arm in ARMS.keys() - results.keys():
        print(f"\n{labels[arm]} has pending SFT seeds.")
    print()
    bpb_table(root)
    print()
    training_cursors(root)
    print("\n## Paired changes in percentage points\n")
    print("The 95% item interval resamples matching item IDs within subsets across all observed checkpoints. "
          "The 95% seed interval is a paired t interval over the three SFT seeds on this validation set. "
          "The seed interval measures SFT-seed variability conditional on each base.\n")
    print("| Contrast | Tail step | Official Δ | Item 95% CI | SFT seed 95% CI | Seed deltas 1, 2, 42 | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |")
    print("|---|---:|---:|---|---|---|---:|---:|---:|---:|")
    pairs = [(arm, "control") for arm in ARMS if arm != "control"] + [("control", "w2-d14")]
    for arm, ref in pairs:
        if arm not in results or ref not in results:
            continue
        for step in TAIL_STEPS:
            left, right = results[arm][step], results[ref][step]
            change = compare(left, right)
            intervals = [f"[{a:+.2f}, {b:+.2f}]" for a, b in (change["item_ci_pp"], change["seed_ci_pp"])]
            left_means, right_means = run_stats(left)["means"], run_stats(right)["means"]
            subset_deltas = [f"{left_means[key] - right_means[key]:+.2f}" for key in SUBSETS]
            seed_deltas = ", ".join(f'{100 * (a[0]["summary"]["final_score"] - b[0]["summary"]["final_score"]):+.2f}'
                                    for a, b in zip(left, right))
            cells = [f"{labels[arm]} − {labels[ref]}", str(step), f'{change["mean_pp"]:+.2f}',
                     *intervals, seed_deltas, *subset_deltas]
            print("| " + " | ".join(cells) + " |")
    print("\n## Validation-selected peaks\n")
    print("These values are selected on validation. The primary recipe comparison uses tail 75 for every arm.\n")
    print("| Arm | Best three-seed mean | Tail | Best individual | Seed | Tail |")
    print("|---|---:|---:|---:|---:|---:|")
    for arm, checkpoints in results.items():
        mean, mean_step = max((run_stats(runs)["mean_pct"], step) for step, runs in checkpoints.items())
        score, seed, step = max((100 * receipt["summary"]["final_score"], seed, step)
                                for step, runs in checkpoints.items()
                                for seed, (receipt, _) in zip(SEEDS, runs))
        print(f"| {labels[arm]} | {mean:.2f}% | {mean_step} | {score:.2f}% | {seed} | {step} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
