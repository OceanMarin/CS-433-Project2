"""Render verified checkpoint metrics and paired validation comparisons."""

from pathlib import Path
import sys

from combo_reference import SEEDS, SUBSETS, compare, evaluation, read, run_stats
from verify import COMBO, TAIL, parent, verify_sft


ARMS = {"fm40": "60/40/0", "cp20": "40/40/20", "fineweb": "100/0/0", "w2-d12": "20/40/40"}
TAIL_STEPS = (75, 100)
W4C = COMBO.parent / "cs433-base-selection-9796ab9/d12/results"


def prediction(stem, config, ledger):
    result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                        config, ledger["train_flops"])
    for key, stage_name in (("pretrain_flops", "base_train"), ("sft_flops", "sft"), ("rl_flops", "rl")):
        stage_total = sum(stage["flops"] for stage in ledger["stages"] if stage["stage"] == stage_name)
        assert result[0]["budget"][key] == stage_total
    return result


def load_arm(root, arm, config):
    expected = read(root / "preflight.json")
    out = root / arm
    by_step = {step: [] for step in TAIL_STEPS}
    for seed in SEEDS:
        parent_step, parent_ledger = parent(root, arm, str(seed))
        tail = f"B-s{seed}"
        for step in TAIL_STEPS:
            directory = out / "nanochat/chatsft_checkpoints" / tail
            meta = read(directory / f"meta_{step:06}.json")
            assert meta["step"] == step
            ledger = verify_sft(meta, parent_ledger, expected, TAIL, expected["tail_data"],
                                f"sft:double-s{seed}:{parent_step}", 150, 100)
            rates = meta["user_config"]
            assert [rates[key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            result = prediction(out / "results" / f"{tail}-{step}", config, ledger)
            assert result[0]["model"] == f"sft:{tail}:{step}"
            by_step[step].append(result)
    return by_step


def reference(directory, verified, key, config):
    ledgers = read(verified)[key]
    return {step: [prediction(directory / f"B-s{seed}-{step}", config,
                              ledgers[f"B-s{seed}-{step}"]["ledger"]) for seed in SEEDS]
            for step in TAIL_STEPS}


def bpb_table(root):
    sources = tuple(read(root / "preflight.json")["pretrain"])
    identity = {}
    print("## Held-out pretraining BPB\n")
    print("Each cell uses the same 10,485,760 ordered token positions within its source. SHA-256 verifies the order. "
          "The loader can cycle through the 2,000 held-out documents, so the position count includes replays.\n")
    print("| FineWeb/FineMath/CodeParrot | FineWeb BPB | FineMath BPB | CodeParrot BPB |")
    print("|---|---:|---:|---:|")
    for arm, mixture in ARMS.items():
        path = root / arm / "bpb.json"
        if not path.exists():
            print(f"| {mixture} | Pending | Pending | Pending |")
            continue
        receipt = read(path)
        assert receipt["positions_per_source"] == 10_485_760 and receipt["step"] == 6977
        scores = receipt["sources"]
        for source in sources:
            values = scores[source]
            sample = (values["fingerprint"], values["bytes_by_global_batch"], values["ordered_token_digests_by_rank"])
            assert identity.setdefault(source, sample) == sample
        print(f"| {mixture} | " + " | ".join(f'{scores[source]["bpb"]:.6f}' for source in sources) + " |")


def training_cursors(root):
    print("## Final pretraining loader cursors\n")
    print("Each epoch is one-based. An epoch of 3 indicates that the loader began its third traversal. "
          "The counters record source reads, which include documents buffered ahead of packing.\n")
    print("| FineWeb/FineMath/CodeParrot | FineWeb epoch | FineMath epoch | CodeParrot epoch |")
    print("|---|---:|---:|---:|")
    sources = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")
    for arm in ("fm40", "cp20"):
        cursors = read(root / arm / "base.json")["dataloader_state_dict"]["sources"]
        epochs = [str(cursors[name]["epoch"]) if name in cursors else "—" for name in sources]
        print("| " + " | ".join([ARMS[arm], *epochs]) + " |")


def accuracy_row(mixture, step, seed, score, subsets, budget):
    accuracies = " | ".join(f"{subsets[key]:.2f}%" for key in SUBSETS)
    print(f"| {mixture} | {step} | {seed} | {score:.2f}% | {accuracies} | "
          f'{budget["pretrain_flops"]:.12e} | {budget["sft_flops"]:.12e} | {budget["total_flops"]:.12e} |')


def main(root):
    config = read(COMBO / "results/B-s1-100.json")["config"]
    results = {arm: load_arm(root, arm, config) for arm in ("fm40", "cp20")}
    results["fineweb"] = reference(COMBO / "results", COMBO / "results/verified.json", "runs", config)
    if (W4C / "verified.json").exists():
        results["w2-d12"] = reference(W4C, W4C / "verified.json", "rows", config)
    print("## Official validation and compute ledgers\n")
    print("The suite has 638 items. It weights the four subset accuracies equally. RL and data-selection FLOPs are zero.\n")
    print("| FineWeb/FineMath/CodeParrot | Tail step | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, checkpoints in results.items():
        for step, runs in checkpoints.items():
            for seed, (receipt, _) in zip(SEEDS, runs):
                summary = receipt["summary"]
                accuracy_row(ARMS[arm], step, seed, 100 * summary["final_score"],
                             {key: 100 * subset["accuracy"] for key, subset in summary["subsets"].items()},
                             receipt["budget"])
            stats = run_stats(runs)
            accuracy_row(ARMS[arm], step, "Mean", stats["mean_pct"], stats["means"], runs[0][0]["budget"])
    if "w2-d12" not in results:
        print("\nThe W2 d12 Combo B official results are pending.")
    print()
    bpb_table(root)
    print()
    training_cursors(root)
    print("\n## Paired changes in percentage points\n")
    print("The 95% item interval resamples matching item IDs within subsets across all observed checkpoints. "
          "The 95% seed interval is a paired t interval over the three SFT seeds on this validation set. "
          "Each mixture has one pretraining seed.\n")
    print("| Contrast | Tail step | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |")
    print("|---|---:|---:|---|---|---:|---:|---:|---:|")
    pairs = [("fm40", "fineweb"), ("cp20", "fineweb"), ("cp20", "fm40")]
    if "w2-d12" in results:
        pairs.extend([("fm40", "w2-d12"), ("cp20", "w2-d12"), ("w2-d12", "fineweb")])
    for arm, ref in pairs:
        for step in TAIL_STEPS:
            left, right = results[arm][step], results[ref][step]
            change = compare(left, right)
            intervals = [f"[{a:+.2f}, {b:+.2f}]" for a, b in (change["item_ci_pp"], change["seed_ci_pp"])]
            left_means, right_means = run_stats(left)["means"], run_stats(right)["means"]
            subset_deltas = [f"{left_means[key] - right_means[key]:+.2f}" for key in SUBSETS]
            cells = [f"{ARMS[arm]} − {ARMS[ref]}", str(step), f'{change["mean_pp"]:+.2f}', *intervals, *subset_deltas]
            print("| " + " | ".join(cells) + " |")
    step = 100
    best = max(results, key=lambda arm: run_stats(results[arm][step])["mean_pct"])
    best_new = max(("fm40", "cp20"), key=lambda arm: run_stats(results[arm][step])["mean_pct"])
    print(f"\nAt tail 100, {ARMS[best]} has the highest observed official mean among available arms. "
          f"{ARMS[best_new]} ranks first among the two new mixtures.")
    fw = run_stats(results["fineweb"][step])["means"]
    wins = run_stats(results[best_new][step])["means"]
    deltas = {name: wins[name] - fw[name] for name in SUBSETS}
    print(f"Against FineWeb, {ARMS[best_new]} changes math by "
          f'{(deltas["math/arithmetic"] + deltas["math/gsm8k_easy"]) / 2:+.2f} pp and code by '
          f'{(deltas["code/python_math"] + deltas["code/mbpp_easy"]) / 2:+.2f} pp.')


if __name__ == "__main__":
    main(Path(sys.argv[1]))
