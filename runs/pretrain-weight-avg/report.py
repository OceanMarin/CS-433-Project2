"""Render W23 BPB, verified official scores, and paired intervals."""

from pathlib import Path
import sys

from average_train import VARIANTS
from combo_reference import SUBSETS, compare, evaluation, run_stats
from verify import FINAL, PARENT_CAP, SEEDS, TAIL, parent, read, select, verify_sft


TAIL_STEPS = (50, 75, 100)


def load_runs(root, arm, config):
    historical = arm == "w2"
    expected = read(root / "preflight.json")
    out = FINAL if historical else root / arm
    results = {step: [] for step in TAIL_STEPS}
    for seed in SEEDS:
        if not historical and not (out / "results" / f"completed-{seed}").exists():
            continue
        parents = out / "nanochat/chatsft_checkpoints"
        parent_ledger = (read(parents / f"double-s{seed}/meta_001416.json")["compute_ledger"]
                         if historical else parent(root, arm, seed))
        for step in TAIL_STEPS:
            tag = f"t-s{seed}"
            meta = read(parents / f"{tag}/meta_{step:06}.json")
            assert meta["step"] == step
            ledger = verify_sft(meta, parent_ledger, expected, TAIL, expected["tail_data"],
                                f"sft:double-s{seed}:{PARENT_CAP}", 150, 100, 0.4)
            rates = meta["user_config"]
            assert [rates[key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            stem = out / "results" / f"{tag}-{step}"
            result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                config, ledger["train_flops"])
            assert result[0]["model"] == f"sft:{tag}:{step}"
            for key, kind in (("pretrain_flops", "base_train"), ("sft_flops", "sft"), ("rl_flops", "rl")):
                assert result[0]["budget"][key] == sum(s["flops"] for s in ledger["stages"] if s["stage"] == kind)
            results[step].append((seed, result))
    return results


def bpb_table(root, screen):
    probe = read(root / "pretrain/bpb.json")
    print("## Held-out pretraining bits per byte\n")
    for source, evidence in probe["sources"].items():
        print(f'- {source} covers {evidence["document_count"]:,} documents and '
              f'{evidence["target_positions"]:,} target positions. Window SHA-256 `{evidence["window_sha256"]}`.')
    print("\n| Base | FineWeb | FineMath | CodeParrot | Weighted |")
    print("|---|---:|---:|---:|---:|")
    for tag in ("raw", *VARIANTS, "w2"):
        scores = [evidence["bpb"][tag] for evidence in probe["sources"].values()]
        print(f"| {tag} | " + " | ".join(f"{value:.8f}" for value in (*scores, screen["weighted_bpb"][tag])) + " |")
    print()


def official_table(results):
    print("## Official validation\n")
    print("| Base | Tail | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Total FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, checkpoints in results.items():
        for step, seeded in checkpoints.items():
            for seed, (receipt, _) in seeded:
                summary = receipt["summary"]
                accuracy = [summary["final_score"], *(summary["subsets"][key]["accuracy"] for key in SUBSETS)]
                print(f"| {arm} | {step} | {seed} | " + " | ".join(f"{value:.2%}" for value in accuracy)
                      + f' | {receipt["budget"]["total_flops"]:.15e} |')
            if len(seeded) == len(SEEDS):
                stats = run_stats([result for _, result in seeded])
                accuracies = [stats["mean_pct"], *(stats["means"][key] for key in SUBSETS)]
                print(f"| {arm} | {step} | Mean | " + " | ".join(f"{value:.2f}%" for value in accuracies)
                      + f' | {seeded[0][1][0]["budget"]["total_flops"]:.15e} |')
    print()


def contrasts(results, candidate):
    print("## Paired changes in percentage points\n")
    print("The 95% item intervals use paired stratified bootstrap resampling of item IDs. "
          "The 95% seed intervals use a paired t interval over seeds 1, 2 and 42. "
          "Both estimates condition on the observed base checkpoints.\n")
    print("| Pair | Tail | Official Δ | Item 95% CI | Seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |")
    print("|---|---:|---:|---|---|---:|---:|---:|---:|")
    for arm, control in ((candidate, "raw"), (candidate, "w2"), ("raw", "w2")):
        for step in TAIL_STEPS:
            left, right = ([result for _, result in results[tag][step]] for tag in (arm, control))
            if len(left) != len(SEEDS) or len(right) != len(SEEDS):
                continue
            change = compare(left, right)
            intervals = [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in (change["item_ci_pp"], change["seed_ci_pp"])]
            means_left, means_right = run_stats(left)["means"], run_stats(right)["means"]
            deltas = [f"{means_left[key] - means_right[key]:+.2f}" for key in SUBSETS]
            print("| " + " | ".join([f"{arm} − {control}", str(step), f'{change["mean_pp"]:+.2f}',
                                     *intervals, *deltas]) + " |")
    print()


def main(root):
    print("# W23 d14 weight averaging results\n")
    plan = read(root / "preflight.json")
    print(f'Preflight **passed**. Expected ledger at tail 100 is `{plan["training_flops_at_cap"]}` FLOPs.\n')
    for stage in ("train", "sft"):
        print(f'- {stage} Slurm job `{(root / f"{stage}-job-id").read_text().strip()}`')
    print()
    if not (root / "selection.json").exists():
        print("**Pending.** The base run has yet to produce a verified BPB selection.")
        return
    screen = read(root / "selection.json")
    assert screen == select(root)
    candidate = screen["selected"]
    config = read(FINAL / "results/t-s1-100.json")["config"]
    results = {arm: load_runs(root, arm, config) for arm in ("raw", candidate, "w2")}
    if all(len(results[arm][75]) == len(SEEDS) for arm in ("raw", candidate)):
        left, right = ([result for _, result in results[tag][75]] for tag in (candidate, "raw"))
        delta = compare(left, right)
        print(f'At the prespecified tail 75, **{candidate} {run_stats(left)["mean_pct"]:.2f}%** vs. '
              f'**raw {run_stats(right)["mean_pct"]:.2f}%** ({delta["mean_pp"]:+.2f} pp).\n')
    else:
        print(f"**Pending.** BPB selected `{candidate}`. Three-seed SFT results are incomplete.\n")
    bpb_table(root, screen)
    official_table(results)
    contrasts(results, candidate)
    print("## Validation-selected peaks\n")
    for arm, checkpoints in results.items():
        if not all(len(seeded) == len(SEEDS) for seeded in checkpoints.values()):
            continue
        scores = [(receipt["summary"]["final_score"], seed, step)
                  for step, seeded in checkpoints.items() for seed, (receipt, _) in seeded]
        score, seed, step = max(scores)
        mean, mean_step = max((run_stats([result for _, result in seeded])["mean_pct"], step)
                              for step, seeded in checkpoints.items())
        print(f"- `{arm}` best individual checkpoint {score:.2%} (seed {seed}, tail {step}). "
              f"Best three-seed tail mean {mean:.2f}% (tail {mean_step}).")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
