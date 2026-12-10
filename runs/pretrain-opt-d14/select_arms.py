"""Verify W19 evidence, apply the two promotion gates, or render the study report."""

import argparse
from pathlib import Path

import numpy as np

from check_verify import FINAL, PARENT, PARENT_CAP, STEPS, TAIL, W2_BASE, verify_sft
from combo_reference import SUBSETS, evaluation, run_stats
from verify import parent, read, tail


SCREEN = (1, 2, 42)
FULL = (*SCREEN, 3, 4)
TAILS = (50, 75, 100)
W17 = Path("/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e/d14")
CHECK = Path("/scratch/bche/cs433-pretrain-d14-check-e7eaaba")


def evaluations(root, tag, seeds, config, plan):
    results = {}
    for seed in seeds:
        out = (FINAL if seed in SCREEN else W17) if tag == "W2" else root / tag
        if (tag != "W2" or seed not in SCREEN) and not (out / "results" / f"completed-{seed}").is_file():
            continue
        checkpoint = out / "nanochat/chatsft_checkpoints"
        parent_tag = f"double-s{seed}"
        tail_tag = f"t-s{seed}"
        if not all((out / "results" / f"{tail_tag}-{step}.calls.json").is_file() for step in TAILS):
            continue
        if tag == "W2":
            base = read(W2_BASE / "meta_004737.json")["compute_ledger"]
            parent_meta = read(checkpoint / parent_tag / f"meta_{PARENT_CAP:06}.json")
            assert parent_meta["step"] == PARENT_CAP
            previous = verify_sft(parent_meta, base, plan, PARENT, plan["sft"],
                                  f"base:d14:{STEPS}", 2220, PARENT_CAP, 0.8)
        else:
            if tag.endswith("-s123"):
                phase, index = "replicate", FULL.index(seed)
            elif seed in SCREEN:
                phase, index = "screen", SCREEN.index(seed)
            else:
                phase, index = "extend", FULL[3:].index(seed)
            job = (out / f"{phase}-job-id").read_text().strip()
            log = (root / "logs" / f"sft-{tag}-{job}_{index}.log").read_text()
            assert log.count(f"SFT seed: {seed};") >= 2 and "NVIDIA L40S" in log
            _, previous = parent(root, tag, seed)
        for step in TAILS:
            if tag == "W2":
                meta = read(checkpoint / tail_tag / f"meta_{step:06}.json")
                assert meta["step"] == step
                ledger = verify_sft(meta, previous, plan, TAIL, plan["tail_data"],
                                    f"sft:{parent_tag}:{PARENT_CAP}", 150, 100, 0.4)
            else:
                ledger = tail(root, tag, seed, step, previous)
            stem = out / "results" / f"{tail_tag}-{step}"
            receipt, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                         config, ledger["train_flops"])
            assert receipt["model"] == f"sft:{tail_tag}:{step}"
            assert receipt["budget"]["data_flops"] == 0
            assert receipt["budget"]["pretrain_flops"] == ledger["stages"][0]["flops"]
            assert receipt["budget"]["sft_flops"] == sum(row["flops"] for row in ledger["stages"][1:])
            calls = {key: row["calls"] for key, row in read(stem.with_suffix(".calls.json")).items()
                     if key.startswith("arithmetic/")}
            assert len(calls) == SUBSETS["math/arithmetic"]
            results[seed, step] = (receipt, groups, (sum(n > 0 for n in calls.values()), sum(calls.values())))
    return results


def bpb_scores(path, reference):
    if not path.is_file():
        return None
    receipt = read(path)
    for key in ("positions_per_source", "sequence_len", "world_size", "device_batch_size"):
        assert receipt[key] == reference[key]
    assert receipt["sources"].keys() == reference["sources"].keys()
    values = {}
    for domain, row in receipt["sources"].items():
        expected = reference["sources"][domain]
        for key in ("fingerprint", "ordered_token_digests_by_rank", "bytes_by_global_batch"):
            assert row[key] == expected[key], (domain, key)
        assert np.isfinite(row["bpb"])
        values[domain] = row["bpb"]
    return values


def summary(results, seeds, tails):
    keys = [(seed, step) for seed in seeds for step in tails]
    if all(key in results for key in keys):
        return run_stats([results[key][:2] for key in keys])
    return None


def paired(results, reference, seeds, tails):
    rng = np.random.default_rng(42)
    draws = np.zeros(20_000)
    seed_effect = np.zeros(len(seeds))
    subsets = {}
    critical = {3: 4.302652729696142, 5: 2.7764451051977987}[len(seeds)]

    def intervals(effect, bootstrap):
        center = effect.mean()
        radius = critical * effect.std(ddof=1) / np.sqrt(len(seeds))
        return center, np.quantile(bootstrap, [0.025, 0.975]), (center - radius, center + radius)

    for subset, count in SUBSETS.items():
        ids = sorted(reference[seeds[0], tails[0]][1][subset])
        paired_rows = []
        for seed in seeds:
            for step in tails:
                left, right = (group[seed, step][1][subset] for group in (results, reference))
                assert left.keys() == right.keys() == set(ids)
                paired_rows.append([left[key] - right[key] for key in ids])
        values = np.asarray(paired_rows).reshape(len(seeds), len(tails), count)
        subset_seed = 100 * values.mean(axis=(1, 2))
        # Item identities share the same resampling weights across every seed and tail.
        totals = values.sum(axis=(0, 1))
        support, frequencies = np.unique(totals, return_counts=True)
        subset_draws = 100 * (rng.multinomial(count, frequencies / count, size=len(draws)) @ support) / values.size
        subsets[subset] = intervals(subset_seed, subset_draws)
        seed_effect += subset_seed / len(SUBSETS)
        draws += subset_draws / len(SUBSETS)
    return (*intervals(seed_effect, draws), subsets)


def collect(root):
    plan = read(root / "preflight.json")
    config = read(FINAL / "results/t-s1-100.json")["config"]
    reference_bpb_path = CHECK / "w2-d14/bpb.json"
    reference_bpb = read(reference_bpb_path)
    tags = ["W2", *(f"{arm}-s42" for arm in plan["arms"])]
    tags += [f"{arm}-s123" for arm in plan["arms"] if (root / f"{arm}-s123/train-job-id").is_file()]
    results = {tag: evaluations(root, tag, FULL, config, plan) for tag in tags}
    bpb = {tag: bpb_scores(reference_bpb_path if tag == "W2" else root / tag / "bpb.json", reference_bpb)
           for tag in tags}
    ref = results["W2"]
    extend, replicate, screen = [], [], {}
    for tag in tags[1:]:
        if tag.endswith("-s123"):
            continue
        if summary(results[tag], SCREEN, TAILS) and summary(ref, SCREEN, TAILS) and bpb[tag] is not None:
            score, *_ = paired(results[tag], ref, SCREEN, TAILS)
            largest_drop = max(bpb["W2"][domain] - value for domain, value in bpb[tag].items())
            screen[tag] = (score, largest_drop, bool(score >= 2 or largest_drop >= 0.005))
            if screen[tag][2]:
                extend.append(tag)
        if tag in extend and summary(results[tag], FULL, TAILS) and summary(ref, FULL, TAILS):
            score, item_ci, *_ = paired(results[tag], ref, FULL, TAILS)
            if score >= 3 and item_ci[0] > 0:
                replicate.append(tag.replace("-s42", "-s123"))
    return plan, results, bpb, screen, extend, replicate


def interval(values):
    return f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def report(root, plan, results, bpb, screen, extend, replicate):
    print("# W19 d14 pretraining optimization\n")
    reference = results["W2"]
    pending_screen = len(screen) < len(plan["arms"])
    pending_full = any(not summary(results[tag], FULL, TAILS) for tag in extend)
    pending_replication = any(not summary(results.get(tag, {}), FULL, TAILS) or bpb.get(tag) is None
                              for tag in replicate)
    if pending_screen or not summary(reference, FULL, TAILS) or pending_full or pending_replication:
        verdict = "Pending. The study still has required evaluations or an initialization repeat to finish."
    elif replicate:
        verdict = f"Passed the five-seed promise gate: {', '.join(tag.replace('-s123', '').upper() for tag in replicate)}. See the seed-123 rows for replication."
    else:
        verdict = "No tested arm met the five-seed promise gate."
    print(f"**Verdict.** {verdict}\n")
    print(f"Kuma evidence root `{root}`. W2 seeds 1, 2 and 42 use the historical final-recipe evaluations. "
          f"W17 job `5234981` supplies seeds 3 and 4 from `{W17}`.\n")
    print("All arms use the exact W2 20/40/40 corpus and tokenizer, 1,024 positions per sequence, full attention, "
          "and warmdown 0.25. The preflight verifies the original fingerprints and the 3e18 lineage cap. "
          "At half batch the trainer scales the Muon and AdamW rates and the Muon weight decay by the square root of the batch ratio. "
          "The SFT runner follows W10b with the 2,220-update parent and 150-update tail schedules, "
          "parent LR fraction 0.8 and tail LR fraction 0.4. The parent stop is capped at W2's 1,416 steps and the tail stops at 100.\n")
    print("| Arm | Depth × width | Parameters | Tokens per update | Effective matrix LR | Pretrain steps | Pretrain FLOPs | SFT parent stop | Total FLOPs at tail 100 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, row in plan["arms"].items():
        print(f"| {arm.upper()} | {row['depth']} × {row['model_config']['n_embd']} | {row['total_params']:,} | "
              f"{row['batch_size'] * 1024:,} | {row['batch_scaled_matrix_lr']:.8f} | {row['steps']:,} | "
              f"{row['pretrain_flops']} | {row['parent_stop_cap']} | {row['training_flops_at_cap']} |")
    print("\nD uses six 152-wide heads and 0.10% fewer total parameters than W2. Matching pretraining FLOPs gives D "
          "3.27% more training positions, with the same SFT update count. Its lower cost per position also lowers total lineage FLOPs.\n")
    print("To reproduce on Kuma, stage the study scripts in a fresh scratch directory under `runner/` and run "
          "`bash runner/submit.sh screen`. After jobs finish, `bash runner/advance.sh` applies the gates "
          "and regenerates this report. The selector uses the preserved W10b runner and fixed W2/W17 evidence paths.")
    print("\n## Jobs\n")
    print("| Arm and init | Pretrain + BPB | Screening SFT | Full SFT extension | Seed-123 SFT | Complete official evaluations |")
    print("|---|---|---|---|---|---:|")
    for tag, runs in results.items():
        if tag == "W2":
            continue
        paths = [root / tag / f"{phase}-job-id" for phase in ("train", "screen", "extend", "replicate")]
        jobs = " | ".join(f"`{path.read_text().strip()}`" if path.is_file() else "—" for path in paths)
        print(f"| {tag} | {jobs} | {len(runs)} |")
    print("\n## Screening and held-out BPB\n")
    print("The screening endpoint pairs the nine seed-tail evaluations against the same nine W2 evaluations. "
          "An arm advances at +2 pp or a BPB drop of 0.005 or more in at least one of the three domains. "
          "Each BPB uses 10,485,760 held-out positions per domain with identical ordered input/target digests and byte counts.\n")
    print("| Arm and init | FineWeb BPB | FineMath BPB | CodeParrot BPB | Screening Δ (pp) | Largest BPB drop | Gate |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for tag, scores in bpb.items():
        metrics = " | ".join(f"{value:.6f}" for value in scores.values()) if scores else "— | — | —"
        if tag in screen:
            delta, drop, advances = screen[tag]
            gate = f"{delta:+.2f} | {drop:+.6f} | {'Advance' if advances else 'Stop after screening'}"
        else:
            gate = "— | — | " + ("Pending" if tag.endswith("-s42") else "—")
        print(f"| {tag} | {metrics} | {gate} |")
    print("\n## Official means and paired intervals\n")
    print("Primary means give equal weight to all five SFT seeds and tails 50, 75 and 100. "
          "The table also shows the nine-evaluation screening means and tail 75 alone. "
          "Paired 95% item intervals use 20,000 stratified bootstrap draws with shared item identities across checkpoints. "
          "Paired 95% seed intervals use a t interval over the seed-level differences. "
          "A seed-42 arm qualifies for replication at +3 pp on the full primary endpoint when the item interval is above zero. "
          "Seed-123 rows compare with the same original W2 checkpoint.\n")
    print("| Arm and init | Seeds | Tails | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ (pp) | Item 95% CI | SFT seed 95% CI |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    subset_rows = []
    for tag, checks in results.items():
        for seeds, label in ((SCREEN, "Screen (3)"), (FULL, "Full (5)")):
            for tails, tail_label in ((TAILS, "50/75/100"), ((75,), "75")):
                stat = summary(checks, seeds, tails)
                if stat is None:
                    continue
                scores = " | ".join(f"{value:.2f}%" for value in (stat["mean_pct"], *stat["means"].values()))
                delta = "— | — | —"
                if tag != "W2" and summary(reference, seeds, tails):
                    effect, item, seed_ci, subsets = paired(checks, reference, seeds, tails)
                    delta = f"{effect:+.2f} | {interval(item)} | {interval(seed_ci)}"
                    for subset, (subset_effect, subset_item, subset_seed) in subsets.items():
                        subset_rows.append((tag, label, tail_label, subset, subset_effect, subset_item, subset_seed))
                print(f"| {tag} | {label} | {tail_label} | {scores} | {delta} |")
    if subset_rows:
        print("\n## Paired subset differences\n")
        print("| Arm and init | Seeds | Tails | Subset | Δ (pp) | Item 95% CI | SFT seed 95% CI |")
        print("|---|---|---|---|---:|---|---|")
        for tag, label, tail_label, subset, effect, item, seed_ci in subset_rows:
            print(f"| {tag} | {label} | {tail_label} | {subset} | {effect:+.2f} | {interval(item)} | {interval(seed_ci)} |")
    print("\n## Checkpoint scores and arithmetic calculator use\n")
    print("Calculator counts record complete request spans in the official generations. "
          "Items with at least one request are counted out of 200 Arithmetic items.\n")
    print("| Arm and init | Seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Items calling | Calls | Total FLOPs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag, checks in results.items():
        for (seed, step), (receipt, _, (covered, calls)) in checks.items():
            score = receipt["summary"]
            scores = [score["final_score"], *(score["subsets"][key]["accuracy"] for key in SUBSETS)]
            values = " | ".join(f"{value:.2%}" for value in scores)
            print(f"| {tag} | {seed} | {step} | {values} | {covered} | {calls} | {receipt['budget']['total_flops']:.16g} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("report", "extend", "replicate"))
    args = parser.parse_args()
    study = collect(args.root)
    if args.action == "report":
        report(args.root, *study)
    else:
        print(*(study[-2] if args.action == "extend" else study[-1]))
