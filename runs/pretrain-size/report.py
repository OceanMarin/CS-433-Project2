"""Validate the sweep's ledgers and assemble the size curve from official receipts."""

from pathlib import Path
import sys

from base_selection_reference import verify_stage
from combo_reference import SEEDS, SUBSETS, compare, evaluation, read, run_stats
from plan import PARENT, TAIL


SCRATCH = Path("/scratch/bche")
W2 = SCRATCH / "cs433-fullbudget-pretrain-a5c7c4a"
W4 = SCRATCH / "cs433-base-selection-9796ab9"
COMBO = SCRATCH / "cs433-sft-combo-9796ab9"
DEPTHS = ("d10", "d12", "d14", "d16")


def base_directory(root, depth):
    owner = W2 if depth in ("d12", "d14") else root
    return owner / depth / "nanochat/base_checkpoints" / depth


def verify_base(root, depth, plan):
    directory = base_directory(root, depth)
    step = plan["base_step"]
    meta = read(directory / f"meta_{step:06}.json")
    ledger = meta["compute_ledger"]
    stage, = ledger["stages"]
    inputs = read(root / "inputs.json")
    assert meta["model_config"] == plan["model_config"] and meta["step"] == step
    assert meta["user_config"]["warmdown_ratio"] == 0.25
    assert meta["user_config"]["device_batch_size"] in (16, 32)
    assert stage["stage"] == "base_train" and stage["step"] == step and stage["init_from"] is None
    assert stage["tokens"] == plan["positions"] and stage["flops"] == float(plan["pretrain_flops_exact"])
    assert ledger["train_flops"] == stage["flops"]
    assert stage["mixture"] == read(root / "fullbudget-pretrain.json")["sources"]
    assert stage["data"]["pretrain"] == inputs["pretrain"]
    if depth in ("d10", "d16"):
        for checkpoint in (*range(1000, step, 1000), step):
            assert (directory / f"meta_{checkpoint:06}.json").stat().st_size
            assert (directory / f"model_{checkpoint:06}.pt").stat().st_size
            for rank in range(4):
                assert (directory / f"optim_{checkpoint:06}_rank{rank}.pt").stat().st_size
    return ledger


def verify_parent(out, depth, seed, plan):
    tag = f"double-s{seed}"
    directory = out / "nanochat/chatsft_checkpoints" / tag
    file, = directory.glob("meta_*.json")
    meta = read(file)
    step = meta["step"]
    assert 0 < step <= plan["parent_stop_cap"]
    ledger = verify_stage(meta, plan["base_ledger"], plan, PARENT, plan["parent_data"],
                          f"base:{depth}:{plan['base_step']}", 2220, plan["parent_stop_cap"])
    assert (directory / f"model_{step:06}.pt").stat().st_size
    return step, ledger


def verify_tail(out, seed, plan, parent_step, parent_ledger, step):
    directory = out / f"nanochat/chatsft_checkpoints/B-s{seed}"
    meta = read(directory / f"meta_{step:06}.json")
    assert meta["step"] == step and (directory / f"model_{step:06}.pt").stat().st_size
    assert [meta["user_config"][key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    return verify_stage(meta, parent_ledger, plan, TAIL, plan["tail_data"],
                        f"sft:double-s{seed}:{parent_step}", 150, 100)


def depth_plan(root, depth, budget):
    plan = {**budget[depth], "parent_data": budget["parent_data"], "tail_data": budget["tail_data"]}
    return {**plan, "base_ledger": verify_base(root, depth, plan)}


def score_row(result):
    receipt, _ = result
    return [receipt["summary"]["final_score"], *(receipt["summary"]["subsets"][k]["accuracy"] for k in SUBSETS)]


def summarize(root, budget):
    reference_plan = read(COMBO / "preflight.json")
    config = read(COMBO / "results/B-s1-100.json")["config"]
    print("# Iso-FLOP model size sweep\n")
    print("The 20/40/40 FineWeb/FineMath/CodeParrot bases use the same source builds, seed 42, "
          "a 512 × 1,024 global batch, full attention, and a 0.25 pretraining warmdown. "
          "Combo B uses SFT seeds 1, 2 and 42, a 2,220-update parent schedule, and a "
          "150-update tail schedule stopped at 100. The d14 and d16 parent runs stop at their budget caps.\n")
    print("| Depth | Width | Total params | Scaling params | Positions | Positions / scaling param | Pretrain FLOPs | Parent cap | FineWeb BPB | FineMath BPB | CodeParrot BPB | Tail 75 | Tail 100 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    probe_digests = None
    all_scores = {}
    rows = []
    intervals = []
    for depth in DEPTHS:
        plan = budget[depth]
        bpb_path = root / f"{depth}-bpb.json"
        bpb = ["Pending"] * 3
        if bpb_path.is_file():
            probe = read(bpb_path)
            assert probe["model"] == f"base:{depth}:{plan['base_step']}"
            assert (probe["positions_per_domain"], probe["world_size"], probe["seq_len"], probe["device_batch_size"]) == (10_485_760, 4, 1024, 8)
            domains = probe["domains"]
            assert {k: v["val_sha256"] for k, v in domains.items()} == budget["held_out_sha256"]
            digests = {k: v["positions_sha256_by_rank"] for k, v in domains.items()}
            if probe_digests is not None:
                assert probe_digests == digests, "BPB positions differ across arms"
            probe_digests = digests
            bpb = [f"{domains[k]['bpb']:.6f}" for k in ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")]
        averages = []
        out = (W4 if depth in ("d12", "d14") else root) / depth
        for step in (75, 100):
            group = []
            reference = []
            for seed in SEEDS:
                stem = out / f"results/B-s{seed}-{step}"
                if not all(stem.with_suffix(suffix).is_file() for suffix in (".json", ".predictions.jsonl")):
                    continue
                plan = depth_plan(root, depth, budget)
                parent_step, parent_ledger = verify_parent(out, depth, seed, plan)
                ledger = verify_tail(out, seed, plan, parent_step, parent_ledger, step)
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    config, ledger["train_flops"])
                assert result[0]["model"] == f"sft:B-s{seed}:{step}"
                group.append(result)
                ref = COMBO / "results" / stem.name
                reference_total = reference_plan["parents"][str(seed)]["ledger"]["train_flops"]
                reference_total += reference_plan["parents"][str(seed)]["tail_flops_at_100"] * step / 100
                reference.append(evaluation(ref.with_suffix(".json"), ref.with_suffix(".predictions.jsonl"),
                                            config, reference_total))
                values = " | ".join(f"{v:.2%}" for v in score_row(result))
                sft_flops = sum(s["flops"] for s in ledger["stages"][1:])
                rows.append(f"| {depth} | {step} | {seed} | {parent_step:,} | {values} | {sft_flops:.12e} | {ledger['train_flops']:.12e} |")
            if len(group) == len(SEEDS):
                stats = run_stats(group)
                delta = compare(group, reference)
                values = " | ".join(f"{stats['means'][k]:.2f}%" for k in SUBSETS)
                rows.append(f"| {depth} | {step} | Mean |  | {stats['mean_pct']:.2f}% | {values} |  |  |")
                ci = [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in (delta["item_ci_pp"], delta["seed_ci_pp"])]
                intervals.append(f"| {depth} | {step} | {delta['mean_pp']:+.2f} | {' | '.join(ci)} | {stats['seed_sd_pp']:.2f} |")
                averages.append(f"{stats['mean_pct']:.2f}%")
                all_scores[depth, step] = stats["mean_pct"]
            else:
                averages.append(f"Pending ({len(group)}/3)")
        print(f"| {depth} | {plan['width']} | {plan['total_params']:,} | {plan['scaling_params']:,} | "
              f"{plan['positions']:,} | {plan['positions'] / plan['scaling_params']:.2f} | "
              f"{plan['pretrain_flops_exact']:.12e} | {plan['parent_stop_cap']:,} | {' | '.join(bpb + averages)} |")
    print("\nThe course planner counts Transformer matrices plus the LM head as scaling parameters. "
          "Each BPB domain uses 10,485,760 held-out positions using the same tokenizer, packing and four-rank layout. "
          "Packed input and target hashes are verified across the completed probes. RL and data selection use 0 FLOPs.\n")
    if rows:
        print("| Depth | Tail updates | SFT seed | Parent updates | Official | Arithmetic | GSM8K easy | Python math | MBPP easy | SFT FLOPs | Total FLOPs |")
        print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        print("\n".join(rows))
    if intervals:
        print("\nDeltas use the same tail checkpoint and SFT seeds on the FineWeb d12 reference. "
              "The paired 95% item intervals resample within subsets. The paired 95% seed intervals use "
              "three SFT seed deltas and do not estimate pretraining-seed variance.\n")
        print("| Depth | Tail updates | Delta (pp) | Item interval (pp) | Seed interval (pp) | Seed SD (pp) |")
        print("|---|---:|---:|---:|---:|---:|")
        print("\n".join(intervals))
    if len(all_scores) == 8:
        for step in (75, 100):
            best = max(DEPTHS, key=lambda depth: all_scores[depth, step])
            print(f"\nAt tail update {step}, {best} has the highest observed mean, {all_scores[best, step]:.2f}%.")
        print("\nThe curve measures one pretraining seed per depth and the stated budget-constrained SFT recipe. "
              "The d14 and d16 SFT histories differ in length, so the score curve does not isolate the effect of model size from that allocation.")
    else:
        print("\nThe best observed size remains pending until all four three-seed results are available.")


if __name__ == "__main__":
    action, directory, *args = sys.argv[1:]
    root = Path(directory)
    budget = read(root / "budget-preflight.json")
    if action == "summarize":
        summarize(root, budget)
    else:
        depth, *seed_arg = args
        if action == "step":
            print(budget[depth]["base_step"])
        else:
            plan = depth_plan(root, depth, budget)
            if action == "sft-plan":
                print(plan["base_step"], plan["parent_stop_cap"])
            elif action != "base":
                seed, = seed_arg
                out = root / depth
                parent_step, ledger = verify_parent(out, depth, seed, plan)
                if action == "parent-step":
                    print(parent_step)
                elif action == "tail":
                    for tail_step in (75, 100):
                        verify_tail(out, seed, plan, parent_step, ledger, tail_step)
                else:
                    raise ValueError(action)
