"""Collect W47 Stage A pilot, gate decision, exactness proofs, and Stage B SFT evaluations."""

from pathlib import Path
import sys

from combo_reference import SEEDS, SUBSETS, compare, evaluation, run_stats
from model_variant import ARMS
from verify import FINAL, MIXTURE, SFT_EXTEND_SEEDS, pilot_table, read, sft_meta, verify_base

TAILS = (25, 75)
ALL_SEEDS = (*SEEDS, *SFT_EXTEND_SEEDS)


def row(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def head(*cells):
    row(*cells)
    row(*("---" for _ in cells))


def scores(root, arm, config, seed_list=ALL_SEEDS):
    runs = {}
    out = root / "full" / arm
    if (out / "base.done").is_file():
        verify_base(root, "full", arm)
    for step in TAILS:
        for seed in seed_list:
            if not (out / "results" / f"completed-{seed}").is_file():
                continue
            stem = out / "results" / f"stacked-tail-s{seed}-{step}"
            ledger = sft_meta(root, arm, seed, step)
            result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                config, ledger["train_flops"])
            receipt, _ = result
            assert receipt["model"] == f"sft:stacked-tail-s{seed}:{step}"
            for key, stage in (("pretrain_flops", "base_train"), ("sft_flops", "sft"), ("rl_flops", "rl")):
                assert receipt["budget"][key] == sum(s["flops"] for s in ledger["stages"] if s["stage"] == stage)
            runs[step, seed] = result
    return runs


def print_seed_table(results, full_arms, seed_group, label):
    print(f"\n## Stage B official validation ({label})\n")
    head("Architecture", "Tail", "SFT seed", "Official", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy", "Total FLOPs")
    complete = {}
    for arm in full_arms:
        runs = results[arm]
        complete[arm] = {}
        for step in TAILS:
            for seed in seed_group:
                if (step, seed) not in runs:
                    continue
                receipt, _ = runs[step, seed]
                summary = receipt["summary"]
                row(arm, step, seed, f'{100 * summary["final_score"]:.2f}%',
                    *(f'{100 * summary["subsets"][k]["accuracy"]:.2f}%' for k in SUBSETS),
                    f'{receipt["budget"]["total_flops"]:.12e}')
            if all((step, seed) in runs for seed in seed_group):
                trio = [runs[step, seed] for seed in seed_group]
                stats = run_stats(trio)
                complete[arm][step] = trio, stats
                row(arm, step, "Mean", f'{stats["mean_pct"]:.2f}%',
                    *(f'{stats["means"][k]:.2f}%' for k in SUBSETS), f'{trio[0][0]["budget"]["total_flops"]:.12e}')
    return complete


def print_paired_table(complete, candidates, label):
    print(f"\n## Paired changes vs fresh w2 control ({label}, pp)\n")
    head("Contrast", "Tail", "Official Δ", "Item 95% CI", "SFT seed 95% CI", "Arithmetic Δ", "GSM8K Easy Δ", "Python Math Δ", "MBPP Easy Δ")
    for arm in candidates:
        for step in TAILS:
            if step not in complete.get(arm, {}) or step not in complete.get("w2", {}):
                continue
            left, left_stats = complete[arm][step]
            right, right_stats = complete["w2"][step]
            change = compare(left, right)
            intervals = [f"[{a:+.2f}, {b:+.2f}]" for a, b in (change["item_ci_pp"], change["seed_ci_pp"])]
            row(f"{arm} − w2", step, f'{change["mean_pp"]:+.2f}', *intervals,
                *(f'{left_stats["means"][k] - right_stats["means"][k]:+.2f}' for k in SUBSETS))


def main(root):
    config = read(FINAL / "results/t-s1-100.json")["config"]
    plan = read(root / "preflight.json")["arms"]
    gate_path = root / "gate.json"
    gate = read(gate_path) if gate_path.is_file() else None
    passing = gate["passing_arms"] if gate else []
    full_arms = gate["stage_b_arms"] if gate else []

    print("# W47 literature-backed d14 architecture screen\n")
    if gate is None:
        print("Gate status: Pending Stage A completion.\n")
    elif not passing:
        print("Gate status: No candidate arm passed the pre-registered Stage A BPB gate.\n")
    else:
        print(f"Gate status: Passing arms advancing to Stage B: {', '.join(passing)} (paired with fresh w2 control).\n")

    print("## Stage A pilot BPB, exactness, and gate\n")
    head("Architecture", "Updates", "FLOPs", "FineWeb BPB", "FineMath BPB", "CodeParrot BPB",
         "Combined FM+CP gain", "FineWeb Δ", "Gate", "Median pos/s", "Exactness (GPU)")
    pilots = pilot_table(root)
    for arm in ARMS:
        axes = [arm, plan[arm]["pilot_steps"], f'{plan[arm]["pilot_flops"]:.6e}']
        if arm not in pilots:
            row(*axes, *(("Pending",) * 8))
            continue
        pilot = pilots[arm]
        s = pilot["sources"]
        if arm == "w2":
            comb, fw_d, g_str = "—", "—", "Control"
        elif gate and arm in gate["decisions"]:
            d = gate["decisions"][arm]
            comb = f'{d["combined_math_code_gain"]:+.6f}'
            fw_d = f'{d["fineweb_loss"]:+.6f}'
            g_str = "PASS" if d["passed"] else "FAIL"
        else:
            w2s = pilots["w2"]["sources"] if "w2" in pilots else None
            if w2s:
                comb = f'{(w2s["finemath_fullbudget"] - s["finemath_fullbudget"]) + (w2s["codeparrot_fullbudget"] - s["codeparrot_fullbudget"]):+.6f}'
                fw_d = f'{s["fineweb"] - w2s["fineweb"]:+.6f}'
            else:
                comb, fw_d = "Pending", "Pending"
            g_str = "Pending"
        exact = read(root / "pilot" / arm / "exactness.json")
        ex_str = f'{exact["batched_exact_matches"]}/{exact["num_prompts"]} exact'
        row(*axes, *(f'{s[n]:.6f}' for n in MIXTURE), comb, fw_d, g_str,
            f'{pilot["tokens_per_second"]:,.0f}', ex_str)

    if not full_arms:
        print("\nStage B pending or skipped.")
        return

    print("\n## Stage B full-screen BPB\n")
    head("Architecture", "Updates", "FineWeb BPB", "FineMath BPB", "CodeParrot BPB", "Exactness (GPU)")
    prior = root / "pilot/w2/bpb.json"
    for arm in full_arms:
        path = root / "full" / arm / "bpb.json"
        if not path.is_file():
            row(arm, plan[arm]["full_steps"], "Pending", "Pending", "Pending", "Pending")
            continue
        bpb, reference = read(path), read(prior)
        assert bpb["step"] == plan[arm]["full_steps"]
        assert bpb["positions_per_source"] == reference["positions_per_source"]
        for name in MIXTURE:
            for key in ("fingerprint", "bytes_by_global_batch", "ordered_token_digests_by_rank"):
                assert bpb["sources"][name][key] == reference["sources"][name][key]
        exact = read(root / "full" / arm / "exactness.json")
        assert exact["all_exact"] is True
        row(arm, plan[arm]["full_steps"], *(f'{bpb["sources"][name]["bpb"]:.6f}' for name in MIXTURE),
            f'{exact["batched_exact_matches"]}/{exact["num_prompts"]} exact')

    results = {arm: scores(root, arm, config) for arm in full_arms}
    complete_init = print_seed_table(results, full_arms, SEEDS, "W34 stacked SFT, strict deterministic, seeds 1/2/42")
    print_paired_table(complete_init, passing, "seeds 1/2/42")

    sft_gate_path = root / "sft-gate.json"
    print("\n## SFT +1.0 pp extension gate (tail 25, seeds 1/2/42 -> seeds 3/4/5)\n")
    if not sft_gate_path.is_file():
        print("Extension gate: Pending initial 3-seed SFT completion.")
    else:
        sft_gate = read(sft_gate_path)
        ext_passing = sft_gate["passing_arms"]
        head("Candidate", "Tail-25 Δ (pp)", "Item 95% CI", "Seed 95% CI", "Tail-75 Δ (pp)", "Decision")
        for arm in passing:
            d = sft_gate["decisions"][arm]
            row(arm, f'{d["tail25_delta_pp"]:+.2f}',
                f'[{d["tail25_item_ci_pp"][0]:+.2f}, {d["tail25_item_ci_pp"][1]:+.2f}]',
                f'[{d["tail25_seed_ci_pp"][0]:+.2f}, {d["tail25_seed_ci_pp"][1]:+.2f}]',
                f'{d["tail75_delta_pp"]:+.2f}', "EXTEND (seeds 3,4,5)" if d["passed"] else "STOP")
        if ext_passing:
            ext_arms = sft_gate["extend_arms"]
            complete_ext = print_seed_table(results, ext_arms, SFT_EXTEND_SEEDS, "extension seeds 3/4/5")
            print_paired_table(complete_ext, ext_passing, "seeds 3/4/5")
            complete_all = print_seed_table(results, ext_arms, ALL_SEEDS, "pooled seeds 1/2/42/3/4/5")
            if all(25 in complete_all.get(a, {}) for a in ext_arms):
                print("\n### Pooled 6-seed tail-25 summary\n")
                head("Arm", "6-seed mean", "Δ vs w2 (pp)", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")
                w2_stats = complete_all["w2"][25][1]
                for arm in ext_arms:
                    _, st = complete_all[arm][25]
                    delta = "—" if arm == "w2" else f'{st["mean_pct"] - w2_stats["mean_pct"]:+.2f}'
                    row(arm, f'{st["mean_pct"]:.2f}%', delta, *(f'{st["means"][k]:.2f}%' for k in SUBSETS))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
