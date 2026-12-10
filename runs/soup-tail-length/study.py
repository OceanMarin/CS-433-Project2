"""Verify, build, gate, publish, and collect W59 split2 tail-length soups on W2."""

from fractions import Fraction
import json
from math import isclose
import os
from pathlib import Path
from statistics import stdev
import sys

import numpy as np

from combo_reference import SUBSETS, evaluation
from scripts.evaluate import OFFICIAL_CONFIG
from w38_reference import BASE_MIX, CAP, POSITIONS, TAIL_MIX, verify_base
from w41_soup import BASE_SHA as W2_SHA
from w41_soup import average, ckpt, fingerprint, metadata, read, sha, stages, union_stage_records, write
from w44_reference import runtime


W38 = Path(os.environ["W59_W38"])
W41B = Path(os.environ["W59_W41B"])
W42 = Path(os.environ["W59_W42"])
W50 = Path(os.environ["W59_W50"])
W51 = Path(os.environ["W59_W51"])
W51B = Path(os.environ["W59_W51B"])
W52 = Path(os.environ["W59_W52"])
W52B = Path(os.environ["W59_W52B"])
W58 = Path(os.environ["W59_W58"])
ARCHIVE = Path(os.environ["W59_ARCHIVE"])

FLOPS_PER_POSITION = 1_139_543_640
RATE = POSITIONS * FLOPS_PER_POSITION  # 112,021,697,986,560
BASE_FLOPS = 2_830_116_177_932_451_840
BRANCH_UPDATES = 758
SOUP_UPDATES = 2 * BRANCH_UPDATES  # 1,516
INGREDIENT_FLOPS = BASE_FLOPS + BRANCH_UPDATES * RATE  # 2,915,028,625,006,264,320
SOUP_FLOPS = BASE_FLOPS + SOUP_UPDATES * RATE  # 2,999,941,072,080,076,800

GATE = Fraction(50, 100)
PM = "code/python_math"
SUBSET_KEYS = ("math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy")
LABELS = ("Overall", "Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")

ARMS = (
    {"arm": "t35", "P": 723, "L": 35},
    {"arm": "t100", "P": 658, "L": 100},
    {"arm": "t150", "P": 608, "L": 150},
)
for _spec in ARMS:
    _spec["horizon"] = round(Fraction(2220 * _spec["P"], 1416))
    _spec["tail_horizon"] = max(150, _spec["L"])
ARM_BY_NAME = {spec["arm"]: spec for spec in ARMS}


def out_dir(root, tag):
    return root / "runs" / tag


def exact(meta, expected):
    records = stages(meta)
    total = sum(int(record["flops"]) for record in records)
    assert total == int(meta["compute_ledger"]["train_flops"]) == expected <= CAP
    assert len({record["uid"] for record in records}) == len(records)
    return total


def score(plan, stem, model, flops):
    report, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                plan["eval_config"], flops)
    assert (report["suite"], report["model"]) == ("data/val", model)
    assert report["budget"]["rl_flops"] == report["budget"]["data_flops"] == 0
    assert {key: sorted(rows) for key, rows in groups.items()} == plan["item_ids"]
    return report, groups


def w52_reference(plan, reps=(1, 2, 3)):
    return [
        score(plan, W52 / "results" / f"split2-t50-r{rep:02}", f"sft:split2-t50-r{rep:02}:0", SOUP_FLOPS)
        for rep in reps
        if (W52 / "results" / f"split2-t50-r{rep:02}.done").is_file()
    ]


def used_seeds():
    seeds = set()
    for path in (
        W41B / "budget.json",
        W51 / "plan.json",
        W51B / "plan.json",
        W52 / "plan.json",
        W52B / "plan.json",
        W58 / "preflight.json",
    ):
        if not path.is_file():
            continue
        data = read(path)
        for branch in data.get("branches", []):
            seeds.add(branch["seed"])
        for recipe in data.get("recipes", []):
            for key in ("seeds", "parent_seeds", "tail_seeds"):
                if key in recipe:
                    seeds.update(recipe[key])
            for tail in recipe.get("tails", []):
                if "seed" in tail:
                    seeds.add(tail["seed"])
    return seeds


def preflight(root):
    import torch
    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig

    w50_plan = read(W50 / "preflight.json")
    w38_plan = read(W38 / "preflight.json")
    assert w50_plan["eval_config"] == w38_plan["eval_config"] == OFFICIAL_CONFIG
    assert {key: len(ids) for key, ids in w50_plan["item_ids"].items()} == SUBSETS
    assert sum(SUBSETS.values()) == 638

    with torch.device("meta"):
        model = GPT(GPTConfig(**w50_plan["model"]))
    assert model.estimate_flops() == FLOPS_PER_POSITION
    assert RATE == POSITIONS * FLOPS_PER_POSITION
    assert SOUP_FLOPS == 2_999_941_072_080_076_800 <= CAP

    base_ledger = verify_base(root, w50_plan, "w2")
    base_cp = root / "nanochat/base_checkpoints/w2/model_004737.pt"
    base_info = fingerprint(base_cp, {})
    assert base_info["sha256"] == W2_SHA
    assert exact({"compute_ledger": base_ledger}, BASE_FLOPS) == BASE_FLOPS

    assert fingerprints(["gsm8k", "mbpp", "tinygsm", "metamathqa"], "sft") == w38_plan["sft"]
    assert fingerprints(["gsm8k", "mbpp", "tinygsm"], "sft") == w38_plan["tail_data"]
    sel512 = read(root / "selection/512.json")
    assert {k: len(v) for k, v in sel512.items()} == {
        "gsm8k": 7100, "mbpp": 444, "tinygsm": 298023, "metamathqa": 231579,
    }

    for spec in ARMS:
        assert spec["P"] + spec["L"] == BRANCH_UPDATES
        assert 2 * (spec["P"] + spec["L"]) == SOUP_UPDATES

    existing = used_seeds()
    recipes = []
    for rep in (1, 2, 3):
        for arm_idx, spec in enumerate(ARMS):
            block = 82_000 + 100 * rep + 10 * arm_idx
            parent_seeds = [block + 1, block + 2]
            tail_seeds = [block + 3, block + 4]
            assert not existing.intersection(parent_seeds + tail_seeds)
            existing.update(parent_seeds + tail_seeds)
            recipes.append({
                "slot": len(recipes),
                "tag": f"{spec['arm']}-r{rep:02}",
                "arm": spec["arm"],
                "replicate": rep,
                "parent_seeds": parent_seeds,
                "tail_seeds": tail_seeds,
                "flops": SOUP_FLOPS,
            })

    plan = {
        "model": w50_plan["model"],
        "eval_config": OFFICIAL_CONFIG,
        "item_ids": w50_plan["item_ids"],
        "runtime": w50_plan["runtime"],
        "base_ledger": base_ledger,
        "base_input": base_info,
        "sft_data": w38_plan["sft"],
        "tail_data": w38_plan["tail_data"],
        "selection_512_sha256": sha(root / "selection/512.json"),
        "arms": {spec["arm"]: spec for spec in ARMS},
        "recipes": recipes,
        "soup_flops": SOUP_FLOPS,
        "ingredient_flops": INGREDIENT_FLOPS,
    }

    refs2 = w52_reference(plan, reps=(1, 2))
    assert len(refs2) == 2
    refs3 = w52_reference(plan, reps=(1, 2, 3))
    plan["w52_r12_mean"] = float(np.mean([r["summary"]["final_score"] for r, _ in refs2]))
    plan["w52_all_mean"] = float(np.mean([r["summary"]["final_score"] for r, _ in refs3]))
    return plan


def verify_stage(directory, tag, *, step, horizon, shape, lr, source, mix, data_fps, inherited,
                 seed, plan, expected_flops):
    assert runtime(directory, tag) == plan["runtime"], (directory, tag)
    log_text = (directory / f"{tag}.log").read_text()
    assert f"SFT seed: {seed};" in log_text, (directory, tag)
    path = ckpt(directory, tag, step)
    meta = read(metadata(path))
    ledger = meta["compute_ledger"]
    assert ledger["stages"][:-1] == inherited["stages"]
    stage = ledger["stages"][-1]
    assert meta["model_config"] == plan["model"] and meta["step"] == stage["step"] == step
    assert (stage["stage"], stage["model_tag"], stage["parent"], stage["mixture"]) == (
        "sft", tag, source, mix,
    )
    assert stage["data"]["sft"] == data_fps
    assert stage["tokens"] == step * POSITIONS
    assert stage["flops"] == float(step * RATE)
    assert [meta[k] for k in ("max_seq_len", "device_batch_size", "batch_size")] == list(shape)
    args = meta["user_config"]
    assert (args["num_iterations"], args["load_optimizer"], args["stop_after"],
            args["init_lr_frac"], args["warmdown_ratio"], args["warmup_ratio"]) == (
                horizon, 0, step, lr, 0.5, 0.0,
            )
    if tag.startswith("tail"):
        assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    exact(meta, expected_flops)
    return path, meta


def build_soup(root, plan, slot):
    import torch

    recipe = plan["recipes"][slot]
    tag = recipe["tag"]
    arm = recipe["arm"]
    spec = plan["arms"][arm]
    out = out_dir(root, tag)

    parent_infos = []
    tail_paths = []
    tail_metas = []
    for idx in range(2):
        n = idx + 1
        p_seed = recipe["parent_seeds"][idx]
        t_seed = recipe["tail_seeds"][idx]
        p_path, p_meta = verify_stage(
            out, f"parent{n}",
            step=spec["P"], horizon=spec["horizon"],
            shape=(512, 12, 192),
            lr=0.8, source="base:w2:4737", mix=BASE_MIX,
            data_fps=plan["sft_data"], inherited=plan["base_ledger"],
            seed=p_seed, plan=plan, expected_flops=BASE_FLOPS + spec["P"] * RATE,
        )
        t_path, t_meta = verify_stage(
            out, f"tail{n}",
            step=spec["L"], horizon=spec["tail_horizon"],
            shape=(192, 32, 512),
            lr=0.4, source=f"sft:parent{n}:{spec['P']}", mix=TAIL_MIX,
            data_fps=plan["tail_data"], inherited=p_meta["compute_ledger"],
            seed=t_seed, plan=plan, expected_flops=INGREDIENT_FLOPS,
        )
        score(plan, out / f"tail{n}", f"sft:tail{n}:{spec['L']}", INGREDIENT_FLOPS)
        parent_infos.append({**fingerprint(p_path, {}), "seed": p_seed})
        tail_paths.append(t_path)
        tail_metas.append(t_meta)

    ledger = union_stage_records(tail_metas, False)
    assert len(ledger) == 5
    target = ckpt(out, tag, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "step": 0,
        "model_config": plan["model"],
        "compute_ledger": {"stages": ledger, "train_flops": SOUP_FLOPS},
    }
    exact(meta, SOUP_FLOPS)
    temp = target.with_suffix(".pt.tmp")
    torch.save(average(tail_paths), temp)
    temp.replace(target)
    meta["weight_average"] = {
        "recipe": arm,
        "tag": tag,
        "sha256": sha(target),
        "train_flops_exact": SOUP_FLOPS,
        "ancestry": [plan["base_input"], *parent_infos],
        "ingredients": [
            {
                **fingerprint(path, {}),
                "seed": t_seed,
                "weight_numerator": 1,
                "weight_denominator": 2,
            }
            for path, t_seed in zip(tail_paths, recipe["tail_seeds"], strict=True)
        ],
    }
    write(metadata(target), meta)
    print(f"{tag}: {SOUP_FLOPS:,} FLOPs", flush=True)


def publish(root, plan, slot):
    recipe = plan["recipes"][slot]
    tag = recipe["tag"]
    out = out_dir(root, tag)
    source = ckpt(out, tag, 0)
    meta = read(metadata(source))
    exact(meta, SOUP_FLOPS)
    report, _ = score(plan, out / "soup", f"sft:{tag}:0", SOUP_FLOPS)
    pm_acc = report["summary"]["subsets"][PM]["accuracy"]
    if pm_acc < 0.55:
        print(f"FLAG Python Math < 55%: {tag} scored {pm_acc:.2%}", flush=True)

    destination = ARCHIVE / tag
    destination.mkdir(parents=True, exist_ok=True)
    hashes = []
    for original in (source, metadata(source)):
        target = destination / original.name
        if not target.exists():
            target.hardlink_to(original)
        assert not target.is_symlink() and target.samefile(original)
        hashes.append(f"{sha(target)}  {target.name}\n")
    receipt = destination / "SHA256SUMS"
    temp = receipt.with_suffix(".tmp")
    temp.write_text("".join(hashes), encoding="utf-8")
    temp.replace(receipt)


def soup_score(root, plan, recipe):
    out = out_dir(root, recipe["tag"])
    if not (out / "done").is_file():
        return None
    meta = read(metadata(ckpt(out, recipe["tag"], 0)))
    exact(meta, SOUP_FLOPS)
    return score(plan, out / "soup", f"sft:{recipe['tag']}:0", SOUP_FLOPS)


def ingredient_scores(root, plan, recipe):
    out = out_dir(root, recipe["tag"])
    if not (out / "done").is_file():
        return None
    L = plan["arms"][recipe["arm"]]["L"]
    return [score(plan, out / f"tail{n}", f"sft:tail{n}:{L}", INGREDIENT_FLOPS) for n in (1, 2)]


def subset_matrix(runs):
    return np.asarray([[np.mean(list(groups[key].values())) for key in SUBSET_KEYS] for _, groups in runs])


def exact_mean(runs):
    total = Fraction(0)
    for _, groups in runs:
        for key in SUBSET_KEYS:
            vals = list(groups[key].values())
            total += Fraction(int(round(sum(vals))), len(vals))
    return total / (4 * len(runs))


def gate(root, plan):
    decisions = {}
    slots = []
    for r3 in plan["recipes"][6:]:
        arm = r3["arm"]
        panel = [soup_score(root, plan, r) for r in plan["recipes"][:6] if r["arm"] == arm]
        assert len(panel) == 2 and all(p is not None for p in panel), f"Missing screen scores for {arm}"
        mean = exact_mean(panel)
        passed = mean >= GATE
        decisions[arm] = {
            "mean": float(mean),
            "exact_fraction": str(mean),
            "passed": passed,
            "extend_slot": r3["slot"],
        }
        if passed:
            slots.append(str(r3["slot"]))
    write(root / "gate.json", decisions)
    print(",".join(slots))


def item_intervals(runs, ref_runs):
    rng = np.random.default_rng(433)
    subset_means = []
    for key in SUBSET_KEYS:
        ids = sorted(runs[0][1][key])
        arm_mat = np.asarray([[groups[key][i] for i in ids] for _, groups in runs], dtype=float)
        ref_mat = np.asarray([[groups[key][i] for i in ids] for _, groups in ref_runs], dtype=float)
        diff = arm_mat.mean(axis=0) - ref_mat.mean(axis=0)
        idx = rng.integers(0, len(diff), size=(20_000, len(diff)))
        subset_means.append(diff[idx].mean(axis=1))
    overall_draws = np.mean(subset_means, axis=0)
    return [np.percentile(overall_draws, [2.5, 97.5])] + [
        np.percentile(m, [2.5, 97.5]) for m in subset_means
    ]


def collect(root, plan):
    refs_all = w52_reference(plan, reps=(1, 2, 3))
    refs_r12 = w52_reference(plan, reps=(1, 2))
    ref_mat = subset_matrix(refs_all)
    ref_overall = ref_mat.mean(axis=1)
    ref_means = np.concatenate([[ref_overall.mean()], ref_mat.mean(axis=0)])
    r12_mat = subset_matrix(refs_r12)
    r12_means = np.concatenate([[r12_mat.mean(axis=1).mean()], r12_mat.mean(axis=0)])

    gate_file = root / "gate.json"
    decisions = read(gate_file) if gate_file.is_file() else {}
    by_arm = {spec["arm"]: [] for spec in ARMS}
    ing_by_arm = {spec["arm"]: [] for spec in ARMS}
    rows = []
    pending = []
    for recipe in plan["recipes"]:
        tag, arm = recipe["tag"], recipe["arm"]
        res = soup_score(root, plan, recipe)
        if res is None:
            skipped = recipe["replicate"] == 3 and arm in decisions and not decisions[arm]["passed"]
            status = "Screened out" if skipped else "Pending"
            if not skipped:
                pending.append(tag)
            rows.append([tag, str(recipe["parent_seeds"]), str(recipe["tail_seeds"]),
                         status, status, *([status] * 5), "—"])
            continue
        by_arm[arm].append(res)
        ings = ingredient_scores(root, plan, recipe)
        ing_by_arm[arm].extend(ings)
        ing_overall = [f"{subset_matrix([ing])[0].mean():.2%}" for ing in ings]
        mat = subset_matrix([res])[0]
        vals = [mat.mean(), *mat]
        flag = "FLAG" if mat[2] < 0.55 else "Pass"
        rows.append([tag, str(recipe["parent_seeds"]), str(recipe["tail_seeds"]),
                     *ing_overall, *(f"{v:.2%}" for v in vals), flag])

    print("# W59 split2 tail-length curve on W2 base\n")
    print("Pending — " + (", ".join(pending) if pending else "none") + ".\n")
    print(f"Reference comparator W52 `w2-split2-t50`: full three-replicate (`r01–r03`) mean **{ref_means[0]:.2%}** "
          f"(SD {100 * stdev(ref_overall):.2f} pp; subsets {', '.join(f'{x:.2%}' for x in ref_means[1:])}); "
          f"screen two-replicate (`r01–r02`) mean **{r12_means[0]:.2%}**.\n")

    print("## Per-soup and single-lineage ingredient results\n")
    print("| Soup | Parent seeds | Tail seeds | Tail 1 | Tail 2 | Soup Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Python Math <55% |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for i, m in enumerate(ref_mat, 1):
        vals = [m.mean(), *m]
        flag = "FLAG" if m[2] < 0.55 else "Pass"
        print(f"| W52 split2-t50-r{i:02} | — | — | — | — | " + " | ".join(f"{v:.2%}" for v in vals) + f" | {flag} |")
    for row in rows:
        print("| " + " | ".join(row) + " |")

    print("\n## Arm summaries vs W52 split2-t50\n")
    print("| Arm | n | Metric | Soup Mean | Ingredient Mean | Δ vs W52 all3 (pp) | Paired item CI vs all3 | Δ vs W52 r12 (pp) | Paired item CI vs r12 | Soup SD (pp) | Python Math <55% |")
    print("|---|---:|---|---:|---:|---:|---|---:|---|---:|---|")
    for spec in ARMS:
        arm = spec["arm"]
        panel = by_arm[arm]
        if not panel:
            continue
        mat = subset_matrix(panel)
        overall = mat.mean(axis=1)
        means = np.concatenate([[overall.mean()], mat.mean(axis=0)])
        ing_mat = subset_matrix(ing_by_arm[arm])
        ing_means = np.concatenate([[ing_mat.mean(axis=1).mean()], ing_mat.mean(axis=0)])
        cis_all = item_intervals(panel, refs_all)
        cis_r12 = item_intervals(panel, refs_r12)
        n = len(panel)
        flagged = sum(mat[:, 2] < 0.55)
        pm_flag = f"FLAG ({flagged}/{n})" if flagged else f"Pass (0/{n})"
        for i, label in enumerate(LABELS):
            lo_a, hi_a = 100 * cis_all[i]
            lo_r, hi_r = 100 * cis_r12[i]
            col = mat[:, i - 1] if i > 0 else overall
            sd = f"{100 * stdev(col):.2f}" if n >= 2 else "—"
            d_all = 100 * (means[i] - ref_means[i])
            d_r12 = 100 * (means[i] - r12_means[i])
            print(f"| {arm} | {n} | {label} | {means[i]:.2%} | {ing_means[i]:.2%} | {d_all:+.2f} | [{lo_a:+.2f}, {hi_a:+.2f}] | "
                  f"{d_r12:+.2f} | [{lo_r:+.2f}, {hi_r:+.2f}] | {sd} | {pm_flag if i == 0 else '—'} |")

    print("\n## Extension gate (>= 50.0%)\n")
    for spec in ARMS:
        arm = spec["arm"]
        if arm in decisions:
            d = decisions[arm]
            print(f"- **{arm}**: {d['mean']:.2%} ({'PASSED -> r03' if d['passed'] else 'SCREENED OUT'})")
        else:
            print(f"- **{arm}**: pending two screen soups")

    print("\n## Exact checkpoint ledger\n")
    print(f"- Base `w2` (4,737 updates): {BASE_FLOPS:,} FLOPs")
    print(f"- Single branch (P + L = 758 updates): {INGREDIENT_FLOPS:,} FLOPs")
    print(f"- `split2` soup (2 × 758 = 1,516 updates): **{SOUP_FLOPS:,} FLOPs** (<= 3e18 strict cap)\n")

    receipts = sorted(ARCHIVE.glob("*/SHA256SUMS"))
    if receipts:
        print("## Published SHA-256 receipts\n")
        for receipt in receipts:
            for line in receipt.read_text().splitlines():
                digest, name = line.split()
                print(f"- `{digest}` `{receipt.parent / name}`")
        print()

    if (root / "jobs.psv").is_file():
        print("## Kuma accounting\n\n```text")
        print((root / "jobs.psv").read_text().rstrip())
        print("```")


def main():
    action, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "preflight":
        print(json.dumps(preflight(root), indent=2))
        return
    plan = read(root / "preflight.json")
    if action == "parameters":
        recipe = plan["recipes"][int(args[0])]
        spec = plan["arms"][recipe["arm"]]
        p1, p2 = recipe["parent_seeds"]
        t1, t2 = recipe["tail_seeds"]
        print(recipe["tag"], recipe["arm"], recipe["replicate"], p1, p2, t1, t2,
              spec["P"], spec["horizon"], spec["L"], spec["tail_horizon"])
    elif action == "build":
        build_soup(root, plan, int(args[0]))
    elif action == "publish":
        publish(root, plan, int(args[0]))
    elif action == "gate":
        gate(root, plan)
    elif action == "collect":
        collect(root, plan)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
