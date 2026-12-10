"""Verify, build, gate, publish, and collect W56 heterogeneous-tail soups."""

import json
import os
from pathlib import Path
import sys

import numpy as np

from combo_reference import SUBSETS, evaluation
from scripts.evaluate import OFFICIAL_CONFIG
from w38_reference import BASE_MIX, CAP, POSITIONS, TAIL_MIX, verify_base, verify_checkpoint
from w41_soup import average, ckpt, fingerprint, metadata, read, sha, stages, union_stage_records, write
from w44_reference import paired, runtime


W38 = Path(os.environ["W56_W38"])
W44 = Path(os.environ["W56_W44"])
W50 = Path(os.environ["W56_W50"])
ARCHIVE = Path(os.environ["W56_ARCHIVE"])

BASE_SHA = "42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d"
MAGICODER_FINGERPRINT = "bd343186f6f0b3fc79b635a5477bd30f25e3c72a57829f75343e7dfcc6eb301d"
EARLY = (1, 2, 42)
LATE = (3, 4, 5)
SEEDS = EARLY + LATE
FLOPS_PER_POSITION = 1_139_543_640
FLOPS_PER_UPDATE = POSITIONS * FLOPS_PER_POSITION  # 112,021,697,986,560
BASE_FLOPS = 2_830_116_177_932_451_840
PARENT_FLOPS = 158_622_724_348_968_960
TAIL_FLOPS = 25 * FLOPS_PER_UPDATE  # 2,800,542,449,664,000
SOUP_FLOPS = BASE_FLOPS + PARENT_FLOPS + 3 * TAIL_FLOPS  # 2,997,140,529,630,412,800

SUBSET_LABELS = {
    "math/arithmetic": "Arithmetic",
    "math/gsm8k_easy": "GSM8K Easy",
    "code/python_math": "Python Math",
    "code/mbpp_easy": "MBPP Easy",
}
WEAK_SUBSETS = ("code/mbpp_easy", "math/gsm8k_easy")
PM = "code/python_math"

ARMS = {
    "hetero-calc-code": {
        "tailB": {"mix": "gsm8k:24,mbpp:4,tinygsm:0.125", "seq": 192, "micro": 32, "batch": 512, "magicoder": False},
        "tailC": {"mix": "gsm8k:8,mbpp:16,tinygsm:0.25", "seq": 192, "micro": 32, "batch": 512, "magicoder": False},
    },
    "hetero-magicoder": {
        "tailB": {"mix": TAIL_MIX, "seq": 192, "micro": 32, "batch": 512, "magicoder": False},
        "tailC": {"mix": f"{TAIL_MIX},magicoder:1", "seq": 512, "micro": 12, "batch": 192, "magicoder": True},
    },
    "hetero-seqlen": {
        "tailB": {"mix": TAIL_MIX, "seq": 256, "micro": 24, "batch": 384, "magicoder": False},
        "tailC": {"mix": TAIL_MIX, "seq": 384, "micro": 16, "batch": 256, "magicoder": False},
    },
}
ARM_ORDER = ("hetero-calc-code", "hetero-magicoder", "hetero-seqlen")


def source_dir(seed):
    if seed in EARLY:
        return W38 / "runs" / f"s123-stack512-short-s{seed}"
    return W50 / "runs" / f"control-s123-s{seed}"


def out_dir(root, arm, seed):
    return root / "runs" / f"{arm}-s{seed}"


def exact(meta, expected):
    records = stages(meta)
    total = sum(int(record["flops"]) for record in records)
    assert total == int(meta["compute_ledger"]["train_flops"]) == expected <= CAP
    assert len({record["uid"] for record in records}) == len(records)
    return total


def check_parent_and_tail_a(plan, seed):
    directory = source_dir(seed)
    assert (directory / "done").is_file(), directory
    for stage in ("parent", "tail"):
        assert runtime(directory, stage) == plan["runtime"], (directory, stage)
        assert f"SFT seed: {seed};" in (directory / f"{stage}.log").read_text()
    spec = plan["parent_spec"]
    parent = verify_checkpoint(directory, "parent", 1416, plan["base_ledger"], "base:s123:4737",
                               False, plan["w38_plan"], spec)
    exact(parent, BASE_FLOPS + PARENT_FLOPS)
    tail_a = verify_checkpoint(directory, "tail", 25, parent["compute_ledger"], "sft:parent:1416",
                               True, plan["w38_plan"], spec)
    exact(tail_a, BASE_FLOPS + PARENT_FLOPS + TAIL_FLOPS)
    return directory, parent, tail_a


def verify_new_tail(directory, tag, order_seed, parent_meta, plan, tail_spec):
    assert runtime(directory, tag) == plan["runtime"], (directory, tag)
    log_text = (directory / f"{tag}.log").read_text()
    assert f"SFT seed: {order_seed};" in log_text, (directory, tag)
    path = ckpt(directory, tag, 25)
    meta = read(metadata(path))
    ledger = meta["compute_ledger"]
    inherited = parent_meta["compute_ledger"]
    assert ledger["stages"][:-1] == inherited["stages"]
    stage = ledger["stages"][-1]
    assert meta["model_config"] == plan["model"] and meta["step"] == stage["step"] == 25
    assert (stage["stage"], stage["model_tag"], stage["parent"], stage["mixture"]) == (
        "sft", tag, "sft:parent:1416", tail_spec["mix"],
    )
    expected_sft = dict(plan["tail_data"])
    if tail_spec["magicoder"]:
        expected_sft["magicoder"] = plan["magicoder"]["fingerprint"]
        assert f"Magicoder selection: {plan['magicoder']['whole_rows']} rows;" in log_text
        assert meta["consumed_assistant_targets"].get("magicoder", 0) > 0
    else:
        assert "magicoder" not in meta["consumed_assistant_targets"]
    assert stage["data"]["sft"] == expected_sft
    assert stage["tokens"] == 25 * POSITIONS
    assert stage["flops"] == float(TAIL_FLOPS)
    seq, micro, batch = tail_spec["seq"], tail_spec["micro"], tail_spec["batch"]
    assert seq * batch == POSITIONS and seq * micro == 6144
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (seq, micro, batch)
    args = meta["user_config"]
    assert (args["num_iterations"], args["load_optimizer"], args["stop_after"],
            args["init_lr_frac"], args["warmdown_ratio"], args["warmup_ratio"]) == (150, 0, 25, 0.4, 0.5, 0.0)
    assert (args["embedding_lr"], args["unembedding_lr"], args["matrix_lr"]) == (0.3, 0.008, 0.02)
    exact(meta, BASE_FLOPS + PARENT_FLOPS + TAIL_FLOPS)
    return path, meta


def score(plan, stem, model, flops):
    report, groups = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                plan["eval_config"], flops)
    assert (report["suite"], report["model"]) == ("data/val", model)
    assert report["budget"]["rl_flops"] == report["budget"]["data_flops"] == 0
    assert {key: sorted(rows) for key, rows in groups.items()} == plan["item_ids"]
    return report, groups


def preflight(root):
    import torch
    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import get_tokenizer
    from tasks import registry

    w50_plan = read(W50 / "preflight.json")
    w44_plan = read(W44 / "preflight.json")
    w38_plan = read(W38 / "preflight.json")
    assert w50_plan["eval_config"] == w44_plan["eval_config"] == OFFICIAL_CONFIG
    assert {key: len(ids) for key, ids in w50_plan["item_ids"].items()} == SUBSETS
    assert sum(SUBSETS.values()) == 638

    with torch.device("meta"):
        model = GPT(GPTConfig(**w50_plan["model"]))
    assert model.estimate_flops() == FLOPS_PER_POSITION
    assert FLOPS_PER_UPDATE == POSITIONS * FLOPS_PER_POSITION
    assert SOUP_FLOPS == 2_997_140_529_630_412_800 <= CAP

    base_ledger = verify_base(root, w50_plan, "s123")
    base_cp = root / "nanochat/base_checkpoints/s123/model_004737.pt"
    base_info = fingerprint(base_cp, {})
    assert base_info["sha256"] == BASE_SHA
    assert exact({"compute_ledger": base_ledger}, BASE_FLOPS) == BASE_FLOPS

    manifest = read(root / "nanochat/data/sft/magicoder/manifest.json")
    assert manifest["fingerprint"] == MAGICODER_FINGERPRINT
    assert fingerprints(["magicoder"], "sft") == {"magicoder": MAGICODER_FINGERPRINT}
    selection = read(root / "selection/512.json")
    magicoder_indices = selection["magicoder"]
    assert len(magicoder_indices) == w44_plan["magicoder"]["whole_rows"] == 8567

    # Re-verify Magicoder complete-row selection at 192 and 512 positions.
    tokenizer = get_tokenizer()
    end = tokenizer.encode_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()
    mc_train, _ = registry.build_task("magicoder")
    fit_192 = 0
    rebuilt_512 = []
    for index in range(len(mc_train)):
        ids, mask = tokenizer.render_conversation(mc_train[index], max_tokens=514)
        if len(ids) <= 193 and ids[-1] == end:
            fit_192 += 1
        if len(ids) <= 513 and ids[-1] == end:
            assert ids[0] == bos and bos not in ids[1:] and mask[-1]
            rebuilt_512.append(index)
    assert rebuilt_512 == magicoder_indices
    assert fit_192 == 41

    for arm_name, spec in ARMS.items():
        for tail_key in ("tailB", "tailC"):
            t = spec[tail_key]
            assert t["seq"] * t["batch"] == POSITIONS
            assert t["seq"] * t["micro"] == 6144
            assert t["batch"] % t["micro"] == 0

    parent_spec = {**w50_plan["arms"]["s123/control"]}
    parent_spec["ledger"] = {
        str(k): int(v) for k, v in parent_spec["ledger"].items()
    }
    plan = {
        "model": w50_plan["model"],
        "eval_config": OFFICIAL_CONFIG,
        "item_ids": w50_plan["item_ids"],
        "runtime": w50_plan["runtime"],
        "base_ledger": base_ledger,
        "base_input": base_info,
        "tail_data": w38_plan["tail_data"],
        "sft": w38_plan["sft"],
        "parent_spec": parent_spec,
        "w38_plan": {
            "model": w50_plan["model"],
            "sft": w38_plan["sft"],
            "tail_data": w38_plan["tail_data"],
            "flops_per_position": FLOPS_PER_POSITION,
        },
        "magicoder": {
            **w44_plan["magicoder"],
            "fit_192_rows": fit_192,
            "selection_512_sha256": sha(root / "selection/512.json"),
        },
        "arms": ARMS,
        "soup_flops": SOUP_FLOPS,
        "sources": {},
        "w50_tails3_early": {},
    }

    for seed in SEEDS:
        directory, parent, tail_a = check_parent_and_tail_a(plan, seed)
        plan["sources"][str(seed)] = {
            "directory": str(directory),
            "parent": fingerprint(ckpt(directory, "parent", 1416), {}),
            "tailA": fingerprint(ckpt(directory, "tail", 25), {}),
        }

    # Verify W50 tails3 early control (s1, s2, s42).
    for seed in EARLY:
        soup_dir = W50 / "runs" / f"soups-s123-s{seed}"
        assert (soup_dir / "done").is_file()
        meta = read(metadata(ckpt(soup_dir, "tails3", 0)))
        exact(meta, SOUP_FLOPS)
        report, _ = score(plan, soup_dir / "tails3", "sft:tails3:0", SOUP_FLOPS)
        plan["w50_tails3_early"][str(seed)] = report["summary"]["final_score"]
    return plan


def verify_source(plan, seed):
    info = plan["sources"][str(seed)]
    for key in ("parent", "tailA"):
        entry = info[key]
        path = Path(entry["path"])
        assert sha(path) == entry["sha256"] and sha(metadata(path)) == entry["meta_sha256"]
    return info["directory"]


def build_soup(root, plan, arm, seed):
    import torch

    src = Path(verify_source(plan, seed))
    out = out_dir(root, arm, seed)
    parent_meta = read(metadata(ckpt(src, "parent", 1416)))
    path_a = ckpt(src, "tail", 25)
    meta_a = read(metadata(path_a))

    spec = plan["arms"][arm]
    path_b, meta_b = verify_new_tail(out, "tailB", 1000 + seed, parent_meta, plan, spec["tailB"])
    path_c, meta_c = verify_new_tail(out, "tailC", 2000 + seed, parent_meta, plan, spec["tailC"])

    ingredients = [path_a, path_b, path_c]
    metas = [meta_a, meta_b, meta_c]
    order_seeds = [seed, 1000 + seed, 2000 + seed]
    tail_specs = [
        {"mix": TAIL_MIX, "seq": 192, "micro": 32, "batch": 512, "magicoder": False},
        spec["tailB"],
        spec["tailC"],
    ]

    ledger = union_stage_records(metas, False)
    assert len(ledger) == 5
    target = ckpt(out, "soup", 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "step": 0,
        "model_config": plan["model"],
        "compute_ledger": {"stages": ledger, "train_flops": SOUP_FLOPS},
    }
    exact(meta, SOUP_FLOPS)
    temp = target.with_suffix(".pt.tmp")
    torch.save(average(ingredients), temp)
    temp.replace(target)
    meta["weight_average"] = {
        "recipe": arm,
        "sha256": sha(target),
        "train_flops_exact": SOUP_FLOPS,
        "ancestry": [plan["base_input"], plan["sources"][str(seed)]["parent"]],
        "ingredients": [
            {
                **fingerprint(path, {}),
                "order_seed": order_seed,
                "mixture": tspec["mix"],
                "max_seq_len": tspec["seq"],
                "device_batch_size": tspec["micro"],
                "batch_size": tspec["batch"],
                "weight_numerator": 1,
                "weight_denominator": 3,
            }
            for path, order_seed, tspec in zip(ingredients, order_seeds, tail_specs, strict=True)
        ],
    }
    write(metadata(target), meta)
    print(f"{arm} s{seed}: {SOUP_FLOPS:,} FLOPs", flush=True)


def publish(root, plan, arm, seed):
    out = out_dir(root, arm, seed)
    source = ckpt(out, "soup", 0)
    meta = read(metadata(source))
    exact(meta, SOUP_FLOPS)
    report, _ = score(plan, out / "soup", "sft:soup:0", SOUP_FLOPS)
    pm_acc = report["summary"]["subsets"][PM]["accuracy"]
    if pm_acc < 0.55:
        print(f"FLAG Python Math < 55%: {arm} s{seed} scored {pm_acc:.2%}", flush=True)

    destination = ARCHIVE / f"{arm}-s{seed}"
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


def w50_control_score(plan, seed):
    soup_dir = W50 / "runs" / f"soups-s123-s{seed}"
    if not (soup_dir / "done").is_file():
        return None
    return score(plan, soup_dir / "tails3", "sft:tails3:0", SOUP_FLOPS)


def arm_score(root, plan, arm, seed):
    out = out_dir(root, arm, seed)
    if not (out / "done").is_file():
        return None
    meta = read(metadata(ckpt(out, "soup", 0)))
    exact(meta, SOUP_FLOPS)
    return score(plan, out / "soup", "sft:soup:0", SOUP_FLOPS)


def subset_means(runs):
    return np.asarray([[100 * np.mean(list(groups[key].values())) for key in SUBSETS] for _, groups in runs])


def gate(root, plan):
    controls = [w50_control_score(plan, seed) for seed in EARLY]
    assert all(c is not None for c in controls)
    ctrl_vals = subset_means(controls)
    ctrl_overall = float(ctrl_vals.mean())
    ctrl_subsets = {k: float(ctrl_vals[:, i].mean()) for i, k in enumerate(SUBSETS)}

    decisions = {"control_tails3_early": {"overall": ctrl_overall, "subsets": ctrl_subsets}, "arms": {}}
    eligible_slots = []
    for arm_idx, arm in enumerate(ARM_ORDER):
        runs = [arm_score(root, plan, arm, seed) for seed in EARLY]
        assert all(r is not None for r in runs), f"Missing screen results for {arm}"
        vals = subset_means(runs)
        arm_overall = float(vals.mean())
        arm_subsets = {k: float(vals[:, i].mean()) for i, k in enumerate(SUBSETS)}
        overall_delta = arm_overall - ctrl_overall
        subset_deltas = {k: arm_subsets[k] - ctrl_subsets[k] for k in SUBSETS}
        passes_overall = overall_delta >= 0.5 - 1e-9
        passes_weak = (overall_delta >= -1e-9) and any(
            subset_deltas[k] >= 3.0 - 1e-9 for k in WEAK_SUBSETS
        )
        passed = passes_overall or passes_weak
        slots = [3 * arm_idx + i for i in range(len(LATE))]
        if passed:
            eligible_slots.extend(slots)
        decisions["arms"][arm] = {
            "overall": arm_overall,
            "overall_delta_pp": overall_delta,
            "subsets": arm_subsets,
            "subset_deltas_pp": subset_deltas,
            "passes_overall_0.5pp": passes_overall,
            "passes_weak_subset_3pp": passes_weak,
            "passed": passed,
            "extend_slots": slots,
        }
    write(root / "gate.json", decisions)
    print(",".join(map(str, eligible_slots)))


def fmt(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def collect(root, plan):
    panel = {}
    pending = []
    gate_file = root / "gate.json"
    decisions = read(gate_file) if gate_file.is_file() else None

    for seed in SEEDS:
        ctrl = w50_control_score(plan, seed)
        if ctrl is not None:
            panel["tails3", seed] = ctrl
        else:
            pending.append(f"w50-tails3/s{seed}")
        for arm in ARM_ORDER:
            if seed in LATE and decisions and not decisions["arms"][arm]["passed"]:
                continue
            res = arm_score(root, plan, arm, seed)
            if res is not None:
                panel[arm, seed] = res
            else:
                pending.append(f"{arm}/s{seed}")

    print("# W56 heterogeneous-tail soup validation\n")
    print("Pending — " + (", ".join(pending) if pending else "none") + ".\n")

    for title, seeds in (("Screen panel: seeds 1, 2, 42", EARLY),
                         ("Prospective panel: seeds 3, 4, 5", LATE),
                         ("Full panel: seeds 1, 2, 42, 3, 4, 5", SEEDS)):
        have_any = any(all((arm, s) in panel for s in seeds) for arm in ("tails3", *ARM_ORDER))
        if not have_any:
            continue
        print(f"## {title}\n")
        print("| Arm | Overall | Seed 95% CI | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Per-seed overall | Δ vs tails3 (pp) | Paired item CI | Paired seed CI | Python Math <55% |")
        print("|---|---:|---|---:|---:|---:|---:|---|---:|---|---|---|")
        ctrl_ready = all(("tails3", s) in panel for s in seeds)
        ctrl_runs = [panel["tails3", s] for s in seeds] if ctrl_ready else None
        for arm in ("tails3", *ARM_ORDER):
            if not all((arm, s) in panel for s in seeds):
                continue
            runs = [panel[arm, s] for s in seeds]
            vals = subset_means(runs)
            per_seed = vals.mean(axis=1)
            mean = per_seed.mean()
            crit = {3: 4.3026527297, 6: 2.5705818356}[len(seeds)]
            radius = crit * per_seed.std(ddof=1) / np.sqrt(len(seeds))
            subsets_str = " | ".join(f"{v:.2f}%" for v in vals.mean(axis=0))
            seed_str = ", ".join(f"{v:.2f}" for v in per_seed)
            pm_idx = list(SUBSETS).index(PM)
            flagged = [f"s{s}={vals[i, pm_idx]:.2f}%" for i, s in enumerate(seeds) if vals[i, pm_idx] < 55.0]
            flag_str = ", ".join(flagged) if flagged else "Pass"
            if arm == "tails3" or not ctrl_ready:
                comp_str = "— | — | —"
            else:
                delta, item_ci, seed_ci = paired(runs, ctrl_runs, SUBSETS)
                comp_str = f"{delta:+.2f} | {fmt(item_ci)} | {fmt(seed_ci)}"
            print(f"| {arm} | {mean:.2f}% | {fmt((mean - radius, mean + radius))} | {subsets_str} | {seed_str} | {comp_str} | {flag_str} |")

        if ctrl_ready:
            print("\n### Per-subset paired contrasts vs W50 tails3\n")
            print("| Arm | Subset | Mean (%) | Control (%) | Δ (pp) | Paired item 95% CI | Paired seed 95% CI |")
            print("|---|---|---:|---:|---:|---|---|")
            for arm in ARM_ORDER:
                if not all((arm, s) in panel for s in seeds):
                    continue
                runs = [panel[arm, s] for s in seeds]
                vals = subset_means(runs)
                ctrl_vals = subset_means(ctrl_runs)
                for i, (key, label) in enumerate(SUBSET_LABELS.items()):
                    delta, item_ci, seed_ci = paired(runs, ctrl_runs, [key])
                    print(f"| {arm} | {label} | {vals[:, i].mean():.2f}% | {ctrl_vals[:, i].mean():.2f}% | {delta:+.2f} | {fmt(item_ci)} | {fmt(seed_ci)} |")
        print()

    if decisions:
        print("## Extension gate (s1, s2, s42)\n")
        for arm in ARM_ORDER:
            d = decisions["arms"][arm]
            status = "PASSED" if d["passed"] else "SCREENED OUT"
            sub_str = ", ".join(f"{SUBSET_LABELS[k]} {d['subset_deltas_pp'][k]:+.2f}" for k in SUBSETS)
            print(f"- **{arm}** ({status}): {d['overall']:.2f}% ({d['overall_delta_pp']:+.2f} pp vs tails3); subsets: {sub_str}.")
        print()

    # Consumed Magicoder targets receipt
    mc_rows = []
    for seed in SEEDS:
        out = out_dir(root, "hetero-magicoder", seed)
        p = ckpt(out, "tailC", 25)
        if p.is_file() and metadata(p).is_file():
            meta = read(metadata(p))
            targets = meta.get("consumed_assistant_targets", {})
            total_t = sum(targets.values())
            mc_t = targets.get("magicoder", 0)
            if total_t > 0:
                mc_rows.append(f"- `hetero-magicoder` s{seed} `tailC` consumed Magicoder assistant targets: {mc_t:,} / {total_t:,} ({mc_t / total_t:.2%}).")
    if mc_rows:
        print("## Magicoder tailC consumed targets\n")
        print(f"512-position complete-row selection: {plan['magicoder']['whole_rows']:,} rows (vs {plan['magicoder']['fit_192_rows']} at 192 positions).\n")
        print("\n".join(mc_rows))
        print()

    print("## Exact checkpoint ledger\n")
    print(f"- Base `s123` (4,737 updates): {BASE_FLOPS:,} FLOPs")
    print(f"- Shared parent `stack512-short` (1,416 updates): {PARENT_FLOPS:,} FLOPs")
    print(f"- Each 25-update tail (98,304 pos/update): {TAIL_FLOPS:,} FLOPs")
    print(f"- Three-tail soup (75 tail updates total): **{SOUP_FLOPS:,} FLOPs** (<= 3e18 strict cap)\n")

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
        mode, slot = args[0], int(args[1])
        seeds = EARLY if mode == "screen" else LATE
        arm = ARM_ORDER[slot // len(seeds)]
        seed = seeds[slot % len(seeds)]
        spec = plan["arms"][arm]
        tb, tc = spec["tailB"], spec["tailC"]
        print(arm, seed, tb["mix"], tb["seq"], tb["micro"], tb["batch"],
              tc["mix"], tc["seq"], tc["micro"], tc["batch"], int(tc["magicoder"]))
    elif action == "source":
        print(verify_source(plan, int(args[0])))
    elif action == "build":
        build_soup(root, plan, args[0], int(args[1]))
    elif action == "publish":
        publish(root, plan, args[0], int(args[1]))
    elif action == "gate":
        gate(root, plan)
    elif action == "collect":
        collect(root, plan)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
