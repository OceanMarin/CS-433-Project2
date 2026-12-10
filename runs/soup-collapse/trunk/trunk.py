"""Plan and audit shared-trunk soups against frozen independent split2-t50 controls."""

from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

from design import RATE, publish, stage_total
from report import LABELS, evaluation, item_intervals, run_means
from soup import CAP, POSITIONS, average, ckpt, fingerprint, metadata, read, sha, stages, union_stage_records, write

SCRATCH = Path("/scratch/bche")
W42 = SCRATCH / "cs433-stack512-confirm-w42-bfcd01"
AUDIT = SCRATCH / "cs433-soup-collapse-w51/runner/analyze.py"
audit_spec = spec_from_file_location("soup_collapse_audit", AUDIT)
audit = module_from_spec(audit_spec)
audit_spec.loader.exec_module(audit)
ROOTS = audit.ROOTS
FLOPS = 2_999_941_072_080_076_800
BASE_FLOPS = 2_830_116_177_932_451_840
BASE_HASHES = {
    "w2": "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e",
    "s123": "42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d",
}


def prepare(root):
    from tasks.eval_suite import load_suite

    plan = read(ROOTS["W41"] / "plan.json")["design"]
    train = root / "nanochat/data/sft/tinygsm/train.jsonl"
    memberships = read(W42 / "selection/512.json")
    kept = set(memberships["tinygsm"])
    catalog_questions = []
    with train.open() as stream:
        for row in stream:
            question = json.loads(row)["messages"][0]["content"]
            catalog_questions.append(question)
    exclude_val = {row["question"] for row in load_suite("data/val", families=("code",))}
    eligible = {question for i, question in enumerate(catalog_questions) if i in kept and question not in exclude_val}
    selected = sorted(eligible, key=lambda text: sha256(text.encode()).digest())[:24]
    assert len(selected) == 24 and set(selected).isdisjoint(exclude_val)
    selected_set = set(selected)
    excluded = [i for i, question in enumerate(catalog_questions) if question in selected_set]
    memberships["tinygsm"] = [i for i in memberships["tinygsm"] if i not in set(excluded)]
    write(root / "selection/512.json", memberships)
    write(root / "panel.json", {"catalog_sha256": sha(train), "excluded": excluded,
                               "items": [{"id": f"trunk-canary/{sha256(q.encode()).hexdigest()}", "family": "code",
                                          "question": q} for q in selected]})
    bases = {}
    for base, expected in BASE_HASHES.items():
        path = (root / "nanochat/base_checkpoints" / base / "model_004737.pt").resolve()
        info = fingerprint(path, {})
        meta = read(metadata(path))
        assert info["sha256"] == expected and stage_total(stages(meta)) == BASE_FLOPS
        assert meta["model_config"] == plan["model_config"]
        bases[base] = info
    recipes = []
    for base in BASE_HASHES:
        for trunk, branch in ((400, 508), (700, 358)):
            assert BASE_FLOPS + (trunk + 2 * branch + 100) * RATE == FLOPS <= CAP
            for rep in range(1, 4):
                first = 151_001 + 10 * len(recipes)
                recipe = dict(tag=f"w51d-{base}-t{trunk}-r{rep:02}", base=base, trunk=trunk, branch=branch,
                              horizon=round(2220 * (trunk + branch) / 1416), seeds=list(range(first, first + 5)),
                              flops=FLOPS, status="within strict cap")
                recipes.append(recipe)
    write(root / "plan.json", dict(design=plan, bases=bases, recipes=recipes, panel_sha256=sha(root / "panel.json")))
    print(f"Frozen {len(selected)} TinyGSM train prompts; excluded {len(excluded)} matching rows from both SFT stages.")
    for recipe in recipes[::3]:
        print(recipe["tag"], recipe["trunk"], recipe["branch"], recipe["horizon"], f"{FLOPS:,}")


def blend(root, plan, recipe):
    import torch

    tag = recipe["tag"]
    run = root / "runs" / tag
    base = plan["bases"][recipe["base"]]
    base_stages = stages(read(metadata(Path(base["path"]))))
    trunk = ckpt(run, "trunk", recipe["trunk"])
    trunk_meta = read(metadata(trunk))
    trunk_stages = stages(trunk_meta)
    assert trunk_stages[:-1] == base_stages
    assert trunk_stages[-1]["tokens"] == recipe["trunk"] * POSITIONS
    assert trunk_stages[-1]["flops"] == recipe["trunk"] * RATE
    assert trunk_meta["user_config"]["load_optimizer"] == 0
    assert trunk_meta["user_config"]["num_iterations"] == recipe["horizon"]
    trunk_info = fingerprint(trunk, {})
    opt = trunk.with_name(f"optim_{recipe['trunk']:06d}_rank0.pt")
    trunk_info["optimizer_sha256"] = sha(opt)
    paths, owners = [], []
    for i in (1, 2):
        parent = ckpt(run, f"branch{i}", recipe["branch"])
        tail = ckpt(run, f"tail{i}", 50)
        parent_meta, tail_meta = [read(metadata(path)) for path in (parent, tail)]
        parent_stages = stages(parent_meta)
        assert parent_stages[:-1] == trunk_stages and stages(tail_meta)[:-1] == parent_stages
        assert parent_stages[-1]["parent"] == f"sft:trunk:{recipe['trunk']}"
        assert stages(tail_meta)[-1]["parent"] == f"sft:branch{i}:{recipe['branch']}"
        assert parent_stages[-1]["flops"] == recipe["branch"] * RATE
        assert stages(tail_meta)[-1]["flops"] == 50 * RATE
        assert parent_meta["user_config"]["load_optimizer"] == 1
        assert parent_meta["user_config"]["num_iterations"] == recipe["horizon"]
        assert tail_meta["user_config"]["load_optimizer"] == 0
        assert tail_meta["user_config"]["num_iterations"] == 150
        assert f"Fork resumed optimizer state at optimizer update {recipe['trunk']}" in (run / f"branch{i}.log").read_text()
        assert "Fork first update schedule:" in (run / f"branch{i}.log").read_text()
        for label in ("trunk", f"branch{i}", f"tail{i}"):
            env = read(run / label / "rank-0.json")
            assert env["deterministic"] and env["math_sdp"] and env["gpu"] == "NVIDIA L40S"
            assert not any(env[k] for k in ("deterministic_warn_only", "flash_sdp", "fa3", "efficient_sdp", "cudnn_sdp"))
        paths.append(tail)
        owners.append({**fingerprint(tail, {}), "parent": fingerprint(parent, {}), "compute_ledger": tail_meta["compute_ledger"],
                       "weight_numerator": 1, "weight_denominator": 2})
    merged = union_stage_records([read(metadata(path)) for path in paths], False)
    total = stage_total(merged)
    assert len(merged) == 6 and total == FLOPS
    output = ckpt(run, tag, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(average(paths), output)
    l2, cosine = audit.pair_weight(*paths)
    info = dict(sha256=sha(output), status=recipe["status"], train_flops_exact=total, ingredients=owners,
                ancestry=[base, trunk_info], recipe=recipe, panel_sha256=plan["panel_sha256"],
                sampled_relative_l2_pct=l2, sampled_cosine_distance=cosine)
    write(metadata(output), dict(step=0, model_config=plan["design"]["model_config"],
                                 compute_ledger=dict(stages=merged, train_flops=total), weight_average=info))
    link = ckpt(root, tag, 0).parent
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(output.parent, target_is_directory=True)
    assert link.resolve() == output.parent
    print(f"{tag}: exact FLOPs {total:,}; tail pair relative L2 {l2:.4f}%")


def canary(root, plan, recipe):
    import torch
    from nanochat.checkpoint_manager import load_model_spec
    from nanochat.common import compute_init
    from nanochat.inference import MeteredLM
    from solvers.default import Solver

    tag = recipe["tag"]
    panel = root / "panel.json"
    assert sha(panel) == plan["panel_sha256"]
    *_, device = compute_init("cuda")
    model, tokenizer, _ = load_model_spec(f"sft:{tag}:0", device, phase="eval")
    solver = Solver({"policy": MeteredLM(model, tokenizer)}, plan["design"]["eval_config"])
    items = read(panel)["items"]
    with torch.inference_mode():
        outputs = solver.solve_batch(items)
    rows = [{"id": item["id"], "compile_error": audit.syntax_detail(output), "empty": not output.strip()}
            for item, output in zip(items, outputs, strict=True)]
    write(root / "results" / f"{tag}.canary.json", {"panel_sha256": plan["panel_sha256"], "items": rows,
          "compile_failures": sum(bool(row["compile_error"]) for row in rows)})


def collect(root, plan):
    groups = {}
    index = []
    config = plan["design"]["eval_config"]
    print("| Soup | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Canary compile failures | Relative L2 (%) | Cosine distance |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    signals = Counter()
    for recipe in plan["recipes"]:
        tag = recipe["tag"]
        if not (root / "results" / f"{tag}.done").exists():
            print(f"| {tag} | Pending | — | — | — | — | — | — | — |")
            continue
        values = evaluation(root / "results" / tag, f"sft:{tag}:0", FLOPS, config, index)
        scores = run_means([values])[0]
        record = read(metadata(ckpt(root, tag, 0)))["weight_average"]
        receipt = read(root / "results" / f"{tag}.canary.json")
        assert receipt["panel_sha256"] == plan["panel_sha256"] and len(receipt["items"]) == 24
        failures = receipt["compile_failures"]
        assert failures == sum(bool(item["compile_error"]) for item in receipt["items"])
        for cutoff in (0.4, 0.55):
            signals[cutoff, failures >= 6, scores[3] < cutoff] += 1
        groups.setdefault((recipe["base"], recipe["trunk"]), []).append(values)
        fields = " | ".join(f"{v:.2%}" for v in scores)
        print(f"| {tag} | {fields} | {failures}/24 | {record['sampled_relative_l2_pct']:.2f} | {record['sampled_cosine_distance']:.5f} |")
    print("\n| Python Math threshold | True positive | False positive | False negative | True negative |")
    print("|---|---:|---:|---:|---:|")
    for cutoff in (0.4, 0.55):
        print(f"| {cutoff:.0%} | {signals[cutoff, True, True]} | {signals[cutoff, True, False]} | "
              f"{signals[cutoff, False, True]} | {signals[cutoff, False, False]} |")
    print("\n| Base | Trunk | n | Overall mean | SD (pp) | Python Math mean | <40% | <55% | Δ overall vs same-base control | Item 95% CI (pp) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    controls = {}
    for base, family, prefix in (("w2", "W52", "split2-t50-r"), ("s123", "W52b", "s123-split2-t50-r")):
        cohort = []
        for rep in range(1, 4):
            tag = f"{prefix}{rep:02}"
            path = ROOTS[family] / "results" / tag
            if path.with_suffix(".predictions.jsonl").is_file():
                cohort.append(evaluation(path, f"sft:{tag}:0", FLOPS, config, index))
        controls[base] = cohort
        if cohort:
            scores = run_means(cohort)
            sd = "—" if len(cohort) < 2 else f"{100 * stdev(scores[:, 0]):.2f}"
            print(f"| {base} | 0 | {len(cohort)} | {scores[:,0].mean():.2%} | {sd} | "
                  f"{scores[:,3].mean():.2%} | {sum(scores[:,3]<0.4)} | {sum(scores[:,3]<0.55)} | — | — |")
    for (base, trunk), panel in groups.items():
        scores = run_means(panel)
        control = controls[base]
        sd = "—" if len(panel) < 2 else f"{100 * stdev(scores[:, 0]):.2f}"
        delta = ci = "—"
        if len(panel) == 3 and len(control) == 3:
            changes = [np.mean(left, axis=0)[None, :] - np.mean(right, axis=0)
                       for left, right in zip(zip(*panel), zip(*control), strict=True)]
            lo, hi = 100 * item_intervals(changes)[0]
            delta, ci = f"{100 * (scores[:,0].mean() - run_means(control)[:,0].mean()):+.2f}", f"[{lo:+.2f}, {hi:+.2f}]"
        print(f"| {base} | {trunk} | {len(panel)} | {scores[:,0].mean():.2%} | {sd} | "
              f"{scores[:,3].mean():.2%} | {sum(scores[:,3]<0.4)} | {sum(scores[:,3]<0.55)} | {delta} | {ci} |")


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "prepare":
        prepare(root)
    else:
        plan = read(root / "plan.json")
        if action == "collect":
            collect(root, plan)
        else:
            recipe = plan["recipes"][int(args[0])]
            if action == "parameters":
                print(recipe["tag"], recipe["base"], recipe["trunk"], recipe["branch"], recipe["horizon"], *recipe["seeds"])
            elif action == "publish":
                assert (root / "results" / f"{recipe['tag']}.canary.json").is_file()
                publish(root, plan, recipe, Path(args[1]))
            else:
                {"blend": blend, "canary": canary}[action](root, plan, recipe)
