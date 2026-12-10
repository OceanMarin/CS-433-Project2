"""Register, execute and score W52 under the strict integer FLOP cap."""

from fractions import Fraction
from itertools import product
import os
from pathlib import Path
from statistics import stdev
import subprocess
import sys

import numpy as np

from design import FULL_HORIZON, FULL_PARENT, RATE, W41, stage_total, status
from report import LABELS, evaluation, item_intervals, run_means
from soup import (BASE, BASE_SHA, CAP, POSITIONS, average, ckpt, fingerprint,
                  metadata, read, sha, stages, union_stage_records, write)

REFERENCE = W41.with_name(W41.name + "b")
BASE_FLOPS = 2_830_116_177_932_451_840
REFERENCE_FLOPS = 2_999_941_072_080_076_800
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
GATE = Fraction(47, 100)


def total(updates):
    return BASE_FLOPS + updates * RATE


def reference_scores(config, index):
    return [
        evaluation(REFERENCE / "results" / f"split2-r{rep:02}", f"sft:split2-r{rep:02}:0",
                   REFERENCE_FLOPS, config, index)
        for rep in range(1, 4)
    ]


def prepare(root):
    import torch
    from nanochat.gpt import GPT, GPTConfig
    from scripts.evaluate import OFFICIAL_CONFIG

    design = read(W41 / "plan.json")["design"]
    assert OFFICIAL_CONFIG == design["eval_config"]
    with torch.device("meta"):
        model = GPT(GPTConfig(**design["model_config"]))
    assert model.estimate_flops() * POSITIONS == RATE == design["flops_per_update"]
    base = fingerprint(BASE, {})
    assert base["sha256"] == BASE_SHA
    assert (root / "nanochat/base_checkpoints/w2/model_004737.pt").resolve() == BASE.resolve()
    ledger = stages(read(metadata(BASE)))
    assert ledger == design["base_ledger"]["stages"]
    assert stage_total(ledger) == BASE_FLOPS == model.estimate_flops() * ledger[0]["tokens"]
    data = root / "nanochat/data/sft"
    for sources in design["data"].values():
        for name, digest in sources.items():
            assert read(data / name / "manifest.json")["fingerprint"] == digest
    magicoder = read(data / "magicoder/manifest.json")["fingerprint"]

    historical = read(REFERENCE / "budget.json")["branches"]
    split2 = [branch for branch in historical if branch["arm"] == "split2"]
    assert {(b["updates"], b["horizon"], b["base"]) for b in split2} == {(733, 1149, "w2")}
    checkpoints = {}
    for branch in split2:
        seed = branch["seed"]
        tail_dir = ckpt(REFERENCE / "branches" / f"split2-s{seed}", "tail", 25).parent
        checkpoints[str(seed)] = sorted(path.name for path in tail_dir.glob("model_*.pt"))
        assert "model_000025.pt" in checkpoints[str(seed)]
    assert len(checkpoints) == 6
    assert all(snapshots == ["model_000025.pt"] for snapshots in checkpoints.values()), (
        "W41b saved extra tail snapshots. Inspect their ledger before running W52."
    )
    print(f"W41b reference mean {run_means(reference_scores(OFFICIAL_CONFIG, []))[:, 0].mean():.2%}")
    print("soup-t50 skipped: all six W41b split2 tail directories contain only update 25.")

    specs = [
        ("parentsoup", 745, 25, [(0, 25)], True),
        ("split2x2", 708, 25, [(1, 25), (1, 25), (2, 25), (2, 25)], False),
        ("hetero", 733, 25, [(1, 25), (2, 25)], False),
        ("split2-t50", 708, 50, [(1, 50), (2, 50)], False),
    ]
    w51 = Path(os.environ["W52_W38"]).parent / "cs433-weight-averaging-6a85a28-w51/plan.json"
    used = {branch["seed"] for branch in historical}
    if w51.exists():
        used.update(branch["seed"] for branch in read(w51)["branches"])
    recipes = []
    for rep in (1, 2, 3):
        for arm_index, (arm, steps, tail_steps, tails, parent_soup) in enumerate(specs):
            block = 52_000 + 100 * rep + 10 * arm_index
            parent_seeds = [block + 1, block + 2]
            tail_seeds = [block + 3 + i for i in range(len(tails))]
            seeds = set(parent_seeds + tail_seeds)
            assert not seeds & used
            used.update(seeds)
            horizon = round(Fraction(FULL_HORIZON * steps, FULL_PARENT))
            updates = 2 * steps + len(tails) * tail_steps
            flops = total(updates)
            assert updates == (1515 if parent_soup else 1516) and flops <= CAP
            assert all(n == tail_steps for _, n in tails)
            recipes.append(dict(arm=arm, tag=f"{arm}-r{rep:02}", replicate=rep,
                                steps=steps, horizon=horizon, parent_seeds=parent_seeds,
                                tails=[dict(parent=parent, steps=n, seed=seed)
                                       for (parent, n), seed in zip(tails, tail_seeds, strict=True)],
                                updates=updates, flops=flops))
            print(f"{recipes[-1]['tag']}: parent {steps}/{horizon}, seeds {sorted(seeds)}, {flops:,} FLOPs")
    write(root / "plan.json", dict(design=design, base=base, magicoder=magicoder,
                                    recipes=recipes, historical_tail_checkpoints=checkpoints))


def train(out, plan, *, tag, seed, steps, horizon, mix, parent=None):
    is_tail = parent is not None
    w42 = Path(os.environ["W52_W42"])
    shared = w42 / "shared"
    magicoder = "magicoder:" in mix
    receipt_dir = out / tag
    receipt_dir.mkdir(exist_ok=True)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8",
               W27_RECEIPT_DIR=str(receipt_dir), W38_PARENT_SEQUENCE="512",
               W38_ROOT=os.environ["W52_W44"] if magicoder else str(w42))
    source, input_tag, input_step = ("sft", *parent) if is_tail else ("base", plan.get("base_tag", "w2"), 4737)
    shape = [192, 32, 512] if is_tail else [512, 12, 192]
    lr = 0.4 if is_tail else 0.8
    wrapper = "w5-trainer.py" if is_tail else "parent_rows.py"
    args = [str(Path(sys.executable).with_name("torchrun")), "--standalone", "--nproc_per_node=1",
            "--", str(shared / "adapter.py"), "deterministic", str(shared / "trainer.py"),
            "--", str(shared / wrapper), "--seed", str(seed), "--load-optimizer", "0",
            "--val-every", "-1", "--run", "dummy", "--source", source, "--model-tag", input_tag,
            "--model-step", str(input_step), "--output-tag", tag, "--max-seq-len", str(shape[0]),
            "--device-batch-size", str(shape[1]), "--batch-size", str(shape[2]), "--mixture", mix,
            "--num-iterations", str(horizon), "--stop-after", str(steps), "--init-lr-frac", str(lr),
            "--save-every", str(steps if is_tail else -1)]
    if is_tail:
        args.extend(["--embedding-lr", "0.3", "--unembedding-lr", "0.008", "--matrix-lr", "0.02"])
    path = ckpt(out, tag, steps)
    logfile = out / f"{tag}.log"
    if not path.exists() or not metadata(path).exists():
        print(f"Training {tag} with seed {seed}: {steps} updates on horizon {horizon}", flush=True)
        with logfile.open("w") as log:
            subprocess.run(args, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    meta = read(metadata(path))
    input_weights = ckpt(out, input_tag, input_step) if is_tail else Path(plan["base"]["path"])
    inherited = stages(read(metadata(input_weights)))
    ledger = stages(meta)
    assert ledger[:-1] == inherited and meta["model_config"] == plan["design"]["model_config"]
    stage = ledger[-1]
    fingerprints = dict(plan["design"]["data"]["tail" if is_tail else "parent"])
    if magicoder:
        fingerprints["magicoder"] = plan["magicoder"]
    assert (stage["stage"], stage["model_tag"], stage["parent"], stage["mixture"]) == (
        "sft", tag, f"{source}:{input_tag}:{input_step}", mix)
    assert stage["step"] == meta["step"] == steps
    assert stage["data"]["sft"] == fingerprints
    assert stage["tokens"] == steps * POSITIONS and stage["flops"] == steps * RATE
    assert [meta[k] for k in ("max_seq_len", "device_batch_size", "batch_size")] == shape
    config = meta["user_config"]
    assert (config["stop_after"], config["num_iterations"], config["init_lr_frac"], config["load_optimizer"],
            config["warmup_ratio"], config["warmdown_ratio"]) == (steps, horizon, lr, 0, 0.0, 0.5)
    if is_tail:
        assert (config["embedding_lr"], config["unembedding_lr"], config["matrix_lr"]) == (0.3, 0.008, 0.02)
    receipt = receipt_dir / "rank-0.json"
    strict = read(receipt)
    assert strict["gpu"] == "NVIDIA L40S" and strict["world_size"] == 1
    assert strict["deterministic"] and strict["math_sdp"] and not strict["deterministic_warn_only"]
    assert not any(strict[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    assert f"SFT seed: {seed};" in logfile.read_text()
    return dict(path=str(path), seed=seed, strict_receipt=str(receipt),
                strict_receipt_sha256=sha(receipt))


def merge(out, plan, tag, inputs, updates):
    infos = []
    metas = []
    for spec in inputs:
        path = Path(spec["path"])
        meta = read(metadata(path))
        assert meta["model_config"] == plan["design"]["model_config"]
        infos.append({**spec, **fingerprint(path, {}), "compute_ledger": meta["compute_ledger"]})
        metas.append(meta)
    records = union_stage_records(metas, False)
    flops = stage_total(records)
    assert records[0] == plan["design"]["base_ledger"]["stages"][0]
    assert all(s["stage"] == "sft" for s in records[1:])
    assert sum(s["step"] for s in records[1:]) == updates
    assert flops == total(updates) <= CAP
    target = ckpt(out, tag, 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".pt.tmp")
    pending.unlink(missing_ok=True)
    if len(infos) == 1:
        pending.hardlink_to(infos[0]["path"])
    else:
        import torch

        torch.save(average([info["path"] for info in infos]), pending)
    pending.replace(target)
    record = dict(base=plan["base"], status=status(flops), train_flops_exact=flops, sha256=sha(target),
                  ingredients=[dict(info, weight_numerator=1, weight_denominator=len(infos)) for info in infos])
    write(metadata(target), dict(step=0, model_config=plan["design"]["model_config"],
                                 compute_ledger=dict(stages=records, train_flops=flops), weight_average=record))
    return target


def score(root, plan, tag, flops):
    stem = root / "results" / tag
    model = f"sft:{tag}:0"
    subprocess.run([sys.executable, "-m", "scripts.evaluate", "--model", model, "--output", f"{stem}.json",
                    "--save-outputs", f"{stem}.predictions.jsonl"], check=True)
    return evaluation(stem, model, flops, plan["design"]["eval_config"], [])


def publish(target, tag, provenance):
    destination = Path(os.environ["W52_ARCHIVE"]) / tag
    destination.mkdir(exist_ok=True)
    record = read(metadata(target))["weight_average"]
    record.update(provenance)
    receipt = destination / "ingredients.json"
    links = [(target, record["sha256"]), (metadata(target), sha(metadata(target)))]
    for source, _ in links:
        target_link = destination / source.name
        pending_link = target_link.with_suffix(target_link.suffix + ".tmp")
        pending_link.unlink(missing_ok=True)
        pending_link.hardlink_to(source)
        pending_link.replace(target_link)
        assert not target_link.is_symlink() and target_link.samefile(source)
    write(receipt, record)
    lines = "".join(f"{digest}  {path.name}\n" for path, digest in [*links, (receipt, sha(receipt))])
    pending = destination / "SHA256SUMS.tmp"
    pending.write_text(lines)
    pending.replace(destination / "SHA256SUMS")


def run(root, plan, recipe):
    tag = recipe["tag"]
    done = root / "results" / f"{tag}.done"
    if done.exists():
        return
    out = root / "runs" / tag
    data = out / "nanochat"
    data.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer", "data", "base_checkpoints"):
        link = data / name
        if not link.is_symlink():
            link.symlink_to(root / "nanochat" / name)
    os.environ["NANOCHAT_BASE_DIR"] = str(data)
    steps = recipe["steps"]
    parents = [
        train(out, plan, tag=f"parent{i}", seed=seed, steps=steps, horizon=recipe["horizon"],
              mix=PARENT_MIX + (",magicoder:5" if recipe["arm"] == "hetero" and i == 2 else ""))
        for i, seed in enumerate(recipe["parent_seeds"], 1)
    ]
    parent_soup = recipe["arm"] == "parentsoup"
    if parent_soup:
        pre = f"{tag}-pre-tail"
        pre_path = merge(out, plan, pre, parents, 2 * steps)
        score(root, plan, pre, total(2 * steps))
        parent_blend = dict(path=str(pre_path), step=0)
    tails = []
    for i, tail in enumerate(recipe["tails"], 1):
        parent = (pre, 0) if parent_soup else (f"parent{tail['parent']}", steps)
        spec = train(out, plan, tag=f"tail{i}", seed=tail["seed"], steps=tail["steps"],
                     horizon=150, mix=TAIL_MIX, parent=parent)
        tails.append(dict(spec, parent=parent_blend if parent_soup else parents[tail["parent"] - 1]))
    target = merge(out, plan, tag, tails, recipe["updates"])
    score(root, plan, tag, recipe["flops"])
    info = dict(recipe=recipe, parents=[dict(spec, **fingerprint(Path(spec["path"]), {})) for spec in parents])
    if parent_soup:
        info["parent_average"] = dict(fingerprint(pre_path, {}), flops=total(2 * steps))
    publish(target, tag, info)
    done.touch()


def panel_score(root, recipe, config, index):
    tag = recipe["tag"]
    if not (root / "results" / f"{tag}.done").exists():
        return None
    return evaluation(root / "results" / tag, f"sft:{tag}:0", recipe["flops"], config, index)


def exact_mean(panel):
    return sum(Fraction(int(values.sum()), len(values)) for row in panel for values in row) / (4 * len(panel))


def seed_interval(candidate, reference):
    def bootstrap_means(scores):
        return np.array([np.mean(sample) for sample in product(scores, repeat=len(scores))])

    differences = bootstrap_means(candidate)[:, None] - bootstrap_means(reference)[None, :]
    return np.percentile(differences, [2.5, 97.5])


def gate(root, plan):
    config = plan["design"]["eval_config"]
    index = []
    reference_scores(config, index)
    decisions = {}
    slots = []
    for slot, recipe in enumerate(plan["recipes"][8:], 8):
        arm = recipe["arm"]
        panel = [panel_score(root, r, config, index) for r in plan["recipes"][:8] if r["arm"] == arm]
        assert len(panel) == 2 and all(value is not None for value in panel), arm
        mean = exact_mean(panel)
        passed = mean >= GATE
        decisions[arm] = dict(mean=float(mean), exact_fraction=str(mean), passed=passed, slot=slot)
        if passed:
            slots.append(str(slot))
    write(root / "gate.json", decisions)
    print(",".join(slots))


def collect(root, plan):
    index = []
    config = plan["design"]["eval_config"]
    controls = reference_scores(config, index)
    reference_items = [np.mean(values, axis=0) for values in zip(*controls, strict=True)]
    reference = run_means(controls)
    control_mean = reference.mean(axis=0)
    gate_file = root / "gate.json"
    decisions = read(gate_file) if gate_file.exists() else {}
    by_arm = {}
    rows = []
    for recipe in plan["recipes"]:
        tag, arm = recipe["tag"], recipe["arm"]
        panel = by_arm.setdefault(arm, [])
        scores = panel_score(root, recipe, config, index)
        if scores is None:
            skipped = recipe["replicate"] == 3 and arm in decisions and not decisions[arm]["passed"]
            rows.append([tag, *(["Screened out" if skipped else "Pending"] * 5), "—"])
            continue
        panel.append(scores)
        means = run_means([scores])[0]
        rows.append([tag, *(f"{value:.2%}" for value in means), "FLAG" if means[3] < 0.55 else "Pass"])
        if arm == "parentsoup":
            pre = f"{tag}-pre-tail"
            pre_values = evaluation(root / "results" / pre, f"sft:{pre}:0", total(2 * recipe["steps"]),
                                    config, index)
            pre_means = run_means([pre_values])[0]
            rows.append([pre, *(f"{value:.2%}" for value in pre_means), "FLAG" if pre_means[3] < 0.55 else "Pass"])

    print("# W52 split2 soup variants\n")
    print(f"W41b split2 mean {control_mean[0]:.2%} and soup SD {100 * stdev(reference[:, 0]):.2f} pp. "
          f"W41b subsets in table order are {', '.join(f'{x:.2%}' for x in control_mean[1:])}.")
    print("Item intervals use 20,000 paired stratified resamples with equal subset weights. "
          "Independent seed intervals enumerate seed bootstrap draws for the overall difference "
          "on this validation set. Two-replicate screens and gated three-replicate panels are descriptive "
          "because eligibility depends on the first two scores. Python Math below 55% is flagged.\n")
    for i, means in enumerate(reference, 1):
        rows.insert(i - 1, [f"W41b split2-r{i:02}", *(f"{value:.2%}" for value in means),
                            "FLAG" if means[3] < 0.55 else "Pass"])
    print("| Checkpoint | " + " | ".join(LABELS) + " | Python Math check |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print("\n| Arm | n | Metric | Mean | W41b delta (pp) | Paired item 95% CI (pp) | Soup SD (pp) | Seed 95% CI (pp) |")
    print("|---|---:|---|---:|---:|---|---:|---|")
    for arm, panel in by_arm.items():
        if not panel:
            continue
        scores = run_means(panel)
        means = scores.mean(axis=0)
        deltas = means - control_mean
        by_item = [np.mean(group, axis=0)[None, :] - ref
                   for group, ref in zip(zip(*panel, strict=True), reference_items, strict=True)]
        intervals = item_intervals(by_item)
        n = len(panel)
        seed_ci = "—"
        if n >= 2:
            low, high = 100 * seed_interval(scores[:, 0], reference[:, 0])
            seed_ci = f"[{low:+.2f}, {high:+.2f}]"
        for i, label in enumerate(LABELS):
            lo, hi = 100 * intervals[i]
            sd = f"{100 * stdev(scores[:, i]):.2f}" if n >= 2 else "—"
            print(f"| {arm} | {n} | {label} | {means[i]:.2%} | {100 * deltas[i]:+.2f} | "
                  f"[{lo:+.2f}, {hi:+.2f}] | {sd} | {seed_ci if i == 0 else '—'} |")
    print("\n## Third-replicate gate\n")
    for arm in by_arm:
        if arm in decisions:
            decision = decisions[arm]
            outcome = "eligible" if decision["passed"] else "screened out"
            print(f"- {arm}: {decision['mean']:.3%}, {outcome}.")
        else:
            print(f"- {arm}: pending two validated screen scores.")
    print("\nHistorical soup-t50 was skipped. W41b saved only tail update 25 for all six split2 lineages.")


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "prepare":
        prepare(root)
    else:
        plan = read(root / "plan.json")
        if action == "run":
            run(root, plan, plan["recipes"][int(args[0])])
        elif action == "gate":
            gate(root, plan)
        elif action == "collect":
            collect(root, plan)
        else:
            raise ValueError(action)
